//! Async sawtooth bash reconciler with in-memory trace buffering,
//! verification gate, and optional fresh-context Breaker pass.

use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::llm::{extract_bash_args, worker_tool_schemas, LLMClient};
use crate::mcp::MCPProxy;
use crate::sandbox::{copy_tree_cow, ExecResult, Sandbox, SandboxConfig};
use crate::teach::{load_teaching_bundle, TeachingBundle};
use crate::tools::{exec_edit_file, exec_js_eval, exec_read_file, is_ignored_dir_name};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckResult {
    pub name: String,
    pub exit_code: i32,
    pub passed: bool,
    pub output: String,
    pub duration_s: f64,
    #[serde(default)]
    pub score: Option<f64>,
}

/// Parse an optional quantitative score printed by a passing check script:
/// e.g. `KILN_SCORE: 14.372` (last finite occurrence wins, higher is better).
pub fn parse_kiln_score(output: &str) -> Option<f64> {
    let mut best: Option<f64> = None;
    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("KILN_SCORE:") {
            let tok = rest.split_whitespace().next().unwrap_or("");
            if let Ok(v) = tok.parse::<f64>() {
                if v.is_finite() {
                    best = Some(v);
                }
            }
        }
    }
    best
}

#[derive(Debug, Default)]
pub struct LiveTokenMeter {
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub total_tokens: AtomicU64,
}

impl LiveTokenMeter {
    pub fn record(&self, prompt: u64, cached: u64, completion: u64, total: u64) {
        self.prompt_tokens.fetch_add(prompt, Ordering::Relaxed);
        self.cached_tokens.fetch_add(cached, Ordering::Relaxed);
        self.completion_tokens.fetch_add(completion, Ordering::Relaxed);
        self.total_tokens.fetch_add(total, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.prompt_tokens.load(Ordering::Relaxed),
            self.cached_tokens.load(Ordering::Relaxed),
            self.completion_tokens.load(Ordering::Relaxed),
            self.total_tokens.load(Ordering::Relaxed),
        )
    }
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub max_epochs: usize,
    pub max_turns_per_epoch: usize,
    pub max_epoch_tokens: u64,
    pub max_total_tokens: u64,
    pub max_wall_s: Option<u64>,
    pub live_workspace: bool,
    pub code_mode: bool,
    pub breaker: bool,
    pub max_breaker_rounds: usize,
    pub live_tokens: Option<Arc<LiveTokenMeter>>,
    pub sandbox: SandboxConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub run_id: String,
    pub status: String,
    pub backend: String,
    pub model: String,
    pub epochs: usize,
    pub turns: usize,
    pub prompt_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub duration_s: f64,
    pub checks_passed: usize,
    pub checks_total: usize,
    pub all_checks_passed: bool,
    #[serde(default)]
    pub score: Option<f64>,
    pub breaker_passed: Option<bool>,
    pub breaker_notes: String,
    pub artifact_files: Vec<String>,
    pub checks: Vec<CheckResult>,
    #[serde(default)]
    pub final_note: String,
    pub error: String,
}

pub fn list_tree(root: &Path, max_files: usize) -> Vec<String> {
    if !root.is_dir() {
        return Vec::new();
    }
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&dir) {
            let mut entries: Vec<_> = rd.flatten().collect();
            entries.sort_by_key(|e| e.path());
            for e in entries {
                let Ok(ft) = e.file_type() else {
                    continue;
                };
                if ft.is_symlink() {
                    continue;
                }
                let p = e.path();
                let rel = match p.strip_prefix(root) {
                    Ok(r) => r.to_string_lossy().to_string(),
                    Err(_) => continue,
                };
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if is_ignored_dir_name(fname) {
                    continue;
                }
                if ft.is_dir() {
                    stack.push(p);
                } else if ft.is_file() {
                    files.push(rel);
                }
            }
        }
    }
    files.sort();
    if files.len() > max_files {
        files.truncate(max_files);
        files.push("... (more files)".to_string());
    }
    files
}

pub fn discover_checks(inputs_dir: &Path) -> Vec<PathBuf> {
    let checks_dir = inputs_dir.join("checks");
    if !checks_dir.is_dir() {
        return Vec::new();
    }
    let mut scripts = Vec::new();
    if let Ok(rd) = fs::read_dir(&checks_dir) {
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if !p.is_file() {
                continue;
            }
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname.starts_with('.') {
                continue;
            }
            let is_exec = fs::metadata(&p)
                .map(|m| m.permissions().mode() & 0o111 != 0)
                .unwrap_or(false);
            if fname.ends_with(".sh") || fname.ends_with(".py") || is_exec {
                scripts.push(p);
            }
        }
    }
    scripts
}

pub fn read_bounded_file(path: &Path, max_chars: usize) -> String {
    let Ok(text) = fs::read_to_string(path) else {
        return String::new();
    };
    if text.len() <= max_chars {
        return text;
    }
    let clipped: String = text.chars().take(max_chars).collect();
    format!(
        "{}\n... [truncated; full file is {} chars at {}]",
        clipped,
        text.len(),
        path.file_name().and_then(|s| s.to_str()).unwrap_or("file")
    )
}

/// Fast, zero-dependency structural symbol map (file:line declarations) so fresh epochs
/// start Turn 1 oriented without spawning rg/find/cat across every worker.
pub fn build_symbol_skeleton(artifacts_dir: &Path, max_chars: usize) -> String {
    let files = list_tree(artifacts_dir, 40);
    if files.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for rel in files {
        if rel.starts_with("...") {
            continue;
        }
        let fp = artifacts_dir.join(&rel);
        let Ok(meta) = fs::symlink_metadata(&fp) else {
            continue;
        };
        if !meta.file_type().is_file() || meta.nlink() > 1 || meta.len() > 1_048_576 {
            continue;
        }
        let Ok(raw) = fs::read(&fp) else {
            continue;
        };
        if raw.iter().take(512).any(|&b| b == 0) {
            continue;
        }
        let text = String::from_utf8_lossy(&raw);
        let mut syms = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim_start();
            let indent = line.len().saturating_sub(trimmed.len());
            if indent > 8 {
                continue;
            }
            if is_symbol_line(trimmed) {
                let compact: String = trimmed.chars().take(100).collect();
                syms.push(format!("  L{}: {}", idx + 1, compact));
            }
        }
        if !syms.is_empty() {
            let block = format!("{} ({} lines)\n{}\n", rel, text.lines().count(), syms.join("\n"));
            if out.len() + block.len() > max_chars {
                out.push_str("... [symbol map truncated]\n");
                break;
            }
            out.push_str(&block);
        }
    }
    out.trim_end().to_string()
}

fn is_symbol_line(t: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "def ",
        "async def ",
        "class ",
        "fn ",
        "pub fn ",
        "pub(crate) fn ",
        "async fn ",
        "pub async fn ",
        "struct ",
        "pub struct ",
        "enum ",
        "pub enum ",
        "trait ",
        "pub trait ",
        "impl ",
        "impl<",
        "func ",
        "type ",
        "export function ",
        "export async function ",
        "export class ",
        "export interface ",
        "export type ",
        "function ",
        "interface ",
    ];
    PREFIXES.iter().any(|p| t.starts_with(p))
}

fn error_signature(exit_code: i32, output: &str) -> u64 {
    let mut h = DefaultHasher::new();
    exit_code.hash(&mut h);
    // Hash last 400 chars (where the actual assertion/exception usually sits)
    let tail: String = output
        .chars()
        .rev()
        .take(400)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    tail.trim().hash(&mut h);
    h.finish()
}

pub fn collect_artifact_snapshot(artifacts_dir: &Path, max_total_chars: usize) -> String {
    let files = list_tree(artifacts_dir, 60);
    if files.is_empty() {
        return "(artifacts/ is empty)".to_string();
    }
    let header = format!(
        "Files:\n{}",
        files
            .iter()
            .map(|f| format!("- {}", f))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let mut chunks = vec![header.clone()];
    let mut used = header.len();

    for rel in files {
        if rel.starts_with("...") {
            continue;
        }
        let fp = artifacts_dir.join(&rel);
        let Ok(meta) = fs::symlink_metadata(&fp) else {
            continue;
        };
        if !meta.file_type().is_file() || meta.nlink() > 1 || meta.len() > 1_048_576 {
            continue;
        }
        let Ok(raw) = fs::read(&fp) else {
            continue;
        };
        if raw.iter().take(1024).any(|&b| b == 0) {
            chunks.push(format!("### {}\n(binary file, {} bytes)", rel, raw.len()));
            continue;
        }
        let remaining = max_total_chars.saturating_sub(used);
        if remaining <= 200 {
            chunks.push(format!(
                "### {}\n(omitted; snapshot budget reached, {} bytes)",
                rel,
                raw.len()
            ));
            continue;
        }
        let mut text = String::from_utf8_lossy(&raw).into_owned();
        let cap = remaining.min(12_000);
        if text.len() > cap {
            text = format!(
                "{}\n... [truncated; {} bytes total]",
                text.chars().take(cap).collect::<String>(),
                raw.len()
            );
        }
        let block = format!("### {}\n```\n{}\n```", rel, text);
        used += block.len();
        chunks.push(block);
    }
    chunks.join("\n\n")
}

/// Static system prompt using `$KILN_*` env vars (zero per-ant host paths!) so ALL parallel ants
/// share 100% of their KV-cache prefix on local inference servers (vLLM / Flare / SGLang).
fn build_system_prompt(_sb: &Sandbox, live_workspace: bool) -> String {
    let tool_guide = "Tools available inside your OS sandbox:\n\
        - `read_file(path, start_line?, end_line?)`: fast line-numbered file reads (supports $KILN_ARTIFACTS, $KILN_INPUTS, $KILN_WORK, $KILN_CHAMPION).\n\
        - `edit_file(path, target, replacement | edits, replace_all?)`: atomic exact-match search/replace (requires unique target unless replace_all=true) — prefer this over rewriting whole files via heredoc.\n\
        - `js_eval(code, timeout_sec?)`: Code Mode (Node.js) with prewired `kiln` SDK (`kiln.read`, `kiln.write`, `kiln.edit`, `kiln.files`, `kiln.grep`, `kiln.sh`, `kiln.check`, `kiln.mcp`) to batch multi-file search/edit/check loops in 1 turn without flooding context.\n\
        - `bash(script, timeout_sec?)`: multi-line bash scripts (compilers, tests, git, profilers).";
    if live_workspace {
        format!(
            "You are an autonomous software/systems engineer inside a live Linux container. There is no human to chat with.\n\
             - Task spec (READ-ONLY): $KILN_INPUTS/spec.md\n\
             - Scratch space: $KILN_WORK\n\n\
             {}\n\n\
             Goal: satisfy $KILN_INPUTS/spec.md directly inside the live container filesystem (e.g. /app or the paths named in the task). \
             Compile scratch binaries/tests in /tmp so you never leave untracked debris in the task directory. \
             Verify every requirement thoroughly, then stop calling tools immediately when complete.",
            tool_guide
        )
    } else {
        format!(
            "You are an autonomous worker inside an isolated OS sandbox. There is no human to chat with.\n\
             - Inputs (READ-ONLY): $KILN_INPUTS\n\
             - Workspace (read-write): $KILN_WORK\n\
             - Deliverables (read-write): $KILN_ARTIFACTS\n\n\
             {}\n\n\
             Goal: satisfy $KILN_INPUTS/spec.md and pass all executable checks in $KILN_INPUTS/checks (and ratchet_checks if present). \
             Place final deliverables in $KILN_ARTIFACTS.\n\
             Keep outputs focused. Stop calling tools only when deliverables are complete and verified.",
            tool_guide
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn build_epoch_seed(
    epoch: usize,
    sb: &Sandbox,
    inputs_dir: &Path,
    work_dir: &Path,
    artifacts_dir: &Path,
    cmd_history: &[String],
    gate_feedback: &str,
    teaching: &TeachingBundle,
    mcp_summary: &[String],
    extra_brief: &str,
    ratchet_check_names: &[String],
) -> String {
    let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 5000);
    let input_files = list_tree(inputs_dir, 40);
    let artifact_files = list_tree(artifacts_dir, 40);
    let work_files = list_tree(work_dir, 30);
    let state_note = read_bounded_file(&work_dir.join("STATE.md"), 1500);

    let mut parts = vec![format!("=== EPOCH {} (FRESH CONTEXT) ===", epoch)];
    parts.push(format!(
        "## spec.md\n{}",
        if spec_text.is_empty() {
            "(missing spec.md — inspect inputs directory)"
        } else {
            &spec_text
        }
    ));

    if !teaching.agents_md.is_empty() {
        let mut txt = teaching.agents_md.clone();
        if txt.len() > 3500 {
            txt = format!(
                "{}\n... [truncated; full AGENTS.md at {}/AGENTS.md]",
                txt.chars().take(3500).collect::<String>(),
                sb.inputs_path
            );
        }
        parts.push(format!("## AGENTS.md (project rules & conventions)\n{}", txt));
    }

    if !extra_brief.is_empty() {
        parts.push(format!(
            "## ACTIVE RATCHET TARGETS (BAR-RAISER CRITIQUE)\n{}",
            extra_brief.chars().take(4500).collect::<String>()
        ));
    }

    if !ratchet_check_names.is_empty() {
        parts.push(format!(
            "## ratchet_checks/ (at {}/ratchet_checks/ — MUST ALSO PASS)\n{}",
            sb.inputs_path,
            ratchet_check_names
                .iter()
                .map(|n| format!("- {}", n))
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }

    if !teaching.skills.is_empty() {
        let slines: Vec<String> = teaching
            .skills
            .iter()
            .map(|sk| {
                let d = if sk.description.is_empty() {
                    "(no description)"
                } else {
                    &sk.description
                };
                format!("- {}: {} -> {}/{}", sk.name, d, sb.inputs_path, sk.rel_skill_file)
            })
            .collect();
        parts.push(format!(
            "## skills (read SKILL.md via bash when relevant)\n{}",
            slines.join("\n")
        ));
    }

    if !mcp_summary.is_empty() {
        parts.push(format!(
            "## mcp (call via `mcp` CLI on $PATH: `mcp tools`, `mcp schema <srv> <tool>`, `mcp call <srv> <tool> '{{...}}'`)\n{}",
            mcp_summary.join("\n")
        ));
    }

    parts.push(format!(
        "## inputs/\n{}",
        if input_files.is_empty() {
            "(empty)".to_string()
        } else {
            input_files.join("\n")
        }
    ));
    parts.push(format!(
        "## artifacts/\n{}",
        if artifact_files.is_empty() {
            "(empty — deliverables go here)".to_string()
        } else {
            artifact_files.join("\n")
        }
    ));
    let sym_map = build_symbol_skeleton(artifacts_dir, 2200);
    if !sym_map.is_empty() {
        parts.push(format!("## artifacts/ symbol map (hot seed)\n{}", sym_map));
    }
    if !work_files.is_empty() {
        parts.push(format!("## work/\n{}", work_files.join("\n")));
        let work_syms = build_symbol_skeleton(work_dir, 1400);
        if !work_syms.is_empty() {
            parts.push(format!("## work/ symbol map\n{}", work_syms));
        }
    }
    if !state_note.is_empty() {
        parts.push(format!("## work/STATE.md\n{}", state_note));
    }
    if !cmd_history.is_empty() {
        let start = cmd_history.len().saturating_sub(25);
        parts.push(format!(
            "## recent command history\n{}",
            cmd_history[start..].join("\n")
        ));
    }
    if !gate_feedback.is_empty() {
        parts.push(format!(
            "## VERIFICATION FEEDBACK (MUST RESOLVE)\n{}",
            gate_feedback
        ));
    }
    parts.push("Proceed using read_file, edit_file, js_eval, or bash.".to_string());
    parts.join("\n\n")
}

async fn run_breaker_pass(
    llm: &LLMClient,
    inputs_dir: &Path,
    artifacts_dir: &Path,
    checks: &[CheckResult],
    agents_md: &str,
) -> anyhow::Result<(bool, String, u64, u64)> {
    let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 6000);
    let art_snap = collect_artifact_snapshot(artifacts_dir, 14000);
    let checks_txt = if checks.is_empty() {
        "(no automated checks)".to_string()
    } else {
        checks
            .iter()
            .map(|c| format!("- {}: {} (exit {})", c.name, if c.passed { "PASS" } else { "FAIL" }, c.exit_code))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let agents_block = if agents_md.is_empty() {
        String::new()
    } else {
        format!("\n\n## AGENTS.md Conventions\n{}", agents_md.chars().take(3000).collect::<String>())
    };
    let messages = vec![
        json!({
            "role": "system",
            "content": "You are an adversarial, fresh-context artifact reviewer. Inspect ONLY the specification, AGENTS.md conventions, and produced artifacts for unmet requirements, spec gaming, missing edge cases, or broken behavior. If artifacts genuinely satisfy the spec with no material defects, reply with exact first line: PASS\nOtherwise reply with exact first line: FAIL\nfollowed by concise bullet points of concrete defects."
        }),
        json!({
            "role": "user",
            "content": format!("## Specification\n{}{}\n\n## Check Results\n{}\n\n## Artifacts\n{}", spec_text, agents_block, checks_txt, art_snap)
        }),
    ];
    let resp = llm.chat(&messages, None, Some(0.2)).await?;
    let text = resp.content.trim().to_string();
    let passed = text
        .lines()
        .next()
        .map(|l| l.trim().to_ascii_uppercase().starts_with("PASS"))
        .unwrap_or(false);
    Ok((passed, text, resp.prompt_tokens, resp.completion_tokens))
}

#[allow(clippy::too_many_arguments)]
pub async fn run_single(
    run_id: String,
    inputs_dir: &Path,
    run_dir: &Path,
    llm: LLMClient,
    config: &RunConfig,
    teaching: Option<Arc<TeachingBundle>>,
    mcp_socket: Option<PathBuf>,
    mcp_summary: Vec<String>,
    extra_checks: Vec<PathBuf>,
    seed_artifacts_dir: Option<&Path>,
    extra_brief: String,
    quiet: bool,
) -> RunSummary {
    run_single_with_ref(
        run_id,
        inputs_dir,
        run_dir,
        llm,
        config,
        teaching,
        mcp_socket,
        mcp_summary,
        extra_checks,
        seed_artifacts_dir,
        None,
        extra_brief,
        quiet,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn run_single_with_ref(
    run_id: String,
    inputs_dir: &Path,
    run_dir: &Path,
    llm: LLMClient,
    config: &RunConfig,
    teaching: Option<Arc<TeachingBundle>>,
    mcp_socket: Option<PathBuf>,
    mcp_summary: Vec<String>,
    extra_checks: Vec<PathBuf>,
    seed_artifacts_dir: Option<&Path>,
    ref_champion_dir: Option<&Path>,
    extra_brief: String,
    quiet: bool,
) -> RunSummary {
    let start = Instant::now();
    let work_dir = run_dir.join("work");
    let artifacts_dir = run_dir.join("artifacts");
    let trace_path = run_dir.join("trace.jsonl");
    let checks_path = run_dir.join("checks.json");
    let breaker_path = run_dir.join("breaker.md");

    let _ = fs::create_dir_all(run_dir);
    if let Some(seed_dir) = seed_artifacts_dir {
        if seed_dir.is_dir() {
            let _ = copy_tree_cow(seed_dir, &artifacts_dir);
        }
    }

    let teaching_arc = match teaching {
        Some(t) => t,
        None => Arc::new(
            load_teaching_bundle(
                inputs_dir.parent().unwrap_or(inputs_dir),
                inputs_dir,
                None,
                &[],
                None,
            )
            .unwrap_or_default(),
        ),
    };

    let owned_proxy = if mcp_socket.is_none() && !teaching_arc.mcp_servers.is_empty() {
        let sock = PathBuf::from(format!(
            "/tmp/kiln-mcp-{:08x}.sock",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u32)
                .unwrap_or(0)
        ));
        MCPProxy::start(&teaching_arc.mcp_servers, sock).await.ok()
    } else {
        None
    };

    let active_sock = mcp_socket.or_else(|| owned_proxy.as_ref().map(|p| p.socket_path.clone()));
    let active_mcp_summary = if !mcp_summary.is_empty() {
        mcp_summary
    } else {
        owned_proxy.as_ref().map(|p| p.summary_lines()).unwrap_or_default()
    };

    let mut summary = RunSummary {
        run_id: run_id.clone(),
        status: "failed".to_string(),
        backend: config.sandbox.backend.clone(),
        model: llm.model.clone(),
        epochs: 0,
        turns: 0,
        prompt_tokens: 0,
        cached_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        duration_s: 0.0,
        checks_passed: 0,
        checks_total: 0,
        all_checks_passed: false,
        score: None,
        breaker_passed: None,
        breaker_notes: String::new(),
        artifact_files: Vec::new(),
        checks: Vec::new(),
        final_note: String::new(),
        error: String::new(),
    };

    let mut sb = match Sandbox::new(
        config.sandbox.clone(),
        inputs_dir,
        &work_dir,
        &artifacts_dir,
        teaching_arc.skills.clone(),
        extra_checks.clone(),
        ref_champion_dir,
        active_sock.as_deref(),
    ) {
        Ok(s) => s,
        Err(e) => {
            summary.status = "error".to_string();
            summary.error = e.to_string();
            return summary;
        }
    };
    summary.backend = sb.backend.clone();

    let mut trace_buf: Vec<String> = Vec::with_capacity(64);
    let mut cmd_history: Vec<String> = Vec::new();
    let mut gate_feedback = String::new();
    let mut breaker_rounds = 0usize;
    let mut check_scripts = discover_checks(inputs_dir);
    check_scripts.extend(extra_checks.iter().cloned());
    let ratchet_names: Vec<String> = extra_checks
        .iter()
        .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
        .collect();
    let tools = worker_tool_schemas(config.code_mode);
    let mut js_seq: usize = 0;

    let emit = |msg: &str| {
        if !quiet {
            eprintln!("[{}] {}", run_id, msg);
        }
    };

    let run_res: anyhow::Result<()> = async {
        sb.start().await?;
        emit(&format!("started (sandbox={}, model={})", sb.backend, llm.model));
        let sys_prompt = build_system_prompt(&sb, config.live_workspace);

        for epoch in 1..=config.max_epochs {
            let wall_expired = config
                .max_wall_s
                .map(|lim| start.elapsed().as_secs() >= lim)
                .unwrap_or(false);
            if summary.total_tokens >= config.max_total_tokens || wall_expired {
                if wall_expired {
                    emit(&format!("hit max_wall_s ({}s)", config.max_wall_s.unwrap_or(0)));
                } else {
                    emit(&format!("hit max_total_tokens ({})", config.max_total_tokens));
                }
                break;
            }
            summary.epochs = epoch;
            let seed = build_epoch_seed(
                epoch,
                &sb,
                inputs_dir,
                &work_dir,
                &artifacts_dir,
                &cmd_history,
                &gate_feedback,
                &teaching_arc,
                &active_mcp_summary,
                &extra_brief,
                &ratchet_names,
            );
            gate_feedback.clear();
            let mut messages = vec![
                json!({"role": "system", "content": sys_prompt}),
                json!({"role": "user", "content": seed}),
            ];
            let mut soft_nudged = false;
            let soft_limit = (config.max_epoch_tokens * 4) / 5;
            let mut agent_declared_done = false;
            let mut consecutive_failures = 0usize;
            let mut last_err_sig: Option<u64> = None;
            let mut repeated_err_count = 0usize;
            let mut tunneling_reset = false;

            trace_buf.push(json!({"type": "epoch_start", "epoch": epoch, "seed_chars": seed.len()}).to_string());

            for turn in 1..=config.max_turns_per_epoch {
                let wall_now = start.elapsed().as_secs();
                if summary.total_tokens >= config.max_total_tokens
                    || config.max_wall_s.map(|lim| wall_now >= lim).unwrap_or(false)
                {
                    break;
                }
                let resp = llm.chat(&messages, Some(&tools), None).await?;
                summary.turns += 1;
                summary.prompt_tokens += resp.prompt_tokens;
                summary.cached_tokens += resp.cached_tokens;
                summary.completion_tokens += resp.completion_tokens;
                summary.total_tokens += resp.total_tokens;
                if let Some(ref meter) = config.live_tokens {
                    meter.record(resp.prompt_tokens, resp.cached_tokens, resp.completion_tokens, resp.total_tokens);
                }
                // Measure actual conversation context size (prompt_tokens), NOT ephemeral reasoning completion_tokens
                // which are stripped from subsequent turns and would otherwise cause premature sawtooth resets!
                let epoch_ctx_tokens = resp.prompt_tokens;
                messages.push(resp.raw_message.clone());

                if resp.tool_calls.is_empty() {
                    agent_declared_done = true;
                    let note_clean: String = resp
                        .content
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .chars()
                        .take(280)
                        .collect();
                    if !note_clean.is_empty() {
                        summary.final_note = note_clean.clone();
                    }
                    trace_buf.push(
                        json!({
                            "type": "declare_done",
                            "epoch": epoch,
                            "turn": turn,
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "note": note_clean,
                        })
                        .to_string(),
                    );
                    break;
                }

                for tc in &resp.tool_calls {
                    let res = match tc.name.as_str() {
                        "read_file" => {
                            let r = exec_read_file(
                                &tc.arguments,
                                &sb,
                                &work_dir,
                                &artifacts_dir,
                                inputs_dir,
                                ref_champion_dir,
                                config.live_workspace,
                            )
                            .await;
                            let p = tc.arguments.get("path").and_then(|v| v.as_str()).unwrap_or("");
                            cmd_history.push(format!("read_file {}  # exit {}", p, r.exit_code));
                            r
                        }
                        "edit_file" => {
                            let r = exec_edit_file(
                                &tc.arguments,
                                &sb,
                                &work_dir,
                                &artifacts_dir,
                                inputs_dir,
                                ref_champion_dir,
                                config.live_workspace,
                            )
                            .await;
                            let p = tc.arguments.get("path").and_then(|v| v.as_str()).unwrap_or("");
                            cmd_history.push(format!("edit_file {}  # exit {}", p, r.exit_code));
                            r
                        }
                        "js_eval" => {
                            js_seq += 1;
                            let r = exec_js_eval(&tc.arguments, &sb, &work_dir, js_seq).await;
                            let preview: String = tc
                                .arguments
                                .get("code")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .split_whitespace()
                                .collect::<Vec<_>>()
                                .join(" ")
                                .chars()
                                .take(90)
                                .collect();
                            cmd_history.push(format!("js_eval {}  # exit {}", preview, r.exit_code));
                            r
                        }
                        "bash" => {
                            let (cmd, timeout_override) = extract_bash_args(&tc.arguments);
                            if cmd.is_empty() {
                                ExecResult {
                                    command: String::new(),
                                    exit_code: 2,
                                    output: "[error: empty script]".to_string(),
                                    truncated: false,
                                    total_lines: 1,
                                    total_bytes: 20,
                                    spill_path: String::new(),
                                    cwd: sb.work_path.clone(),
                                    duration_s: 0.0,
                                    timed_out: false,
                                }
                            } else {
                                let r = sb.exec(&cmd, timeout_override).await;
                                let one_line: String = cmd
                                    .split_whitespace()
                                    .collect::<Vec<_>>()
                                    .join(" ")
                                    .chars()
                                    .take(110)
                                    .collect();
                                cmd_history.push(format!("$ {}  # exit {}", one_line, r.exit_code));
                                r
                            }
                        }
                        other => ExecResult {
                            command: other.to_string(),
                            exit_code: 2,
                            output: format!(
                                "[error: unknown tool '{}'. Valid tools are: bash, read_file, edit_file, js_eval.]",
                                other
                            ),
                            truncated: false,
                            total_lines: 1,
                            total_bytes: 80,
                            spill_path: String::new(),
                            cwd: sb.work_path.clone(),
                            duration_s: 0.0,
                            timed_out: false,
                        },
                    };

                    if res.exit_code != 0 {
                        consecutive_failures += 1;
                        let sig = error_signature(res.exit_code, &res.output);
                        if last_err_sig == Some(sig) {
                            repeated_err_count += 1;
                        } else {
                            last_err_sig = Some(sig);
                            repeated_err_count = 1;
                        }
                    } else {
                        consecutive_failures = 0;
                        last_err_sig = None;
                        repeated_err_count = 0;
                    }

                    // Freehand-style live runtime meter so the model self-paces its context, tokens, and wall budget
                    let elapsed_s = start.elapsed().as_secs();
                    let cache_pct = if resp.prompt_tokens > 0 {
                        (resp.cached_tokens.min(resp.prompt_tokens) * 100) / resp.prompt_tokens
                    } else {
                        0
                    };
                    let wall_str = match config.max_wall_s {
                        Some(lim) => format!("wall={}s/{}s", elapsed_s, lim),
                        None => format!("wall={}s", elapsed_s),
                    };
                    let meter = format!(
                        "[exit={} | {}s | cwd={} | turn={}/{} | ctx={:.1}k/{:.0}k ({}% cached) | out={:.1}k | {}]",
                        res.exit_code,
                        res.duration_s,
                        res.cwd,
                        turn,
                        config.max_turns_per_epoch,
                        epoch_ctx_tokens as f64 / 1000.0,
                        config.max_epoch_tokens as f64 / 1000.0,
                        cache_pct,
                        summary.completion_tokens as f64 / 1000.0,
                        wall_str,
                    );
                    let mut tool_out = format!("{}\n{}", res.output.trim_end(), meter)
                        .trim()
                        .to_string();

                    if !soft_nudged && epoch_ctx_tokens >= soft_limit {
                        soft_nudged = true;
                        tool_out.push_str(
                            "\n[kiln: epoch context at 80%; reset coming soon — if unfinished, write <=10 lines to STATE.md noting what failed and next hypothesis]",
                        );
                    }

                    if let Some(wall_lim) = config.max_wall_s {
                        let warn_at = (wall_lim * 75) / 100;
                        if elapsed_s >= warn_at {
                            let rem = wall_lim.saturating_sub(elapsed_s);
                            if config.live_workspace {
                                tool_out.push_str(&format!(
                                    "\n[kiln: DEADLINE WARNING — {}s remaining! IMMEDIATELY finalize and verify your live changes, then stop calling tools.]",
                                    rem
                                ));
                            } else {
                                tool_out.push_str(&format!(
                                    "\n[kiln: DEADLINE WARNING — {}s remaining! IMMEDIATELY write your best working deliverable to {} now, verify checks pass, and stop calling tools.]",
                                    rem, sb.artifacts_path
                                ));
                            }
                        }
                    }

                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_out,
                    }));
                    trace_buf.push(
                        json!({
                            "type": "bash",
                            "epoch": epoch,
                            "turn": turn,
                            "tool": tc.name,
                            "command": res.command,
                            "exit_code": res.exit_code,
                            "duration_s": res.duration_s,
                            "truncated": res.truncated,
                            "total_lines": res.total_lines,
                            "spill_path": res.spill_path,
                            "epoch_tokens": epoch_ctx_tokens,
                            "cached_tokens": resp.cached_tokens,
                        })
                        .to_string(),
                    );

                    if epoch < config.max_epochs && (repeated_err_count >= 3 || consecutive_failures >= 8) {
                        tunneling_reset = true;
                        let tail: String = res
                            .output
                            .trim()
                            .chars()
                            .rev()
                            .take(1000)
                            .collect::<String>()
                            .chars()
                            .rev()
                            .collect();
                        gate_feedback = format!(
                            "Early fresh-context reset triggered (detected tunneling: {} repeated / {} consecutive failing commands).\n\
                             Re-evaluate from first principles. Last failing output (exit {}):\n```\n{}\n```",
                            repeated_err_count, consecutive_failures, res.exit_code, tail
                        );
                    }
                }

                if tunneling_reset {
                    emit(&format!(
                        "epoch {} detected tunneling ({}x) -> early fresh-context reset",
                        epoch,
                        repeated_err_count.max(consecutive_failures)
                    ));
                    trace_buf.push(
                        json!({
                            "type": "tunneling_reset",
                            "epoch": epoch,
                            "turn": turn,
                            "repeated_errors": repeated_err_count,
                            "consecutive_failures": consecutive_failures,
                        })
                        .to_string(),
                    );
                    break;
                }

                if epoch_ctx_tokens >= config.max_epoch_tokens {
                    emit(&format!(
                        "epoch {} hit context cap ({} tok) -> sawtooth reset",
                        epoch, epoch_ctx_tokens
                    ));
                    break;
                }
            }

            let wall_hit = config
                .max_wall_s
                .map(|lim| start.elapsed().as_secs() >= lim)
                .unwrap_or(false);
            let hit_budget = summary.total_tokens >= config.max_total_tokens || wall_hit;
            if agent_declared_done || hit_budget || epoch == config.max_epochs {
                let art_files = list_tree(&artifacts_dir, 60);
                let mut check_results = Vec::new();
                for script in &check_scripts {
                    let (rc, out, dur) = sb.run_check_script(script, 120).await;
                    let score = if rc == 0 { parse_kiln_score(&out) } else { None };
                    let clipped = if out.len() > 3000 {
                        out.chars().skip(out.chars().count().saturating_sub(3000)).collect()
                    } else {
                        out
                    };
                    check_results.push(CheckResult {
                        name: script
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("check")
                            .to_string(),
                        exit_code: rc,
                        passed: rc == 0,
                        output: clipped,
                        duration_s: dur,
                        score,
                    });
                }

                summary.checks_total = check_results.len();
                summary.checks_passed = check_results.iter().filter(|c| c.passed).count();
                let artifacts_nonempty = config.live_workspace || !art_files.is_empty();
                let checks_ok = check_results.iter().all(|c| c.passed) && artifacts_nonempty;
                summary.all_checks_passed = checks_ok;
                summary.score = if checks_ok {
                    check_results.iter().filter_map(|c| c.score).last()
                } else {
                    None
                };
                summary.artifact_files = art_files;
                summary.checks = check_results;

                let _ = fs::write(
                    &checks_path,
                    serde_json::to_string_pretty(&summary.checks).unwrap_or_default(),
                );
                trace_buf.push(
                    json!({
                        "type": "verify",
                        "epoch": epoch,
                        "checks_passed": summary.checks_passed,
                        "checks_total": summary.checks_total,
                        "artifacts_count": summary.artifact_files.len(),
                        "ok": checks_ok,
                    })
                    .to_string(),
                );

                if !checks_ok {
                    let mut fail_lines = Vec::new();
                    if !artifacts_nonempty {
                        fail_lines.push(format!(
                            "- {} is empty! Place your final deliverables there.",
                            sb.artifacts_path
                        ));
                    }
                    for c in &summary.checks {
                        if !c.passed {
                            let tail: String = c
                                .output
                                .trim()
                                .chars()
                                .rev()
                                .take(1500)
                                .collect::<String>()
                                .chars()
                                .rev()
                                .collect();
                            fail_lines.push(format!(
                                "### CHECK FAILED: {} (exit {})\n```\n{}\n```",
                                c.name, c.exit_code, tail
                            ));
                        }
                    }
                    gate_feedback = fail_lines.join("\n\n");
                    emit(&format!(
                        "epoch {} verify failed ({}/{} checks)",
                        epoch, summary.checks_passed, summary.checks_total
                    ));
                    if hit_budget {
                        break;
                    }
                    continue;
                }

                if config.breaker && breaker_rounds < config.max_breaker_rounds {
                    breaker_rounds += 1;
                    let (b_pass, b_text, b_pt, b_ct) = run_breaker_pass(
                        &llm,
                        inputs_dir,
                        &artifacts_dir,
                        &summary.checks,
                        &teaching_arc.agents_md,
                    )
                    .await?;
                    summary.prompt_tokens += b_pt;
                    summary.completion_tokens += b_ct;
                    summary.total_tokens += b_pt + b_ct;
                    summary.breaker_passed = Some(b_pass);
                    summary.breaker_notes = b_text.clone();
                    let _ = fs::write(&breaker_path, format!("{}\n", b_text));
                    trace_buf.push(
                        json!({
                            "type": "breaker",
                            "epoch": epoch,
                            "passed": b_pass,
                            "notes": b_text.chars().take(500).collect::<String>(),
                        })
                        .to_string(),
                    );
                    if !b_pass && epoch < config.max_epochs {
                        gate_feedback = format!(
                            "Automated checks passed, but a fresh-context Breaker review found defects:\n\n{}",
                            b_text
                        );
                        emit(&format!("epoch {} breaker rejected -> retrying in fresh epoch", epoch));
                        continue;
                    }
                }

                summary.status = "passed".to_string();
                emit(&format!(
                    "PASSED (epochs={}, turns={}, checks={}/{}, tokens={})",
                    summary.epochs, summary.turns, summary.checks_passed, summary.checks_total, summary.total_tokens
                ));
                break;
            }
        }
        summary.artifact_files = list_tree(&artifacts_dir, 60);
        Ok(())
    }
    .await;

    if let Err(e) = run_res {
        summary.status = "error".to_string();
        summary.error = e.to_string();
        emit(&format!("ERROR: {}", summary.error));
    }

    sb.close().await;
    if let Some(proxy) = owned_proxy {
        proxy.close().await;
    }

    summary.duration_s = (start.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    if !trace_buf.is_empty() {
        let _ = fs::write(&trace_path, trace_buf.join("\n") + "\n");
    }
    let _ = fs::write(
        run_dir.join("result.json"),
        serde_json::to_string_pretty(&summary).unwrap_or_default(),
    );

    summary
}
