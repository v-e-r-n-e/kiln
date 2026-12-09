//! Async Monotonic Ratchet Engine + Executable Bar-Raiser + King-of-the-Hill Judge.
//! Handles both multi-round Ratchet mode (default) and flat Best-of-N (`--rounds 1`)
//! at up to 1,000 concurrent Tokio tasks bounded by `exec_slots`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::llm::{bash_tool_schema, LLMClient};
use crate::mcp::MCPProxy;
use crate::runner::{
    collect_artifact_snapshot, discover_checks, read_bounded_file, run_single, RunConfig,
    RunSummary,
};
use crate::sandbox::{copy_tree_cow, Sandbox, NONINTERACTIVE_ENV};
use crate::teach::{load_teaching_bundle, TeachingBundle};

const AMBITION_TIERS: &[(&str, &str)] = &[
    (
        "L2 — Hardened & Adversarial",
        "Attack boundary values, malformed/corrupt inputs (including raw non-UTF-8 bytes), \
         encoding/escaping/dash-prefix flags, missing files/dirs, wrong arity, exit codes, and \
         crash resilience under randomized fuzz inputs. Any unhandled exception, traceback, or \
         toy shortcut is a concrete defect.",
    ),
    (
        "L3 — Production, Scale & Ergonomics",
        "Attack scale and performance (stress-test with thousands of records, check latency and \
         absence of quadratic blowups), atomicity/durability/concurrency safety, clean CLI \
         ergonomics (--help, stderr diagnostics, stdin/stdout piping), and zero stubs/TODOs.",
    ),
    (
        "L4 — Reference-Grade (100x Bar)",
        "Compare ruthlessly against a category-defining production exemplar in this domain. Find \
         the deepest structural weaknesses, missing real-world invariants, or edge cases that \
         would immediately expose this as a toy LLM prototype to a staff engineer.",
    ),
];

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JudgeResult {
    pub best_run: Option<String>,
    pub ranking: Vec<String>,
    pub scores: BTreeMap<String, f64>,
    pub rationale: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarRaiserResult {
    pub round_num: usize,
    pub tier: String,
    pub accepted_checks: Vec<String>,
    #[serde(default)]
    pub accepted_failures: BTreeMap<String, String>,
    pub rejected_checks: Vec<String>,
    pub critique: String,
    pub turns: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub duration_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoundRecord {
    pub round_num: usize,
    pub tier: String,
    pub champion_before: Option<String>,
    pub champion_after: Option<String>,
    pub champion_advanced: bool,
    pub locked_checks_count: usize,
    pub active_ratchet_checks: Vec<String>,
    pub evaporated_checks: Vec<String>,
    pub runs: Vec<RunSummary>,
    pub judge: Option<JudgeResult>,
    pub bar_raiser: Option<BarRaiserResult>,
    pub duration_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RatchetSummary {
    pub batch_id: String,
    pub project_dir: String,
    pub model: String,
    pub raiser_model: String,
    pub sandbox: String,
    pub anchor: String,
    pub max_rounds: usize,
    pub challengers_per_round: usize,
    pub concurrency: usize,
    pub exec_slots: usize,
    pub duration_s: f64,
    pub total_tokens: u64,
    pub champion_ref: Option<String>,
    pub champion_artifacts_dir: Option<String>,
    pub final_checks_passed: usize,
    pub final_checks_total: usize,
    pub rounds: Vec<RoundRecord>,
}

fn tier_for_raiser(after_round: usize) -> (&'static str, &'static str) {
    let idx = after_round.saturating_sub(1).min(AMBITION_TIERS.len() - 1);
    AMBITION_TIERS[idx]
}

fn deterministic_rank_key(r: &RunSummary) -> (u8, u8, i64, u8, i64, i8, i64, i64) {
    let ratio_milli = if r.checks_total > 0 {
        ((r.checks_passed as f64 / r.checks_total as f64) * 1000.0) as i64
    } else if r.all_checks_passed {
        1000
    } else {
        0
    };
    let (has_score, score_scaled) = match r.score {
        Some(s) if s.is_finite() => (1u8, (s * 1_000_000.0).round() as i64),
        _ => (0u8, i64::MIN),
    };
    let br = match r.breaker_passed {
        Some(true) => 1,
        None => 0,
        Some(false) => -1,
    };
    (
        if r.status == "passed" { 1 } else { 0 },
        if r.all_checks_passed { 1 } else { 0 },
        ratio_milli,
        has_score,
        score_scaled,
        br,
        -(r.total_tokens as i64),
        -((r.duration_s * 100.0) as i64),
    )
}

fn syntax_check_script(script: &Path) -> (bool, String) {
    let is_py = script.extension().and_then(|s| s.to_str()) == Some("py");
    let out = if is_py {
        std::process::Command::new("python3")
            .args(["-m", "py_compile"])
            .arg(script)
            .output()
    } else {
        std::process::Command::new("/bin/bash")
            .arg("-n")
            .arg(script)
            .output()
    };
    match out {
        Ok(o) => {
            let txt = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            (o.status.success(), txt.trim().to_string())
        }
        Err(e) => (false, e.to_string()),
    }
}

async fn run_script_against_dir(
    script: &Path,
    artifacts_dir: &Path,
    inputs_dir: &Path,
    exec_slots: &Arc<Semaphore>,
) -> (i32, String) {
    let _permit = exec_slots.acquire().await.expect("exec_slots");
    let is_py = script.extension().and_then(|s| s.to_str()) == Some("py");
    let mut cmd = if is_py {
        let mut c = tokio::process::Command::new("python3");
        c.arg(script);
        c
    } else {
        let mut c = tokio::process::Command::new("/bin/bash");
        c.arg(script);
        c
    };
    cmd.env_clear();
    for (k, v) in std::env::vars() {
        let u = k.to_ascii_uppercase();
        if !(u.contains("API_KEY") || u.contains("TOKEN") || u.contains("SECRET") || u.contains("PASSWORD")) {
            cmd.env(k, v);
        }
    }
    for (k, v) in NONINTERACTIVE_ENV {
        cmd.env(k, v);
    }
    let art_abs = fs::canonicalize(artifacts_dir).unwrap_or_else(|_| artifacts_dir.to_path_buf());
    let inp_abs = fs::canonicalize(inputs_dir).unwrap_or_else(|_| inputs_dir.to_path_buf());
    cmd.env("KILN_ARTIFACTS", &art_abs)
        .env("KILN_WORK", &art_abs)
        .env("KILN_INPUTS", &inp_abs)
        .current_dir(&art_abs)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    match tokio::time::timeout(std::time::Duration::from_secs(45), cmd.output()).await {
        Ok(Ok(o)) => {
            let txt = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            (o.status.code().unwrap_or(1), txt.trim().to_string())
        }
        Ok(Err(e)) => (127, e.to_string()),
        Err(_) => (124, "[timed out after 45s]".to_string()),
    }
}

fn commit_champion_snapshot(champ_repo: &Path, src_artifacts: &Path, message: &str) {
    let _ = fs::create_dir_all(champ_repo);
    if !champ_repo.join(".git").exists() {
        let _ = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(champ_repo)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .status();
        let _ = std::process::Command::new("git")
            .args(["config", "user.email", "kiln@local"])
            .current_dir(champ_repo)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .status();
        let _ = std::process::Command::new("git")
            .args(["config", "user.name", "kiln-ratchet"])
            .current_dir(champ_repo)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .status();
    }
    if let Ok(rd) = fs::read_dir(champ_repo) {
        for e in rd.flatten() {
            if e.file_name() == ".git" {
                continue;
            }
            let p = e.path();
            if p.is_dir() {
                let _ = fs::remove_dir_all(p);
            } else {
                let _ = fs::remove_file(p);
            }
        }
    }
    if let Ok(rd) = fs::read_dir(src_artifacts) {
        for e in rd.flatten() {
            let src = e.path();
            let dst = champ_repo.join(e.file_name());
            if src.is_dir() {
                let _ = copy_tree_cow(&src, &dst);
            } else {
                let _ = fs::copy(&src, &dst);
            }
        }
    }
    let _ = std::process::Command::new("git")
        .args(["add", "-A"])
        .current_dir(champ_repo)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .status();
    let _ = std::process::Command::new("git")
        .args(["commit", "-q", "-m", message, "--allow-empty"])
        .current_dir(champ_repo)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .status();
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_bar_raiser(
    round_num: usize,
    inputs_dir: &Path,
    champion_dir: &Path,
    raiser_work_root: &Path,
    ratchet_checks_dir: &Path,
    existing_check_names: &[String],
    llm: &LLMClient,
    config: &RunConfig,
    teaching: &TeachingBundle,
    anchor: &str,
    max_turns: usize,
    quiet: bool,
) -> BarRaiserResult {
    let start = Instant::now();
    let (tier_name, tier_guidance) = tier_for_raiser(round_num);
    let work_dir = raiser_work_root.join("work");
    let dummy_arts = raiser_work_root.join("artifacts");
    let new_checks_dir = work_dir.join("new_checks");
    let _ = fs::create_dir_all(&new_checks_dir);

    let mut res = BarRaiserResult {
        round_num,
        tier: tier_name.to_string(),
        accepted_checks: Vec::new(),
        accepted_failures: BTreeMap::new(),
        rejected_checks: Vec::new(),
        critique: String::new(),
        turns: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        duration_s: 0.0,
    };

    let emit = |msg: &str| {
        if !quiet {
            eprintln!("[raiser-r{:02}] {}", round_num, msg);
        }
    };

    let mut sb_cfg = config.sandbox.clone();
    sb_cfg.allow_network = false;
    let mut sb = match Sandbox::new(
        sb_cfg,
        inputs_dir,
        &work_dir,
        &dummy_arts,
        Vec::new(),
        Vec::new(),
        Some(champion_dir),
        None,
    ) {
        Ok(s) => s,
        Err(e) => {
            emit(&format!("ERROR: {}", e));
            return res;
        }
    };

    let inner: Result<()> = async {
        sb.start().await?;
        emit(&format!(
            "started ({}, sandbox={}, model={})",
            tier_name, sb.backend, llm.model
        ));
        let champ_vis = sb.champion_path.clone().unwrap_or_default();
        let anchor_line = if anchor.is_empty() {
            "Compare directly against a category-defining production tool in this domain, not against toy LLM demos.".to_string()
        } else {
            format!("Gold-standard reference anchor: {}. Compare directly against {}, not against toy LLM demos.", anchor, anchor)
        };

        let sys_prompt = format!(
            "You are a ruthless, perfectionist Bar-Raiser inside an isolated OS sandbox. There is no human to chat with.\n\
             - Spec & inputs (READ-ONLY): {}\n\
             - Current Champion artifact (READ-ONLY): {}\n\
             - Your workspace (read-write): {}\n\n\
             TOY BAN: You are FORBIDDEN from declaring 'good enough for an MVP'. \
             Your sole mission is to tear apart the current Champion, execute and fuzz it via `bash`, \
             find the highest-impact real defects or ambition gaps, and encode them as reproducible failing check scripts.\n\
             {}\n\n\
             Budget discipline: you have {} total bash turns. Spend at most half probing/fuzzing, then IMMEDIATELY write \
             your scripts to {}/new_checks/ and verify they fail on the Champion!\n\n\
             Rules for emitted check scripts:\n\
             1. Write 1 to 3 self-contained executable scripts into {}/new_checks/ named `r{:02}_<short_slug>.sh`.\n\
             2. Every script MUST start with `#!/usr/bin/env bash` and `set -euo pipefail`, read the artifact ONLY from `$KILN_ARTIFACTS`, \
                use `TMP=\"$(mktemp -d)\"; trap 'rm -rf \"$TMP\"' EXIT` (never mutating `$KILN_ARTIFACTS`), need NO network, and finish in <20s.\n\
             3. Stay 100% faithful to spec.md (do not contradict spec.md or existing checks) while enforcing ruthless real-world quality. \
                Verify every test input you generate obeys spec.md constraints (never crash your own check harness). \
                OS portability note: on macOS (`darwin`), `resource.getrusage().ru_maxrss` is BYTES whereas on Linux it is KiB — divide by 1024*1024 on darwin, 1024 on linux.\n\
             4. Verify every script EXITS NON-ZERO right now with:\n\
                `KILN_ARTIFACTS=\"{}\" bash {}/new_checks/r{:02}_*.sh`\n\
                Delete any script that exits 0 on the Champion.\n\
             5. Write a concise {}/critique.md summarizing the exact flaws found and what a 10x stronger implementation must do.",
            sb.inputs_path,
            champ_vis,
            sb.work_path,
            anchor_line,
            max_turns,
            sb.work_path,
            sb.work_path,
            round_num,
            champ_vis,
            sb.work_path,
            round_num,
            sb.work_path
        );

        let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 4500);
        let champ_snap = collect_artifact_snapshot(champion_dir, 8000);
        let agents_block = if teaching.agents_md.is_empty() {
            String::new()
        } else {
            format!(
                "\n\n## AGENTS.md\n{}",
                teaching.agents_md.chars().take(2000).collect::<String>()
            )
        };
        let existing_block = if existing_check_names.is_empty() {
            "(none)".to_string()
        } else {
            existing_check_names
                .iter()
                .map(|n| format!("- {}", n))
                .collect::<Vec<_>>()
                .join("\n")
        };

        let user_seed = format!(
            "=== BAR-RAISER ROUND {}: {} ===\n\n## Tier Mandate\n{}\n\n## spec.md\n{}{}\n\n\
             ## Already-Passing Checks (do not contradict these)\n{}\n\n\
             ## Current Champion Snapshot ({})\n{}\n\n\
             Probe and fuzz {} via bash, then write 1-3 verified failing check scripts to {}/new_checks/ and {}/critique.md.",
            round_num, tier_name, tier_guidance, spec_text, agents_block, existing_block, champ_vis, champ_snap, champ_vis, sb.work_path, sb.work_path
        );

        let mut messages = vec![
            json!({"role": "system", "content": sys_prompt}),
            json!({"role": "user", "content": user_seed}),
        ];
        let tools = bash_tool_schema();
        let nudge_turn = max_turns.saturating_sub(4).max(1);

        for turn in 1..=max_turns {
            let resp = llm.chat(&messages, Some(&tools), None).await?;
            res.turns = turn;
            res.prompt_tokens += resp.prompt_tokens;
            res.completion_tokens += resp.completion_tokens;
            messages.push(resp.raw_message.clone());

            if resp.tool_calls.is_empty() {
                break;
            }

            for tc in &resp.tool_calls {
                let cmd = tc
                    .arguments
                    .get("command")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let mut out_txt = if cmd.is_empty() {
                    "[error: empty command]".to_string()
                } else {
                    let ex = sb.exec(&cmd, None).await;
                    format!(
                        "{}\n[exit={} | {}s | cwd={}]",
                        ex.output.trim_end(),
                        ex.exit_code,
                        ex.duration_s,
                        ex.cwd
                    )
                    .trim()
                    .to_string()
                };

                // Critical countdown nudge so the Bar-Raiser ALWAYS writes its checks before turn limit!
                let remaining = max_turns.saturating_sub(turn);
                let has_scripts = fs::read_dir(&new_checks_dir)
                    .map(|mut rd| rd.next().is_some())
                    .unwrap_or(false);
                if turn >= nudge_turn && !has_scripts && remaining > 0 {
                    out_txt.push_str(&format!(
                        "\n[kiln bar-raiser: ONLY {} TURNS LEFT and new_checks/ is still EMPTY! \
                         STOP probing and IMMEDIATELY write your verified failing scripts to {}/new_checks/ and {}/critique.md NOW.]",
                        remaining, sb.work_path, sb.work_path
                    ));
                }

                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": out_txt,
                }));
            }

            let ctx_tok = resp.prompt_tokens;
            if ctx_tok >= config.max_epoch_tokens {
                // Allow one final write-out turn if new_checks/ is still empty!
                let has_scripts = fs::read_dir(&new_checks_dir)
                    .map(|mut rd| rd.next().is_some())
                    .unwrap_or(false);
                if has_scripts || turn >= max_turns {
                    break;
                }
            }
        }

        let critique_file = work_dir.join("critique.md");
        if critique_file.is_file() {
            res.critique = read_bounded_file(&critique_file, 4000).trim().to_string();
        }

        fs::create_dir_all(ratchet_checks_dir)?;
        let mut cands: Vec<PathBuf> = fs::read_dir(&new_checks_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && !p.file_name().and_then(|s| s.to_str()).unwrap_or("").starts_with('.')
                    && matches!(p.extension().and_then(|s| s.to_str()), Some("sh" | "py"))
            })
            .collect();
        cands.sort();
        cands.truncate(3);

        for cand in cands {
            let cname = cand
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("check.sh")
                .to_string();
            let (syn_ok, syn_err) = syntax_check_script(&cand);
            if !syn_ok {
                res.rejected_checks
                    .push(format!("{} (syntax error: {})", cname, &syn_err[..syn_err.len().min(80)]));
                continue;
            }
            let (rc, fail_out) =
                run_script_against_dir(&cand, champion_dir, inputs_dir, &config.sandbox.exec_slots)
                    .await;
            if rc == 0 {
                res.rejected_checks
                    .push(format!("{} (already passed on champion)", cname));
                continue;
            }
            if rc == 124 {
                res.rejected_checks
                    .push(format!("{} (timed out on champion)", cname));
                continue;
            }
            // Reject checks whose own harness crashed (e.g. broken internal assert / NameError / SyntaxError)
            let is_harness_bug = fail_out.contains("Traceback (most recent call last):")
                && (fail_out.contains("AssertionError:")
                    || fail_out.contains("NameError:")
                    || fail_out.contains("SyntaxError:")
                    || fail_out.contains("ModuleNotFoundError:")
                    || fail_out.contains("IndentationError:"));
            if is_harness_bug {
                res.rejected_checks
                    .push(format!("{} (check script itself crashed with Python traceback)", cname));
                continue;
            }
            let prefix = format!("r{:02}_", round_num);
            let final_name = if cname.starts_with(&prefix) {
                cname
            } else {
                format!("{}{}", prefix, cname)
            };
            let dst = ratchet_checks_dir.join(&final_name);
            fs::copy(&cand, &dst)?;
            let mut perms = fs::metadata(&dst)?.permissions();
            perms.set_mode(perms.mode() | 0o111);
            fs::set_permissions(&dst, perms)?;
            let tail: String = fail_out
                .chars()
                .rev()
                .take(800)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            res.accepted_failures
                .insert(final_name.clone(), format!("exit {}\n{}", rc, tail.trim()));
            res.accepted_checks.push(final_name);
        }

        emit(&format!(
            "done ({} verified failing checks added, {} rejected, {} turns)",
            res.accepted_checks.len(),
            res.rejected_checks.len(),
            res.turns
        ));
        Ok(())
    }
    .await;

    if let Err(e) = inner {
        emit(&format!("ERROR: {}", e));
    }
    sb.close().await;
    res.duration_s = (start.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    res
}

pub(crate) async fn king_of_hill_judge(
    llm: &LLMClient,
    inputs_dir: &Path,
    champion_dir: Option<&Path>,
    candidates: &[(String, PathBuf, &RunSummary)],
    agents_md: &str,
    anchor: &str,
) -> JudgeResult {
    let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 4500);
    let mut entries: Vec<(String, PathBuf, String)> = Vec::new();
    if let Some(cdir) = champion_dir {
        if cdir.is_dir() {
            entries.push((
                "incumbent-champion".to_string(),
                cdir.to_path_buf(),
                "Incumbent Champion from previous round".to_string(),
            ));
        }
    }
    for (rid, adir, rsum) in candidates {
        entries.push((
            rid.clone(),
            adir.clone(),
            format!(
                "checks={}/{}, tokens={}, time={}s",
                rsum.checks_passed, rsum.checks_total, rsum.total_tokens, rsum.duration_s
            ),
        ));
    }

    let per_budget = (18000 / entries.len().max(1)).max(2400);
    let blocks: Vec<String> = entries
        .iter()
        .map(|(label, adir, meta)| {
            let snap = collect_artifact_snapshot(adir, per_budget);
            format!("## Candidate: {}\n- {}\n{}", label, meta, snap)
        })
        .collect();

    let anchor_note = if anchor.is_empty() {
        String::new()
    } else {
        format!("\nGold-standard anchor: {}", anchor)
    };
    let agents_block = if agents_md.is_empty() {
        String::new()
    } else {
        format!("\n\n# AGENTS.md\n{}", agents_md.chars().take(2000).collect::<String>())
    };

    let messages = vec![
        json!({
            "role": "system",
            "content": "You are a ruthless King-of-the-Hill Judge comparing implementations of the same spec. Do NOT grade gently or reward MVP minimalism. Pick the candidate that is unambiguously the most correct, thorough, resilient, idiomatic, and production-grade.\nRespond ONLY with valid JSON:\n{\"best_run\": \"<label>\", \"ranking\": [\"<label>\", ...], \"scores\": {\"<label>\": 8.5, ...}, \"rationale\": \"sharp comparison of concrete differences\"}"
        }),
        json!({
            "role": "user",
            "content": format!("# Specification\n{}{}{}\n\n# Candidates\n\n{}", spec_text, anchor_note, agents_block, blocks.join("\n\n---\n\n"))
        }),
    ];

    let Ok(resp) = llm.chat(&messages, None, Some(0.1)).await else {
        return JudgeResult {
            best_run: entries.first().map(|e| e.0.clone()),
            ranking: entries.iter().map(|e| e.0.clone()).collect(),
            ..Default::default()
        };
    };

    let mut json_text = resp.content.trim().to_string();
    if json_text.contains("```") {
        for part in json_text.split("```") {
            let mut s = part.trim();
            if let Some(rest) = s.strip_prefix("json") {
                s = rest.trim();
            }
            if s.starts_with('{') && s.ends_with('}') {
                json_text = s.to_string();
                break;
            }
        }
    }

    let valid: HashSet<&str> = entries.iter().map(|e| e.0.as_str()).collect();
    let mut jres = JudgeResult {
        prompt_tokens: resp.prompt_tokens,
        completion_tokens: resp.completion_tokens,
        ..Default::default()
    };

    if let Ok(parsed) = serde_json::from_str::<Value>(&json_text) {
        let mut ranking: Vec<String> = parsed
            .get("ranking")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str())
            .filter(|s| valid.contains(s))
            .map(String::from)
            .collect();
        for (label, _, _) in &entries {
            if !ranking.contains(label) {
                ranking.push(label.clone());
            }
        }
        let best = parsed
            .get("best_run")
            .and_then(|v| v.as_str())
            .filter(|s| valid.contains(s))
            .map(String::from)
            .or_else(|| ranking.first().cloned());
        if let Some(sobj) = parsed.get("scores").and_then(|v| v.as_object()) {
            for (k, v) in sobj {
                if valid.contains(k.as_str()) {
                    if let Some(num) = v.as_f64() {
                        jres.scores.insert(k.clone(), (num * 100.0).round() / 100.0);
                    }
                }
            }
        }
        jres.best_run = best;
        jres.ranking = ranking;
        jres.rationale = parsed
            .get("rationale")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
    } else {
        jres.ranking = entries.iter().map(|e| e.0.clone()).collect();
        jres.best_run = entries.first().map(|e| e.0.clone());
        jres.rationale = resp.content.chars().take(800).collect();
    }
    jres
}

pub fn render_ratchet_markdown(summary: &RatchetSummary) -> String {
    let mut lines = vec![
        format!("# Ratchet Batch `{}`", summary.batch_id),
        String::new(),
        format!("- **Model (Challengers):** `{}`", summary.model),
        format!("- **Model (Bar-Raiser / Judge):** `{}`", summary.raiser_model),
        format!("- **Sandbox:** `{}`", summary.sandbox),
        format!(
            "- **Anchor:** `{}`",
            if summary.anchor.is_empty() {
                "(inferred from spec)"
            } else {
                &summary.anchor
            }
        ),
        format!(
            "- **Rounds:** {} / {} ({} challengers/round, concurrency={}, exec_slots={})",
            summary.rounds.len(),
            summary.max_rounds,
            summary.challengers_per_round,
            summary.concurrency,
            summary.exec_slots
        ),
        format!("- **Total tokens:** {}", summary.total_tokens),
        format!("- **Wall time:** {}s", summary.duration_s),
        format!(
            "- **Final Champion:** `{}` ({}/{} checks)",
            summary.champion_ref.as_deref().unwrap_or("none"),
            summary.final_checks_passed,
            summary.final_checks_total
        ),
        String::new(),
        "## Climb Summary".to_string(),
        String::new(),
        "| Round | Tier | Champion | Advanced | Locked Checks | Bar-Raiser New Checks | Time |".to_string(),
        "|---:|---|---|---|---:|---|---:|".to_string(),
    ];

    for rd in &summary.rounds {
        let added = rd
            .bar_raiser
            .as_ref()
            .filter(|b| !b.accepted_checks.is_empty())
            .map(|b| b.accepted_checks.join(", "))
            .unwrap_or_else(|| "-".to_string());
        lines.push(format!(
            "| {} | {} | `{}` | {} | {} | {} | {}s |",
            rd.round_num,
            rd.tier,
            rd.champion_after.as_deref().unwrap_or("none"),
            if rd.champion_advanced { "YES" } else { "hold" },
            rd.locked_checks_count,
            added,
            rd.duration_s
        ));
    }

    for rd in &summary.rounds {
        lines.push(String::new());
        lines.push(format!("## Round {} — {}", rd.round_num, rd.tier));
        lines.push(String::new());
        lines.push("| Run | Status | Checks | Epochs | Turns | Tokens | Time |".to_string());
        lines.push("|---|---|---:|---:|---:|---:|---:|".to_string());
        for r in &rd.runs {
            lines.push(format!(
                "| `{}` | {} | {}/{} | {} | {} | {} | {}s |",
                r.run_id, r.status, r.checks_passed, r.checks_total, r.epochs, r.turns, r.total_tokens, r.duration_s
            ));
        }
        if let Some(ref j) = rd.judge {
            if !j.rationale.is_empty() {
                lines.push(String::new());
                lines.push(format!(
                    "**Judge ({}):** {}",
                    j.best_run.as_deref().unwrap_or("-"),
                    j.rationale
                ));
            }
        }
        if let Some(ref br) = rd.bar_raiser {
            lines.push(String::new());
            lines.push(format!("### Bar-Raiser ({})", br.tier));
            lines.push(format!(
                "- Accepted checks: {}",
                if br.accepted_checks.is_empty() {
                    "none".to_string()
                } else {
                    br.accepted_checks.join(", ")
                }
            ));
            if !br.rejected_checks.is_empty() {
                lines.push(format!("- Rejected: {}", br.rejected_checks.join(", ")));
            }
            if !br.critique.is_empty() {
                lines.push(String::new());
                lines.push(br.critique.clone());
            }
        }
    }

    if let Some(ref cref) = summary.champion_ref {
        lines.push(String::new());
        lines.push("## Promote Champion".to_string());
        lines.push(String::new());
        lines.push("```bash".to_string());
        lines.push(format!("kiln promote {} {}/{}", summary.project_dir, summary.batch_id, cref));
        lines.push("```".to_string());
    }

    lines.join("\n") + "\n"
}

pub fn render_ratchet_table(summary: &RatchetSummary) -> String {
    let mut rows = vec![
        format!(
            "Ratchet {} | model={} | raiser={} | sandbox={} | slots={} | wall={}s | tokens={}",
            summary.batch_id,
            summary.model,
            summary.raiser_model,
            summary.sandbox,
            summary.exec_slots,
            summary.duration_s,
            summary.total_tokens
        ),
        format!(
            "{:>2}  {:<28} {:<16} {:<4} {:<8} {}",
            "RD", "TIER", "CHAMPION", "ADV", "CHECKS", "RAISER ADDED"
        ),
        "-".repeat(92),
    ];
    for rd in &summary.rounds {
        let added = rd
            .bar_raiser
            .as_ref()
            .filter(|b| !b.accepted_checks.is_empty())
            .map(|b| b.accepted_checks.join(", "))
            .unwrap_or_else(|| "-".to_string());
        let tier_short: String = rd.tier.chars().take(28).collect();
        rows.push(format!(
            "{:>2}  {:<28} {:<16} {:<4} {:<8} {}",
            rd.round_num,
            tier_short,
            rd.champion_after.as_deref().unwrap_or("none"),
            if rd.champion_advanced { "YES" } else { "hold" },
            rd.locked_checks_count,
            added
        ));
    }
    if let Some(ref cref) = summary.champion_ref {
        rows.push(String::new());
        rows.push(format!(
            "Final Champion: {}/{} ({}/{} checks)",
            summary.batch_id, cref, summary.final_checks_passed, summary.final_checks_total
        ));
        rows.push(format!(
            "Promote: kiln promote {} {}/{}",
            summary.project_dir, summary.batch_id, cref
        ));
    }
    rows.join("\n")
}

#[allow(clippy::too_many_arguments)]
pub async fn run_ratchet(
    project_dir: &Path,
    base_llm: LLMClient,
    raiser_llm: LLMClient,
    config: RunConfig,
    max_rounds: usize,
    challengers_per_round: usize,
    concurrency: usize,
    exec_slots_count: usize,
    temperature_pin: Option<f64>,
    use_judge: bool,
    anchor: String,
    raiser_turns: usize,
    max_batch_tokens: u64,
    promote_incremental: bool,
    quiet: bool,
    teaching: Option<TeachingBundle>,
) -> Result<RatchetSummary> {
    let project_dir = fs::canonicalize(project_dir)?;
    let inputs_dir = project_dir.join("inputs");
    if !inputs_dir.is_dir() {
        bail!("Missing inputs/ directory at {}", inputs_dir.display());
    }

    let teaching = Arc::new(match teaching {
        Some(t) => t,
        None => load_teaching_bundle(&project_dir, &inputs_dir, None, &[], None)?,
    });

    let rand_hex = format!(
        "{:04x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| (d.subsec_nanos() ^ std::process::id()) as u16)
            .unwrap_or(0)
    );
    let batch_id = format!("{}-{}", Local::now().format("%Y%m%d-%H%M%S"), rand_hex);
    let batch_dir = project_dir.join("runs").join(&batch_id);
    let ratchet_checks_dir = batch_dir.join("ratchet_checks");
    let evap_checks_dir = batch_dir.join("evaporated_checks");
    let champ_repo = batch_dir.join("champion-repo");
    fs::create_dir_all(&ratchet_checks_dir)?;

    let start = Instant::now();
    let mut total_tokens = 0u64;

    let log = |msg: &str| {
        if !quiet {
            eprintln!("{}", msg);
        }
    };

    if !teaching.agents_sources.is_empty() {
        log(&format!("[teach] loaded AGENTS.md ({} chars)", teaching.agents_md.len()));
    }
    if !teaching.skills.is_empty() {
        let snames: Vec<&str> = teaching.skills.iter().map(|s| s.name.as_str()).collect();
        log(&format!("[teach] skills: {}", snames.join(", ")));
    }

    let shared_mcp = if !teaching.mcp_servers.is_empty() {
        let sock = PathBuf::from(format!("/tmp/kiln-mcp-{}.sock", &batch_id[batch_id.len().saturating_sub(8)..]));
        let proxy = MCPProxy::start(&teaching.mcp_servers, sock).await?;
        let srv_names = proxy.server_names();
        log(&format!(
            "[mcp] host proxy ready: {}",
            if srv_names.is_empty() {
                "none".to_string()
            } else {
                srv_names.join(", ")
            }
        ));
        Some(proxy)
    } else {
        None
    };

    let mcp_sock = shared_mcp.as_ref().map(|p| p.socket_path.clone());
    let mcp_summary = shared_mcp
        .as_ref()
        .map(|p| p.summary_lines())
        .unwrap_or_default();

    let hard_check_names: HashSet<String> = discover_checks(&inputs_dir)
        .into_iter()
        .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
        .collect();
    let mut locked_checks: HashSet<String> = HashSet::new();
    let mut active_ratchet_checks: Vec<PathBuf> = Vec::new();
    let mut check_fail_streak: HashMap<String, usize> = HashMap::new();

    let mut champion_ref: Option<String> = None;
    let mut champion_dir: Option<PathBuf> = None;
    let mut active_brief = String::new();
    let mut rounds_records: Vec<RoundRecord> = Vec::new();
    let mut sample_backend = config.sandbox.backend.clone();

    let eff_conc = concurrency.max(1).min(challengers_per_round.max(1));
    let worker_gate = Arc::new(Semaphore::new(eff_conc));

    for rnum in 1..=max_rounds {
        if total_tokens >= max_batch_tokens {
            log(&format!("[ratchet] hit max_batch_tokens ({}); stopping.", max_batch_tokens));
            break;
        }
        let r_start = Instant::now();
        let tier_label = if rnum == 1 {
            "L1 — Functional Baseline".to_string()
        } else {
            tier_for_raiser(rnum - 1).0.to_string()
        };
        let round_dir = batch_dir.join(format!("round-{:02}", rnum));
        fs::create_dir_all(&round_dir)?;
        log(&format!(
            "\n=== RATCHET ROUND {}/{} ({}) | challengers={}, conc={}, exec_slots={}, locked={}, ratchet_checks={} ===",
            rnum,
            max_rounds,
            tier_label,
            challengers_per_round,
            eff_conc,
            exec_slots_count,
            locked_checks.len(),
            active_ratchet_checks.len()
        ));

        let mut handles = Vec::with_capacity(challengers_per_round);
        for idx in 1..=challengers_per_round {
            let permit_sem = worker_gate.clone();
            let rid = format!("r{:02}/run-{:02}", rnum, idx);
            let rdir = round_dir.join(format!("run-{:02}", idx));
            let inp = inputs_dir.clone();
            let cfg_c = config.clone();
            let teach_c = teaching.clone();
            let sock_c = mcp_sock.clone();
            let msum_c = mcp_summary.clone();
            let ex_chk = active_ratchet_checks.clone();
            let seed_art = champion_dir.clone();
            let brief_c = active_brief.clone();

            let temp = temperature_pin.or_else(|| {
                if challengers_per_round > 1 {
                    let frac = (idx - 1) as f64 / (challengers_per_round - 1).max(1) as f64;
                    Some(((0.4 + 0.4 * frac) * 100.0).round() / 100.0)
                } else {
                    None
                }
            });
            let worker_llm = base_llm.clone_with_temp(temp);

            handles.push(tokio::spawn(async move {
                let _p = permit_sem.acquire_owned().await.expect("worker_gate");
                run_single(
                    rid,
                    &inp,
                    &rdir,
                    worker_llm,
                    &cfg_c,
                    Some(teach_c),
                    sock_c,
                    msum_c,
                    ex_chk,
                    seed_art.as_deref(),
                    brief_c,
                    quiet,
                )
                .await
            }));
        }

        let mut round_runs = Vec::with_capacity(challengers_per_round);
        for h in handles {
            if let Ok(r) = h.await {
                total_tokens += r.total_tokens;
                sample_backend = r.backend.clone();
                round_runs.push(r);
            }
        }
        round_runs.sort_by(|a, b| deterministic_rank_key(b).cmp(&deterministic_rank_key(a)));

        // Zero-regression Monotonic Merge Gate
        let mut eligible: Vec<(usize, HashSet<String>, PathBuf)> = Vec::new();
        for (idx, r) in round_runs.iter().enumerate() {
            let passed_names: HashSet<String> = r
                .checks
                .iter()
                .filter(|c| c.passed)
                .map(|c| c.name.clone())
                .collect();
            let short_id = r.run_id.split('/').next_back().unwrap_or(&r.run_id);
            let art_dir = round_dir.join(short_id).join("artifacts");
            let has_arts = !r.artifact_files.is_empty();
            let hard_ok = hard_check_names.is_subset(&passed_names);
            let no_regress = locked_checks.is_subset(&passed_names);
            if has_arts && hard_ok && no_regress {
                eligible.push((idx, passed_names, art_dir));
            }
        }

        let champ_before = champion_ref.clone();
        let mut champ_advanced = false;
        let mut round_judge: Option<JudgeResult> = None;

        if !eligible.is_empty() {
            let max_passed = eligible.iter().map(|(_, p, _)| p.len()).max().unwrap_or(0);
            let top_tier: Vec<(usize, HashSet<String>, PathBuf)> = eligible
                .into_iter()
                .filter(|(_, p, _)| p.len() == max_passed)
                .collect();

            if max_passed > locked_checks.len() || champion_dir.is_none() {
                let chosen = if top_tier.len() == 1 || !use_judge {
                    top_tier[0].clone()
                } else {
                    let cand_args: Vec<(String, PathBuf, &RunSummary)> = top_tier
                        .iter()
                        .take(8)
                        .map(|(idx, _, adir)| (round_runs[*idx].run_id.clone(), adir.clone(), &round_runs[*idx]))
                        .collect();
                    let jr = king_of_hill_judge(
                        &raiser_llm,
                        &inputs_dir,
                        None,
                        &cand_args,
                        &teaching.agents_md,
                        &anchor,
                    )
                    .await;
                    total_tokens += jr.prompt_tokens + jr.completion_tokens;
                    let best_id = jr.best_run.clone().unwrap_or_default();
                    round_judge = Some(jr);
                    top_tier
                        .iter()
                        .find(|(idx, _, _)| round_runs[*idx].run_id == best_id)
                        .cloned()
                        .unwrap_or_else(|| top_tier[0].clone())
                };
                let (w_idx, w_passed, w_dir) = chosen;
                let short_id = round_runs[w_idx]
                    .run_id
                    .split('/')
                    .next_back()
                    .unwrap_or(&round_runs[w_idx].run_id);
                let new_ref = format!("round-{:02}/{}", rnum, short_id);
                champion_ref = Some(new_ref.clone());
                champion_dir = Some(w_dir.clone());
                locked_checks = w_passed;
                champ_advanced = true;
                commit_champion_snapshot(
                    &champ_repo,
                    &w_dir,
                    &format!("round-{:02}: {} ({} checks) [{}]", rnum, tier_label, locked_checks.len(), new_ref),
                );
                log(&format!(
                    "[ratchet] NEW CHAMPION: {} ({}/{} checks locked)",
                    new_ref,
                    locked_checks.len(),
                    hard_check_names.len() + active_ratchet_checks.len()
                ));
            } else if use_judge {
                let cand_args: Vec<(String, PathBuf, &RunSummary)> = top_tier
                    .iter()
                    .take(4)
                    .map(|(idx, _, adir)| (round_runs[*idx].run_id.clone(), adir.clone(), &round_runs[*idx]))
                    .collect();
                let jr = king_of_hill_judge(
                    &raiser_llm,
                    &inputs_dir,
                    champion_dir.as_deref(),
                    &cand_args,
                    &teaching.agents_md,
                    &anchor,
                )
                .await;
                total_tokens += jr.prompt_tokens + jr.completion_tokens;
                let best_id = jr.best_run.clone().unwrap_or_default();
                round_judge = Some(jr);
                if !best_id.is_empty() && best_id != "incumbent-champion" {
                    if let Some((w_idx, w_passed, w_dir)) = top_tier
                        .iter()
                        .find(|(idx, _, _)| round_runs[*idx].run_id == best_id)
                        .cloned()
                    {
                        let short_id = round_runs[w_idx]
                            .run_id
                            .split('/')
                            .next_back()
                            .unwrap_or(&round_runs[w_idx].run_id);
                        let new_ref = format!("round-{:02}/{}", rnum, short_id);
                        champion_ref = Some(new_ref.clone());
                        champion_dir = Some(w_dir.clone());
                        locked_checks = w_passed;
                        champ_advanced = true;
                        commit_champion_snapshot(
                            &champ_repo,
                            &w_dir,
                            &format!("round-{:02}: King-of-Hill upgrade ({} checks) [{}]", rnum, locked_checks.len(), new_ref),
                        );
                        log(&format!("[ratchet] NEW CHAMPION (King-of-Hill): {}", new_ref));
                    }
                } else {
                    log(&format!(
                        "[ratchet] incumbent Champion held ({})",
                        champion_ref.as_deref().unwrap_or("none")
                    ));
                }
            }
        } else {
            log(&format!("[ratchet] no challenger met zero-regression gate in round {}", rnum));
        }

        // Incremental promotion: sync verified champion into project/artifacts/ right after each round
        // so an outer timeout in a later round never loses a passing Champion.
        if promote_incremental && champ_advanced {
            if let Some(ref cdir) = champion_dir {
                let dst = project_dir.join("artifacts");
                let _ = copy_tree_cow(cdir, &dst);
            }
        }

        // Evaporate any Bar-Raiser check uncracked across 2 consecutive rounds
        let mut evaporated = Vec::new();
        let mut still_active = Vec::new();
        for chk in active_ratchet_checks {
            let cname = chk
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            if locked_checks.contains(&cname) {
                check_fail_streak.insert(cname, 0);
                still_active.push(chk);
            } else {
                let streak = check_fail_streak.entry(cname.clone()).or_insert(0);
                *streak += 1;
                if *streak >= 2 {
                    let _ = fs::create_dir_all(&evap_checks_dir);
                    let _ = fs::rename(&chk, evap_checks_dir.join(&cname));
                    evaporated.push(cname.clone());
                    log(&format!("[ratchet] evaporated uncracked check after 2 rounds: {}", cname));
                } else {
                    still_active.push(chk);
                }
            }
        }
        active_ratchet_checks = still_active;

        // Run Executable Bar-Raiser between rounds
        let mut br_res: Option<BarRaiserResult> = None;
        if let Some(ref cdir) = champion_dir {
            if rnum < max_rounds && total_tokens < max_batch_tokens {
                let mut existing_sorted: Vec<String> = locked_checks.iter().cloned().collect();
                existing_sorted.sort();
                let br = run_bar_raiser(
                    rnum,
                    &inputs_dir,
                    cdir,
                    &round_dir.join("bar-raiser"),
                    &ratchet_checks_dir,
                    &existing_sorted,
                    &raiser_llm,
                    &config,
                    &teaching,
                    &anchor,
                    raiser_turns,
                    quiet,
                )
                .await;
                total_tokens += br.prompt_tokens + br.completion_tokens;
                for cname in &br.accepted_checks {
                    let p = ratchet_checks_dir.join(cname);
                    if p.is_file() && !active_ratchet_checks.contains(&p) {
                        active_ratchet_checks.push(p);
                    }
                }
                if !br.critique.is_empty() || !br.accepted_checks.is_empty() {
                    let mut fail_blocks = Vec::new();
                    for name in &br.accepted_checks {
                        if let Some(diag) = br.accepted_failures.get(name) {
                            fail_blocks.push(format!(
                                "### {} (failed on current Champion)\n```\n{}\n```",
                                name, diag
                            ));
                        } else {
                            fail_blocks.push(format!("- {}", name));
                        }
                    }
                    let new_list = if fail_blocks.is_empty() {
                        "(see critique)".to_string()
                    } else {
                        fail_blocks.join("\n\n")
                    };
                    active_brief = format!(
                        "Tier: {}\nPre-verified failing checks on the current Champion (you MUST fix these without regressing prior checks):\n\n{}\n\n## Bar-Raiser Critique\n{}",
                        br.tier, new_list, br.critique
                    );
                }
                br_res = Some(br);
            }
        }

        let open_uncracked = active_ratchet_checks.iter().any(|p| {
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            !locked_checks.contains(n)
        });
        let converged = br_res
            .as_ref()
            .map(|b| b.accepted_checks.is_empty() && !open_uncracked)
            .unwrap_or(false);

        rounds_records.push(RoundRecord {
            round_num: rnum,
            tier: tier_label,
            champion_before: champ_before,
            champion_after: champion_ref.clone(),
            champion_advanced: champ_advanced,
            locked_checks_count: locked_checks.len(),
            active_ratchet_checks: active_ratchet_checks
                .iter()
                .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
                .collect(),
            evaporated_checks: evaporated,
            runs: round_runs,
            judge: round_judge,
            bar_raiser: br_res,
            duration_s: (r_start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        });

        if converged {
            log("[ratchet] Bar-Raiser found 0 reproducible defects; converged!");
            break;
        }
        if champion_dir.is_none() {
            log("[ratchet] Round 1 produced no valid baseline Champion; stopping.");
            break;
        }
    }

    if let Some(proxy) = shared_mcp {
        proxy.close().await;
    }

    let summary = RatchetSummary {
        batch_id: batch_id.clone(),
        project_dir: project_dir.display().to_string(),
        model: base_llm.model.clone(),
        raiser_model: raiser_llm.model.clone(),
        sandbox: sample_backend,
        anchor,
        max_rounds,
        challengers_per_round,
        concurrency: eff_conc,
        exec_slots: exec_slots_count,
        duration_s: (start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        total_tokens,
        champion_ref,
        champion_artifacts_dir: champion_dir.map(|p| p.display().to_string()),
        final_checks_passed: locked_checks.len(),
        final_checks_total: hard_check_names.len() + active_ratchet_checks.len(),
        rounds: rounds_records,
    };

    fs::write(
        batch_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    fs::write(batch_dir.join("summary.md"), render_ratchet_markdown(&summary))?;
    Ok(summary)
}
