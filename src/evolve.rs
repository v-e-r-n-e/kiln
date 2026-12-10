//! Profile-Guided Hierarchical MAP-Elites Archive (`kiln evolve` v0.5).
//!
//! Combines:
//! 1. **Bash-Enabled Macro Profiler (`--macro-every K`)**: actually profiles the current Champion
//!    inside a read-only sandbox (`cProfile` / phase timers), writes measured `profile.md`, emits
//!    optional fast `micro_checks/<slug>.sh`, and decomposes the ant budget across 2-4 orthogonal
//!    profile-ranked sub-tasks (`subtasks.json`).
//! 2. **Dynamic Sub-Task Budget Allocator + Dead-End Pruning**: routes micro-ants to the highest-
//!    yield active bottlenecks and auto-prunes sub-tasks that fail twice with zero gain.
//! 3. **Automatic Component Composer (`kind = "compose"`)**: whenever two distinct sub-tasks each
//!    produce an independent breakthrough, automatically dispatches a Composer ant to graft both
//!    orthogonal speedups together so their gains multiply ($O(A + B)$ instead of $O(A \times B)$).
//! 4. **Shared Lab Notebook (`EXPERIMENTS.md`)**: every ant's technique, score, and failure notes
//!    are persisted and injected into future ants so generations never repeat dead ends.
//! 5. **25% Macro-Leap Reserve + Domain-Aware Niches (`auto | app | opt`)**: preserves deep
//!    whole-paradigm exploration (`seed_turns`) alongside focused component evolution.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;

use crate::llm::{bash_tool_schema, extract_bash_args, LLMClient};
use crate::mcp::MCPProxy;
use crate::ratchet::{king_of_hill_judge, run_bar_raiser, BarRaiserResult, JudgeResult};
use crate::runner::{
    build_symbol_skeleton, collect_artifact_snapshot, discover_checks, read_bounded_file,
    run_single_with_ref, RunConfig, RunSummary,
};
use crate::sandbox::{copy_tree_cow, Sandbox};
use crate::teach::{load_teaching_bundle, TeachingBundle};
use crate::tools::{is_ignored_dir_name, three_way_merge};

const APP_LINEAGES: &[(&str, &str)] = &[
    (
        "craft",
        "Focus on visual/UX craft, atmosphere, polish, clarity, and tactile delight without breaking any checks.",
    ),
    (
        "resilience",
        "Focus on adversarial hardening: edge cases, error recovery, input validation, fuzz safety, and eliminating fragile assumptions.",
    ),
    (
        "perf",
        "Focus on speed, algorithmic elegance, clean structure, and eliminating bloat or quadratic bottlenecks.",
    ),
    (
        "ambition",
        "Focus on 100x depth & completeness compared to the domain gold standard: add high-impact real mechanics/details that separate a reference-grade artifact from an MVP.",
    ),
];

const OPT_LINEAGES: &[(&str, &str)] = &[
    (
        "algorithmic",
        "Replace the core algorithm with an asymptotically faster or mathematically sharper formulation (better complexity, closed-form/spectral/FFT/bit-parallel/Kronecker tricks).",
    ),
    (
        "native-simd",
        "Push the hot kernel down to compiled C/C++ (`gcc -O3 -march=native -ffast-math -shared -fPIC`), SIMD/AVX2/bit-level parallelism, Cython, or Numba `@njit` with zero Python loop overhead.",
    ),
    (
        "data-layout",
        "Eliminate Python<->C marshaling overhead, redundant copies, hash tables, and cache misses: use contiguous flat arrays, zero-copy buffers, preallocated workspaces, and CPython C-API / direct pointer passing.",
    ),
    (
        "macro-leap",
        "IGNORE incremental tweaks to the current skeleton. Rethink the entire architecture from first principles with a radically different paradigm aiming for a 5x-100x leap.",
    ),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveEntry {
    pub niche: String,
    pub lineage: String,
    pub size_bucket: String,
    pub ant_id: String,
    pub generation: usize,
    pub checks_passed: usize,
    pub checks_total: usize,
    #[serde(default)]
    pub score: Option<f64>,
    pub check_time_s: f64,
    pub artifact_bytes: u64,
    pub artifacts_dir: String,
    pub parent_a: Option<String>,
    pub parent_b: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubTask {
    pub slug: String,
    pub title: String,
    #[serde(default)]
    pub target_symbol: String,
    #[serde(default)]
    pub owned_paths: Vec<String>,
    #[serde(default)]
    pub time_share_pct: Option<f64>,
    pub directive: String,
    pub allocated_ants: usize,
    #[serde(default)]
    pub ants_spent: usize,
    #[serde(default)]
    pub improvements: usize,
    #[serde(default)]
    pub fail_streak: usize,
    #[serde(default)]
    pub best_score: Option<f64>,
    #[serde(default)]
    pub best_ant_id: Option<String>,
    #[serde(default)]
    pub best_artifacts_dir: Option<String>,
    #[serde(default)]
    pub base_artifacts_dir: Option<String>,
    #[serde(default)]
    pub micro_check: Option<String>,
    #[serde(default = "default_true")]
    pub active: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentEntry {
    pub ant_id: String,
    pub kind: String,
    pub lineage: String,
    pub subtask: Option<String>,
    pub parent_a: Option<String>,
    pub parent_b: Option<String>,
    pub status: String,
    pub accepted: bool,
    pub score: Option<f64>,
    pub duration_s: f64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenealogyEvent {
    pub ant_id: String,
    pub kind: String, // "seed" | "subtask" | "compose" | "mutate" | "crossover" | "macro-leap"
    pub target_lineage: String,
    #[serde(default)]
    pub subtask: Option<String>,
    pub parent_a: Option<String>,
    pub parent_b: Option<String>,
    pub niche: String,
    pub status: String,
    pub checks_passed: usize,
    pub checks_total: usize,
    #[serde(default)]
    pub score: Option<f64>,
    pub artifact_bytes: u64,
    pub accepted: bool,
    pub tokens: u64,
    pub duration_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolveSummary {
    pub batch_id: String,
    pub project_dir: String,
    pub model: String,
    pub raiser_model: String,
    pub sandbox: String,
    pub anchor: String,
    pub niche_mode: String,
    pub total_ants: usize,
    pub concurrency: usize,
    pub exec_slots: usize,
    pub accepted_mutations: usize,
    pub duration_s: f64,
    pub total_tokens: u64,
    pub best_niche: Option<String>,
    pub best_ant_id: Option<String>,
    #[serde(default)]
    pub best_score: Option<f64>,
    pub best_artifacts_dir: Option<String>,
    pub active_ratchet_checks: Vec<String>,
    #[serde(default)]
    pub subtasks: Vec<SubTask>,
    pub archive: Vec<ArchiveEntry>,
    pub bar_raisers: Vec<BarRaiserResult>,
    pub final_judge: Option<JudgeResult>,
}

struct SharedState {
    archive: BTreeMap<String, ArchiveEntry>,
    ratchet_checks: Vec<PathBuf>,
    latest_critique: String,
    latest_profile: String,
    genealogy: Vec<GenealogyEvent>,
    experiments: Vec<ExperimentEntry>,
    subtasks: Vec<SubTask>,
    composed_pairs: HashSet<(String, String)>,
    bar_raisers: Vec<BarRaiserResult>,
    completed_count: usize,
    accepted_count: usize,
    total_tokens: u64,
    next_raiser_at: usize,
    macro_pass_num: usize,
    last_profiled_ant_id: Option<String>,
    detected_opt_mode: bool,
}

/// Measure source-code bytes only (ignoring compiled `.so`/`.dylib`/`.pyc`/binary artifacts)
/// so native C/Cython extensions do not collapse every solution into the same size bucket.
pub fn dir_source_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&cur) {
            for e in rd.flatten() {
                let p = e.path();
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if is_ignored_dir_name(fname) {
                    continue;
                }
                if p.is_dir() {
                    stack.push(p);
                } else if p.is_file() {
                    let ext = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if matches!(
                        ext.as_str(),
                        "so" | "dylib" | "dll" | "o" | "a" | "pyc" | "pyo" | "wasm" | "exe" | "bin"
                    ) {
                        continue;
                    }
                    if let Ok(raw) = fs::read(&p) {
                        if raw.iter().take(512).any(|&b| b == 0) {
                            continue;
                        }
                        total += raw.len() as u64;
                    }
                }
            }
        }
    }
    total
}

fn size_bucket(bytes: u64) -> &'static str {
    if bytes < 4_000 {
        "compact"
    } else if bytes < 16_000 {
        "balanced"
    } else {
        "rich"
    }
}

fn fitness_key(
    checks_passed: usize,
    score: Option<f64>,
    check_time_s: f64,
    generation: usize,
) -> (usize, u8, i64, i64, usize) {
    let (has_score, score_scaled) = match score {
        Some(s) if s.is_finite() => (1u8, (s * 1_000_000.0).round() as i64),
        _ => (0u8, i64::MIN),
    };
    (
        checks_passed,
        has_score,
        score_scaled,
        -((check_time_s * 1000.0) as i64),
        generation,
    )
}

fn best_resident(archive: &BTreeMap<String, ArchiveEntry>) -> Option<ArchiveEntry> {
    archive
        .values()
        .max_by_key(|e| fitness_key(e.checks_passed, e.score, e.check_time_s, e.generation))
        .cloned()
}

/// Dynamic bandit-style subtask picker: auto-prunes dead-end subtasks (2+ consecutive failures
/// with zero improvements) and routes ant budget toward active subtasks with highest leverage.
pub fn pick_subtask(subtasks: &mut [SubTask]) -> Option<SubTask> {
    for st in subtasks.iter_mut() {
        if st.active && st.fail_streak >= 2 && st.improvements == 0 {
            st.active = false;
        }
    }
    let best_idx = subtasks
        .iter()
        .enumerate()
        .filter(|(_, st)| st.active && st.ants_spent < st.allocated_ants)
        .max_by(|(_, a), (_, b)| {
            let a_unexplored = u8::from(a.ants_spent == 0);
            let b_unexplored = u8::from(b.ants_spent == 0);
            let a_share = a.time_share_pct.unwrap_or(25.0);
            let b_share = b.time_share_pct.unwrap_or(25.0);
            let a_yield = ((a.improvements + 1) as f64) / ((a.ants_spent + 1) as f64) * (1.0 + a_share / 100.0);
            let b_yield = ((b.improvements + 1) as f64) / ((b.ants_spent + 1) as f64) * (1.0 + b_share / 100.0);
            a_unexplored
                .cmp(&b_unexplored)
                .then_with(|| a_yield.partial_cmp(&b_yield).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.ants_spent.cmp(&b.ants_spent).reverse())
        })
        .map(|(i, _)| i)?;

    subtasks[best_idx].ants_spent += 1;
    Some(subtasks[best_idx].clone())
}

/// Find a pair of distinct sub-tasks that EACH independently produced an improved artifact
/// and have not yet been composed together, so a Component Composer ant can multiply their gains.
pub fn find_composable_pair(
    subtasks: &[SubTask],
    composed: &mut HashSet<(String, String)>,
) -> Option<(SubTask, SubTask)> {
    let mut winners: Vec<&SubTask> = subtasks
        .iter()
        .filter(|st| {
            st.improvements > 0
                && st.best_ant_id.is_some()
                && st.best_artifacts_dir.is_some()
        })
        .collect();
    if winners.len() < 2 {
        return None;
    }
    winners.sort_by(|a, b| {
        b.best_score
            .unwrap_or(f64::NEG_INFINITY)
            .partial_cmp(&a.best_score.unwrap_or(f64::NEG_INFINITY))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for i in 0..winners.len() {
        for j in (i + 1)..winners.len() {
            let a = winners[i];
            let b = winners[j];
            let id_a = a.best_ant_id.as_ref().unwrap();
            let id_b = b.best_ant_id.as_ref().unwrap();
            if id_a == id_b {
                continue;
            }
            let key = if id_a < id_b {
                (id_a.clone(), id_b.clone())
            } else {
                (id_b.clone(), id_a.clone())
            };
            if !composed.contains(&key) {
                composed.insert(key);
                return Some((a.clone(), b.clone()));
            }
        }
    }
    None
}

fn format_experiment_line(e: &ExperimentEntry) -> String {
    let sc = e
        .score
        .map(|s| format!("score={:.3}", s))
        .unwrap_or_else(|| "unscored".to_string());
    let tag = if e.accepted {
        "ACCEPTED"
    } else if e.status == "passed" {
        "PASS(not-best)"
    } else {
        "FAIL"
    };
    let st = e
        .subtask
        .as_deref()
        .map(|s| format!(" subtask={}", s))
        .unwrap_or_default();
    let par = match (&e.parent_a, &e.parent_b) {
        (Some(a), Some(b)) => format!("{}x{}", a, b),
        (Some(a), None) => a.clone(),
        _ => "none".to_string(),
    };
    let note = if e.note.is_empty() {
        "(no summary)".to_string()
    } else {
        e.note.chars().take(220).collect()
    };
    format!(
        "- [{} | {} | {} | {}{} | parent={} | {} | {:.1}s] {}",
        e.ant_id, tag, e.kind, e.lineage, st, par, sc, e.duration_s, note
    )
}

fn render_lab_notebook_prompt(experiments: &[ExperimentEntry], max_chars: usize) -> String {
    if experiments.is_empty() {
        return String::new();
    }
    let mut lines: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut top: Vec<&ExperimentEntry> = experiments
        .iter()
        .filter(|e| e.accepted || e.score.is_some())
        .collect();
    top.sort_by(|a, b| {
        b.score
            .unwrap_or(f64::NEG_INFINITY)
            .partial_cmp(&a.score.unwrap_or(f64::NEG_INFINITY))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if !top.is_empty() {
        lines.push("### Top Archive Winners".to_string());
        for e in top.into_iter().take(5) {
            seen.insert(e.ant_id.clone());
            lines.push(format_experiment_line(e));
        }
    }

    lines.push("### Recent Experiments & Dead Ends (DO NOT repeat failed approaches)".to_string());
    let start = experiments.len().saturating_sub(12);
    for e in &experiments[start..] {
        if !seen.contains(&e.ant_id) {
            lines.push(format_experiment_line(e));
        }
    }

    let mut out = format!(
        "\n## Shared Lab Notebook (EXPERIMENTS.md)\n{}\n",
        lines.join("\n")
    );
    if out.len() > max_chars {
        out = out.chars().take(max_chars).collect();
    }
    out
}

fn write_experiments_md(
    path: &Path,
    experiments: &[ExperimentEntry],
    subtasks: &[SubTask],
    profile_md: &str,
) {
    let mut lines = vec![
        "# Shared Evolutionary Lab Notebook (`EXPERIMENTS.md`)".to_string(),
        String::new(),
    ];
    if !profile_md.trim().is_empty() {
        lines.push("## Measured Champion Profile (`profile.md`)".to_string());
        lines.push(profile_md.trim().to_string());
        lines.push(String::new());
    }
    if !subtasks.is_empty() {
        lines.push("## Active Macro Sub-Task Decomposition".to_string());
        for st in subtasks {
            let state = if st.active { "active" } else { "pruned" };
            let bs = st
                .best_score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            let share = st
                .time_share_pct
                .map(|p| format!(" ({:.0}% time)", p))
                .unwrap_or_default();
            lines.push(format!(
                "- `{}` ({}{}, target=`{}`, budget {}/{}, impr={}, best={}): [{}] {}",
                st.slug,
                st.title,
                share,
                st.target_symbol,
                st.ants_spent,
                st.allocated_ants,
                st.improvements,
                bs,
                state,
                st.directive
            ));
        }
        lines.push(String::new());
    }
    lines.push("## Experiment Log".to_string());
    for e in experiments {
        lines.push(format_experiment_line(e));
    }
    let _ = fs::write(path, lines.join("\n") + "\n");
}

pub fn parse_subtasks_json(raw: &str, subtask_budget: usize, micro_checks_dir: &Path) -> Vec<SubTask> {
    let mut json_text = raw.trim().to_string();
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
    let Ok(parsed) = serde_json::from_str::<Value>(&json_text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(arr) = parsed.get("subtasks").and_then(|v| v.as_array()) {
        for (i, item) in arr.iter().take(4).enumerate() {
            let title = item
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("Sub-task")
                .trim()
                .to_string();
            let slug = item
                .get("slug")
                .and_then(|v| v.as_str())
                .map(|s| {
                    s.trim()
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
                        .collect::<String>()
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("subtask-{}", i + 1));
            let target_symbol = item
                .get("target_symbol")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let owned_paths: Vec<String> = item
                .get("owned_paths")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            let time_share_pct = item
                .get("time_share_pct")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 100.0);
            let directive = item
                .get("directive")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let ants = item
                .get("ants")
                .and_then(|v| v.as_u64())
                .unwrap_or(2)
                .clamp(1, subtask_budget.max(1) as u64) as usize;
            let mc_candidates = [
                micro_checks_dir.join(format!("{}.sh", slug)),
                micro_checks_dir.join(format!("{}.sh", slug.replace('-', "_"))),
                micro_checks_dir.join(format!("{}.sh", slug.replace('_', "-"))),
            ];
            let micro_check = mc_candidates
                .into_iter()
                .find(|p| p.is_file())
                .map(|p| p.display().to_string());
            if !directive.is_empty() {
                out.push(SubTask {
                    slug,
                    title,
                    target_symbol,
                    owned_paths,
                    time_share_pct,
                    directive,
                    allocated_ants: ants,
                    ants_spent: 0,
                    improvements: 0,
                    fail_streak: 0,
                    best_score: None,
                    best_ant_id: None,
                    best_artifacts_dir: None,
                    base_artifacts_dir: None,
                    micro_check,
                    active: true,
                });
            }
        }
    }
    out
}

/// Bash-Enabled Macro Profiler (`v0.5`):
/// Runs real profiling (`cProfile`, phase timers, native symbol inspection) against the current
/// Champion inside a read-only sandbox, writes `profile.md`, optionally emits verified fast
/// micro-benchmarks in `micro_checks/<slug>.sh`, and produces profile-ranked `SubTask`s!
#[allow(clippy::too_many_arguments)]
async fn run_macro_profiler(
    pass_num: usize,
    llm: &LLMClient,
    inputs_dir: &Path,
    champion_dir: &Path,
    profiler_root: &Path,
    shared_micro_dir: &Path,
    config: &RunConfig,
    teaching: &TeachingBundle,
    experiments: &[ExperimentEntry],
    wave_budget: usize,
    is_opt_mode: bool,
    anchor: &str,
    quiet: bool,
) -> (Vec<SubTask>, String, u64) {
    let subtask_budget = wave_budget.max(2);
    let work_dir = profiler_root.join("work");
    let dummy_arts = profiler_root.join("artifacts");
    let local_mc_dir = work_dir.join("micro_checks");
    let _ = fs::create_dir_all(&local_mc_dir);
    let _ = fs::create_dir_all(&dummy_arts);

    let mut sb_cfg = config.sandbox.clone();
    sb_cfg.cmd_timeout_s = sb_cfg.cmd_timeout_s.min(45);
    let mut sb = match Sandbox::new(
        sb_cfg,
        inputs_dir,
        &work_dir,
        &dummy_arts,
        teaching.skills.clone(),
        Vec::new(),
        Some(champion_dir),
        None,
    ) {
        Ok(s) => s,
        Err(_) => return (Vec::new(), String::new(), 0),
    };

    let mut total_toks = 0u64;
    let mut last_content = String::new();
    let max_turns: usize = 8;
    let start = Instant::now();

    let run_res: Result<()> = async {
        sb.start().await?;
        let champ_vis = sb.champion_path.clone().unwrap_or_default();
        let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 3500);
        let champ_snap = collect_artifact_snapshot(champion_dir, 9000);
        let notebook = render_lab_notebook_prompt(experiments, 3000);

        let mode_guide = if is_opt_mode {
            "Measure exact phase timings (e.g., input parsing/marshaling vs core algorithm vs output conversion) via Python `time.perf_counter()` / `cProfile` / `gcc` timing against `$KILN_CHAMPION`. Identify the exact % of total runtime in each phase, then decompose into 2-4 ORTHOGONAL bottlenecks so parallel micro-ants can optimize each component independently and a Composer can multiply their speedups!"
        } else {
            "Inspect, build, and test `$KILN_CHAMPION` via bash, diagnose the top 2-3 orthogonal defects, missing features, or architectural subsystems across the codebase, and decompose them into DISJOINT-FILE sub-tasks (set `owned_paths` to non-overlapping files/dirs per sub-task so 3-way git merge composes them cleanly with zero conflicts!)."
        };
        let anchor_hint = if anchor.is_empty() {
            String::new()
        } else {
            format!("\nGold-standard anchor: {}", anchor)
        };

        let sys_prompt = format!(
            "You are a Profile-Guided Macro Evolution Strategist inside an isolated OS sandbox. No human to chat with.\n\
             - Spec & checks (READ-ONLY): {}\n\
             - Current Champion (READ-ONLY): {}\n\
             - Your workspace (read-write): {}\n\n\
             {}\n\n\
             You have {} bash turns (budget ~180s). Be FAST and EMPIRICAL:\n\
             1. Spend turns 1-3 running ONE concise profiling script via `bash` to MEASURE exact millisecond & % breakdowns of `$KILN_CHAMPION`.\n\
             2. Immediately write `{}/profile.md` (<=35 lines) summarizing the measured phase timings, bottleneck percentages, and theoretical speed floor.\n\
             3. Optionally write fast (<3s) micro-benchmark scripts to `{}/micro_checks/<slug>.sh` (executable bash reading `$KILN_ARTIFACTS`, exiting 0, printing micro-timing for that single component; filename MUST match `slug` exactly).\n\
             4. Immediately write `{}/subtasks.json` using `python3 -c 'import json; ...'` (so it is 100% valid JSON!) allocating {} wave ants across 2 to 3 ORTHOGONAL, NON-OVERLAPPING sub-tasks (sum of `ants` == {}):\n\
                {{\"subtasks\": [{{\"slug\": \"short-slug\", \"title\": \"Short Title\", \"target_symbol\": \"file.py:fn_or_kernel\", \"owned_paths\": [\"src/module.ts\"], \"time_share_pct\": 62.0, \"directive\": \"Concrete measured bottleneck, exact compile flags / prototype verified in bash, and surgical technique\", \"ants\": 2}}]}}\n\
             DO NOT propose ideas that already failed in EXPERIMENTS.md. Stop calling tools once `profile.md` and valid `subtasks.json` exist.",
            sb.inputs_path, champ_vis, sb.work_path, mode_guide, max_turns, sb.work_path, sb.work_path, sb.work_path, subtask_budget, subtask_budget
        );

        let user_seed = format!(
            "=== MACRO PROFILER PASS {} ===\n\n## Spec\n{}{}\n\n## Current Best Champion ({})\n{}\n{}\n\nProfile `{}` via bash, write `{}/profile.md` and `{}/subtasks.json`.",
            pass_num, spec_text, anchor_hint, champ_vis, champ_snap, notebook, champ_vis, sb.work_path, sb.work_path
        );

        let mut messages = vec![
            json!({"role": "system", "content": sys_prompt}),
            json!({"role": "user", "content": user_seed}),
        ];
        let tools = bash_tool_schema();

        for turn in 1..=max_turns {
            if start.elapsed().as_secs() >= 195 {
                break;
            }
            let resp = llm.chat(&messages, Some(&tools), Some(0.2)).await?;
            total_toks += resp.total_tokens;
            last_content = resp.content.clone();
            messages.push(resp.raw_message.clone());

            if resp.tool_calls.is_empty() {
                break;
            }

            for tc in &resp.tool_calls {
                let (cmd, timeout_override) = extract_bash_args(&tc.arguments);
                let mut out_txt = if cmd.is_empty() {
                    "[error: empty script]".to_string()
                } else {
                    let ex = sb.exec(&cmd, timeout_override.or(Some(35))).await;
                    format!(
                        "{}\n[exit={} | {}s | turn={}/{} | wall={}s/195s]",
                        ex.output.trim_end(),
                        ex.exit_code,
                        ex.duration_s,
                        turn,
                        max_turns,
                        start.elapsed().as_secs()
                    )
                    .trim()
                    .to_string()
                };

                let st_path = work_dir.join("subtasks.json");
                let st_valid = fs::read_to_string(&st_path)
                    .ok()
                    .map(|raw| !parse_subtasks_json(&raw, subtask_budget, &local_mc_dir).is_empty())
                    .unwrap_or(false);
                if st_path.is_file() && !st_valid {
                    out_txt.push_str(&format!(
                        "\n[kiln macro-profiler ERROR: {}/subtasks.json failed JSON parsing! Rewrite it cleanly via `python3 -c 'import json; json.dump(...)'` in your next tool call.]",
                        sb.work_path
                    ));
                }
                let wall_now = start.elapsed().as_secs();
                if (turn >= max_turns.saturating_sub(3) || wall_now >= 95) && !st_valid && turn < max_turns {
                    out_txt.push_str(&format!(
                        "\n[kiln macro-profiler: STOP PROFILING! Write {}/profile.md and valid {}/subtasks.json via python3 json.dump in your VERY NEXT tool call NOW ({}s elapsed / {} turns left).]",
                        sb.work_path, sb.work_path, wall_now, max_turns - turn
                    ));
                }
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": out_txt,
                }));
            }

            let st_ok_now = fs::read_to_string(work_dir.join("subtasks.json"))
                .ok()
                .map(|raw| !parse_subtasks_json(&raw, subtask_budget, &local_mc_dir).is_empty())
                .unwrap_or(false);
            if st_ok_now && work_dir.join("profile.md").is_file() {
                break;
            }
        }

        // Guaranteed synthesis fallback: if profiler ran out of turns/wall or wrote invalid JSON,
        // ask once with tools=None so measured profiling data is NEVER wasted!
        let st_ok_final = fs::read_to_string(work_dir.join("subtasks.json"))
            .ok()
            .map(|raw| !parse_subtasks_json(&raw, subtask_budget, &local_mc_dir).is_empty())
            .unwrap_or(false);
        if !st_ok_final {
            messages.push(json!({
                "role": "user",
                "content": format!(
                    "Time is up for bash profiling (or subtasks.json had invalid JSON). Based ONLY on the measurements you just collected above, \
                     reply ONLY with valid JSON matching:\n\
                     {{\"profile_summary\": \"concise <=15-line markdown table of measured phase timings and % share\", \
                       \"subtasks\": [{{\"slug\": \"short-slug\", \"title\": \"Short Title\", \"target_symbol\": \"file:fn\", \"time_share_pct\": 60.0, \"directive\": \"Concrete measured bottleneck & surgical optimization\", \"ants\": 2}}]}}\n\
                     Allocate {} wave ants across 2-3 orthogonal sub-tasks.",
                    subtask_budget
                )
            }));
            if let Ok(synth) = llm.chat(&messages, None, Some(0.2)).await {
                total_toks += synth.total_tokens;
                last_content = synth.content.clone();
                let _ = fs::write(work_dir.join("subtasks.json"), &synth.content);
                // Extract profile_summary if profile.md wasn't written either
                if !work_dir.join("profile.md").is_file() {
                    let mut jt = synth.content.trim().to_string();
                    if jt.contains("```") {
                        for part in jt.split("```") {
                            let s = part.trim().strip_prefix("json").unwrap_or(part.trim()).trim();
                            if s.starts_with('{') && s.ends_with('}') {
                                jt = s.to_string();
                                break;
                            }
                        }
                    }
                    if let Ok(v) = serde_json::from_str::<Value>(&jt) {
                        if let Some(ps) = v.get("profile_summary").and_then(|x| x.as_str()) {
                            let _ = fs::write(work_dir.join("profile.md"), ps);
                        }
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    if let Err(e) = run_res {
        if !quiet {
            eprintln!("[macro-profiler-{}] warning: {}", pass_num, e);
        }
    }
    sb.close().await;

    // Copy any syntax-valid micro_checks/*.sh into shared batch micro_checks/ dir
    let _ = fs::create_dir_all(shared_micro_dir);
    if let Ok(rd) = fs::read_dir(&local_mc_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !fname.ends_with(".sh") {
                continue;
            }
            let ok = std::process::Command::new("/bin/bash")
                .arg("-n")
                .arg(&p)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                let dst = shared_micro_dir.join(fname);
                if fs::copy(&p, &dst).is_ok() {
                    if let Ok(m) = fs::metadata(&dst) {
                        let mut perms = m.permissions();
                        perms.set_mode(perms.mode() | 0o111);
                        let _ = fs::set_permissions(&dst, perms);
                    }
                }
            }
        }
    }

    let profile_md = fs::read_to_string(work_dir.join("profile.md"))
        .unwrap_or_default()
        .chars()
        .take(2500)
        .collect::<String>();

    let raw_subtasks = fs::read_to_string(work_dir.join("subtasks.json"))
        .unwrap_or_else(|_| last_content);
    let subtasks = parse_subtasks_json(&raw_subtasks, subtask_budget, shared_micro_dir);
    (subtasks, profile_md, total_toks)
}

pub fn render_evolve_table(summary: &EvolveSummary) -> String {
    let mut rows = vec![
        format!(
            "Evolve {} | mode={} | model={} | sandbox={} | ants={} (accepted={}) | conc={} | slots={} | wall={}s | tokens={}",
            summary.batch_id,
            summary.niche_mode,
            summary.model,
            summary.sandbox,
            summary.total_ants,
            summary.accepted_mutations,
            summary.concurrency,
            summary.exec_slots,
            summary.duration_s,
            summary.total_tokens
        ),
        format!(
            "{:<22} {:<10} {:<4} {:<8} {:<10} {:<8} {}",
            "NICHE", "ANT", "GEN", "CHECKS", "SCORE", "SRC_SZ", "LINEAGE PARENTS"
        ),
        "-".repeat(96),
    ];
    for e in &summary.archive {
        let parents = match (&e.parent_a, &e.parent_b) {
            (Some(a), Some(b)) => format!("{} x {}", a, b),
            (Some(a), None) => a.clone(),
            _ => "seed".to_string(),
        };
        let score_s = e
            .score
            .map(|s| format!("{:.3}", s))
            .unwrap_or_else(|| "-".to_string());
        rows.push(format!(
            "{:<22} {:<10} {:<4} {:<8} {:<10} {:<8} {}",
            e.niche,
            e.ant_id,
            e.generation,
            format!("{}/{}", e.checks_passed, e.checks_total),
            score_s,
            format!("{:.1}KB", e.artifact_bytes as f64 / 1024.0),
            parents
        ));
    }
    if !summary.subtasks.is_empty() {
        rows.push(String::new());
        rows.push("Profile-Guided Macro Sub-Tasks:".to_string());
        for st in &summary.subtasks {
            let bs = st
                .best_score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            let share = st
                .time_share_pct
                .map(|p| format!("{:.0}%", p))
                .unwrap_or_else(|| "-".to_string());
            rows.push(format!(
                "  - {:<24} share={:<4} budget={}/{}  impr={}  best={:<8} [{}]",
                st.slug,
                share,
                st.ants_spent,
                st.allocated_ants,
                st.improvements,
                bs,
                if st.active { "active" } else { "pruned" }
            ));
        }
    }
    if let Some(ref j) = summary.final_judge {
        if !j.rationale.is_empty() {
            rows.push(String::new());
            rows.push(format!(
                "Judge ({}): {}",
                j.best_run.as_deref().unwrap_or("-"),
                j.rationale
            ));
        }
    }
    if let Some(ref best_ant) = summary.best_ant_id {
        rows.push(String::new());
        rows.push(format!(
            "Best Resident: {}/{} (niche={}{})",
            summary.batch_id,
            best_ant,
            summary.best_niche.as_deref().unwrap_or("-"),
            summary
                .best_score
                .map(|s| format!(", score={:.4}", s))
                .unwrap_or_default()
        ));
        rows.push(format!(
            "Promote: kiln promote {} {}/{}",
            summary.project_dir, summary.batch_id, best_ant
        ));
    }
    rows.join("\n")
}

pub fn render_evolve_markdown(summary: &EvolveSummary) -> String {
    let mut lines = vec![
        format!("# Profile-Guided Hierarchical Archive `{}`", summary.batch_id),
        String::new(),
        format!("- **Model (Ants):** `{}`", summary.model),
        format!("- **Model (Profiler / Raiser / Judge):** `{}`", summary.raiser_model),
        format!(
            "- **Niche Mode:** `{}` | **Sandbox:** `{}`",
            summary.niche_mode, summary.sandbox
        ),
        format!(
            "- **Ants:** {} total, {} accepted into archive (concurrency={}, exec_slots={})",
            summary.total_ants, summary.accepted_mutations, summary.concurrency, summary.exec_slots
        ),
        format!("- **Total tokens:** {}", summary.total_tokens),
        format!("- **Wall time:** {}s", summary.duration_s),
        format!(
            "- **Best Resident:** `{}` (`{}`{})",
            summary.best_ant_id.as_deref().unwrap_or("none"),
            summary.best_niche.as_deref().unwrap_or("-"),
            summary
                .best_score
                .map(|s| format!(", score={:.4}", s))
                .unwrap_or_default()
        ),
        String::new(),
        "## Surviving Archive Niches".to_string(),
        String::new(),
        "| Niche | Ant | Gen | Checks | Score | Src Size | Parents |".to_string(),
        "|---|---|---:|---:|---:|---:|---|".to_string(),
    ];
    for e in &summary.archive {
        let parents = match (&e.parent_a, &e.parent_b) {
            (Some(a), Some(b)) => format!("`{}` × `{}`", a, b),
            (Some(a), None) => format!("`{}`", a),
            _ => "seed".to_string(),
        };
        let score_s = e
            .score
            .map(|s| format!("{:.3}", s))
            .unwrap_or_else(|| "-".to_string());
        lines.push(format!(
            "| `{}` | `{}` | {} | {}/{} | {} | {:.1}KB | {} |",
            e.niche,
            e.ant_id,
            e.generation,
            e.checks_passed,
            e.checks_total,
            score_s,
            e.artifact_bytes as f64 / 1024.0,
            parents
        ));
    }
    if !summary.subtasks.is_empty() {
        lines.push(String::new());
        lines.push("## Profile-Guided Macro Sub-Tasks".to_string());
        lines.push(String::new());
        lines.push("| Sub-Task | Share | Target | Budget | Impr | Best | Status | Directive |".to_string());
        lines.push("|---|---:|---|---:|---:|---:|---|---|".to_string());
        for st in &summary.subtasks {
            let bs = st
                .best_score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            let sh = st
                .time_share_pct
                .map(|p| format!("{:.0}%", p))
                .unwrap_or_else(|| "-".to_string());
            lines.push(format!(
                "| `{}` | {} | `{}` | {}/{} | {} | {} | {} | {} |",
                st.slug,
                sh,
                st.target_symbol,
                st.ants_spent,
                st.allocated_ants,
                st.improvements,
                bs,
                if st.active { "active" } else { "pruned" },
                st.directive.replace('|', "/")
            ));
        }
    }
    if !summary.bar_raisers.is_empty() {
        lines.push(String::new());
        lines.push("## Bar-Raiser Environmental Shifts".to_string());
        for br in &summary.bar_raisers {
            lines.push(format!(
                "- **Shift {} ({}):** added {}",
                br.round_num,
                br.tier,
                if br.accepted_checks.is_empty() {
                    "none".to_string()
                } else {
                    br.accepted_checks.join(", ")
                }
            ));
        }
    }
    if let Some(ref j) = summary.final_judge {
        if !j.rationale.is_empty() {
            lines.push(String::new());
            lines.push("## Final Archive Judge".to_string());
            lines.push(String::new());
            lines.push(j.rationale.clone());
        }
    }
    if let Some(ref best_ant) = summary.best_ant_id {
        lines.push(String::new());
        lines.push("## Promote Winner".to_string());
        lines.push(String::new());
        lines.push("```bash".to_string());
        lines.push(format!(
            "kiln promote {} {}/{}",
            summary.project_dir, summary.batch_id, best_ant
        ));
        lines.push("```".to_string());
    }
    lines.join("\n") + "\n"
}

#[allow(clippy::too_many_arguments)]
pub async fn run_evolve(
    project_dir: &Path,
    base_llm: LLMClient,
    raiser_llm: LLMClient,
    config: RunConfig,
    total_ants: usize,
    concurrency: usize,
    exec_slots_count: usize,
    ant_turns: usize,
    seed_turns: usize,
    raiser_every: usize,
    macro_every: usize,
    niche_mode: String,
    anchor: String,
    seed_from: Option<&Path>,
    max_batch_tokens: u64,
    promote_incremental: bool,
    quiet: bool,
    teaching: Option<TeachingBundle>,
) -> Result<EvolveSummary> {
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
    let batch_id = format!("evo-{}-{}", Local::now().format("%Y%m%d-%H%M%S"), rand_hex);
    let batch_dir = project_dir.join("runs").join(&batch_id);
    let archive_dir = batch_dir.join("archive");
    let ratchet_checks_dir = batch_dir.join("ratchet_checks");
    let micro_checks_dir = batch_dir.join("micro_checks");
    let experiments_path = batch_dir.join("EXPERIMENTS.md");
    fs::create_dir_all(&archive_dir)?;
    fs::create_dir_all(&ratchet_checks_dir)?;
    fs::create_dir_all(&micro_checks_dir)?;

    let start = Instant::now();
    let log = |msg: &str| {
        if !quiet {
            eprintln!("{}", msg);
        }
    };

    let shared_mcp = if !teaching.mcp_servers.is_empty() {
        let sock = PathBuf::from(format!(
            "/tmp/kiln-mcp-{}.sock",
            &batch_id[batch_id.len().saturating_sub(8)..]
        ));
        Some(MCPProxy::start(&teaching.mcp_servers, sock).await?)
    } else {
        None
    };
    let mcp_sock = shared_mcp.as_ref().map(|p| p.socket_path.clone());
    let mcp_summary = shared_mcp
        .as_ref()
        .map(|p| p.summary_lines())
        .unwrap_or_default();

    let hard_check_names: Arc<HashSet<String>> = Arc::new(
        discover_checks(&inputs_dir)
            .into_iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
            .collect(),
    );

    let spec_preview = read_bounded_file(&inputs_dir.join("spec.md"), 4000);
    let initial_opt_mode = match niche_mode.as_str() {
        "opt" => true,
        "app" => false,
        _ => spec_preview.contains("KILN_SCORE"),
    };

    let mut initial_archive = BTreeMap::new();
    if let Some(seed_path) = seed_from {
        let seed_abs = fs::canonicalize(seed_path)?;
        if seed_abs.is_dir() {
            let dst = archive_dir.join("seed-00").join("artifacts");
            copy_tree_cow(&seed_abs, &dst)?;
            let bytes = dir_source_bytes(&dst);
            let sb = size_bucket(bytes);
            let first_lin = if initial_opt_mode { "algorithmic" } else { "craft" };
            let niche = format!("{}:{}", first_lin, sb);
            initial_archive.insert(
                niche.clone(),
                ArchiveEntry {
                    niche,
                    lineage: first_lin.to_string(),
                    size_bucket: sb.to_string(),
                    ant_id: "seed-00".to_string(),
                    generation: 0,
                    checks_passed: hard_check_names.len(),
                    checks_total: hard_check_names.len(),
                    score: None,
                    check_time_s: 0.0,
                    artifact_bytes: bytes,
                    artifacts_dir: dst.display().to_string(),
                    parent_a: None,
                    parent_b: None,
                },
            );
            log(&format!("[evolve] pre-seeded archive from {}", seed_abs.display()));
        }
    }

    let state = Arc::new(Mutex::new(SharedState {
        archive: initial_archive,
        ratchet_checks: Vec::new(),
        latest_critique: String::new(),
        latest_profile: String::new(),
        genealogy: Vec::new(),
        experiments: Vec::new(),
        subtasks: Vec::new(),
        composed_pairs: HashSet::new(),
        bar_raisers: Vec::new(),
        completed_count: 0,
        accepted_count: 0,
        total_tokens: 0,
        next_raiser_at: if raiser_every > 0 { raiser_every } else { usize::MAX },
        macro_pass_num: 0,
        last_profiled_ant_id: None,
        detected_opt_mode: initial_opt_mode,
    }));

    let eff_conc = concurrency.max(1).min(total_ants.max(1));

    let mut ant_cfg = config.clone();
    ant_cfg.max_epochs = 1;
    ant_cfg.max_turns_per_epoch = ant_turns.max(2);

    log(&format!(
        "=== EVOLVE v0.5.2 PROFILE-GUIDED WAVE HIERARCHICAL | ants={}, conc={}, slots={}, ant_turns={}, seed_turns={}, macro_every={}, raiser_every={}, niches={} ===",
        total_ants, eff_conc, exec_slots_count, ant_turns, seed_turns, macro_every, raiser_every,
        if initial_opt_mode { "opt" } else { niche_mode.as_str() }
    ));

    struct AntJob {
        idx: usize,
        kind: &'static str,
        lineage_name: &'static str,
        lineage_guide: &'static str,
        assigned_subtask: Option<SubTask>,
        compose_pair: Option<(SubTask, SubTask)>,
        parent_a: Option<ArchiveEntry>,
        parent_b: Option<ArchiveEntry>,
        seed_override: Option<PathBuf>,
        merge_note: String,
        active_checks: Vec<PathBuf>,
        critique: String,
        profile_md: String,
        notebook: String,
    }

    let mut sample_backend = config.sandbox.backend.clone();
    let proj_art_root_base = project_dir.join("artifacts");

    let spawn_job = |job: AntJob| {
        let st_arc = state.clone();
        let inp = inputs_dir.clone();
        let proj_art_root = proj_art_root_base.clone();
        let bdir = batch_dir.clone();
        let adir_root = archive_dir.clone();
        let exp_path = experiments_path.clone();
        let cfg_ant = ant_cfg.clone();
        let cfg_full = config.clone();
        let teach_c = teaching.clone();
        let sock_c = mcp_sock.clone();
        let msum_c = mcp_summary.clone();
        let hard_c = hard_check_names.clone();
        let anchor_c = anchor.clone();

        let temp = Some(((0.35 + 0.55 * ((job.idx % 10) as f64 / 9.0)) * 100.0).round() / 100.0);
        let worker_llm = base_llm.clone_with_temp(temp);

        tokio::spawn(async move {
            let ant_id = format!("ant-{:04}", job.idx);
            let run_dir = bdir.join(&ant_id);
            let kind = job.kind;
            let lineage_name = job.lineage_name;
            let lineage_guide = job.lineage_guide;
            let assigned_subtask = job.assigned_subtask;
            let compose_pair = job.compose_pair;
            let parent_a = job.parent_a;
            let parent_b = job.parent_b;
            let seed_override = job.seed_override;
            let merge_note = job.merge_note;
            let active_checks = job.active_checks;
            let critique = job.critique;
            let profile_md = job.profile_md;
            let notebook = job.notebook;

            let seed_art_dir = seed_override
                .or_else(|| parent_a.as_ref().map(|p| PathBuf::from(&p.artifacts_dir)));
            let ref_champ_dir = parent_b.as_ref().map(|p| PathBuf::from(&p.artifacts_dir));
            let profile_block = if profile_md.trim().is_empty() {
                String::new()
            } else {
                format!("\n## Measured Champion Profile (`profile.md`)\n{}\n", profile_md.trim())
            };
            let note_footer = "\nEnd your final response with ONE crisp sentence: (1) technique tried, (2) measured result/score, (3) #1 remaining bottleneck (logged to EXPERIMENTS.md).";

            let brief = match kind {
                "seed" => format!(
                    "Ant {} (SEED, lineage={}): {}\nBuild a fast, rock-solid working baseline in $KILN_ARTIFACTS that passes all checks. Anchor: {}{}{}",
                    ant_id,
                    lineage_name,
                    lineage_guide,
                    if anchor_c.is_empty() { "production-grade" } else { &anchor_c },
                    notebook,
                    note_footer
                ),
                "compose" => {
                    let pa = parent_a.as_ref().unwrap();
                    let pb = parent_b.as_ref().unwrap();
                    let (st_a, st_b) = compose_pair.as_ref().unwrap();
                    let pb_skel = build_symbol_skeleton(Path::new(&pb.artifacts_dir), 1200);
                    format!(
                        "Ant {} (COMPONENT COMPOSER — MULTIPLY TWO ORTHOGONAL BREAKTHROUGHS):\n\
                         - Component A (`{}`, target=`{}`, {}, score={:.3}) is pre-loaded in `$KILN_ARTIFACTS`.\n\
                         - Component B (`{}`, target=`{}`, {}, score={:.3}) is mounted READ-ONLY at `$KILN_CHAMPION`.\n\
                         Component B symbol map:\n{}\n\n\
                         ## YOUR MISSION\n\
                         Both Component A and Component B independently improved DIFFERENT subsystems/bottlenecks! \
                         {}\
                         Inspect `$KILN_CHAMPION`, ensure BOTH Component A and Component B's improvements to `{}` apply simultaneously in `$KILN_ARTIFACTS` \
                         (strictly beating BOTH {:.3} and {:.3} if scored, and passing all checks!). \
                         Verify all checks pass before stopping.{}{}{}{}",
                        ant_id,
                        st_a.slug,
                        st_a.target_symbol,
                        pa.ant_id,
                        st_a.best_score.unwrap_or(0.0),
                        st_b.slug,
                        st_b.target_symbol,
                        pb.ant_id,
                        st_b.best_score.unwrap_or(0.0),
                        pb_skel,
                        merge_note,
                        st_b.target_symbol,
                        st_a.best_score.unwrap_or(0.0),
                        st_b.best_score.unwrap_or(0.0),
                        profile_block,
                        notebook,
                        critique,
                        note_footer
                    )
                }
                "macro-leap" => {
                    let pa = parent_a.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("\nCurrent Champion KILN_SCORE={:.4} — aim for a 2x-10x paradigm leap!", s))
                        .unwrap_or_default();
                    format!(
                        "Ant {} (MACRO-LEAP EXPLORER, lineage={}): {}\n\
                         Current Champion ({}, niche={}) is pre-loaded in `$KILN_ARTIFACTS` as a reference.{}\n\
                         DO NOT make a tiny tweak. Read the measured profile & Lab Notebook below so you don't repeat dead ends, \
                         and execute a bold architectural/algorithmic paradigm leap (e.g., bit-parallel AVX2/AVX-512 C, CPython C-API zero-copy marshaling, \
                         asymptotically superior algorithm). Verify all checks pass before stopping.{}{}{}{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, score_hint, profile_block, notebook, critique, note_footer
                    )
                }
                "subtask" => {
                    let pa = parent_a.as_ref().unwrap();
                    let st = assigned_subtask.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("Current Champion KILN_SCORE={:.4} (strictly beat it!).", s))
                        .unwrap_or_default();
                    let share_str = st
                        .time_share_pct
                        .map(|p| format!(" (~{:.0}% of runtime)", p))
                        .unwrap_or_default();
                    let mc_hint = st
                        .micro_check
                        .as_deref()
                        .map(|p| format!("\nFast component micro-benchmark available at `{}` (run `bash {}` for quick local iteration, then run full `$KILN_INPUTS/checks/` before stopping).", p, p))
                        .unwrap_or_default();
                    let owned_hint = if st.owned_paths.is_empty() {
                        String::new()
                    } else {
                        format!(
                            "\nOwned file scope (keep edits focused here so 3-way merge composes cleanly): {}",
                            st.owned_paths.join(", ")
                        )
                    };
                    format!(
                        "Ant {} (PROFILE-GUIDED SUB-TASK `{}` — {}{}, target=`{}`, budget {}/{}):\n\
                         Parent Champion ({}, niche={}, gen={}) is pre-loaded in `$KILN_ARTIFACTS`. {}\n\n\
                         ## YOUR ASSIGNED COMPONENT BOTTLENECK (Stay laser-focused here; keep other components intact)\n\
                         {}{}{}\n\n\
                         Verify all full checks pass before stopping.{}{}{}{}",
                        ant_id,
                        st.slug,
                        st.title,
                        share_str,
                        st.target_symbol,
                        st.ants_spent,
                        st.allocated_ants,
                        pa.ant_id,
                        pa.niche,
                        pa.generation,
                        score_hint,
                        st.directive,
                        owned_hint,
                        mc_hint,
                        profile_block,
                        notebook,
                        critique,
                        note_footer
                    )
                }
                "crossover" => {
                    let pa = parent_a.as_ref().unwrap();
                    let pb = parent_b.as_ref().unwrap();
                    let pb_skel = build_symbol_skeleton(Path::new(&pb.artifacts_dir), 1200);
                    let score_hint = match (pa.score, pb.score) {
                        (Some(sa), Some(sb)) => format!(
                            "\nObjective KILN_SCORE (higher is better): Parent A={:.4}, Parent B={:.4}. Beat BOTH!",
                            sa, sb
                        ),
                        (Some(sa), None) => format!("\nObjective KILN_SCORE (higher is better): Parent A={:.4}. Beat it!", sa),
                        (None, Some(sb)) => format!("\nObjective KILN_SCORE (higher is better): Parent B={:.4}. Beat it!", sb),
                        _ => String::new(),
                    };
                    format!(
                        "Ant {} (CROSSOVER, target lineage={}): {}\n\
                         Parent A ({}, niche={}) is pre-loaded in `$KILN_ARTIFACTS`.\n\
                         Parent B ({}, niche={}) is mounted READ-ONLY at `$KILN_CHAMPION`.{}\n\
                         Parent B symbol map:\n{}\n\n\
                         Graft Parent B's strongest traits into `$KILN_ARTIFACTS`, verify all checks pass, then stop.{}{}{}{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, pb.ant_id, pb.niche, score_hint, pb_skel, profile_block, notebook, critique, note_footer
                    )
                }
                _ => {
                    let pa = parent_a.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("\nCurrent Parent KILN_SCORE={:.4} — measurably beat this score while passing all checks!", s))
                        .unwrap_or_default();
                    format!(
                        "Ant {} (MUTATION, target lineage={}): {}\n\
                         Parent ({}, niche={}, gen={}) is pre-loaded in `$KILN_ARTIFACTS`.{}\n\
                         Make ONE focused, meaningful upgrade aligned with '{}', verify checks pass, then stop.{}{}{}{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, pa.generation, score_hint, lineage_name, profile_block, notebook, critique, note_footer
                    )
                }
            };

            // Deep runway for seed, macro-leap, and compose ants; extra wall headroom for compose
            let mut my_cfg = cfg_ant;
            if matches!(kind, "seed" | "macro-leap" | "compose") {
                my_cfg.max_epochs = cfg_full.max_epochs.min(2);
                my_cfg.max_turns_per_epoch = seed_turns.max(ant_turns);
            }
            if kind == "compose" {
                my_cfg.max_wall_s = my_cfg.max_wall_s.map(|w| w.saturating_add(60));
            }

            let summary = run_single_with_ref(
                ant_id.clone(),
                &inp,
                &run_dir,
                worker_llm,
                &my_cfg,
                Some(teach_c.clone()),
                sock_c,
                msum_c,
                active_checks,
                seed_art_dir.as_deref(),
                ref_champ_dir.as_deref(),
                brief,
                quiet,
            )
            .await;

            let passed_names: HashSet<String> = summary
                .checks
                .iter()
                .filter(|c| c.passed)
                .map(|c| c.name.clone())
                .collect();
            let hard_ok = hard_c.is_subset(&passed_names) && !summary.artifact_files.is_empty();
            let art_dir = run_dir.join("artifacts");
            let bytes = dir_source_bytes(&art_dir);
            let sb_name = size_bucket(bytes);
            let niche = format!("{}:{}", lineage_name, sb_name);
            let check_time_s: f64 = summary.checks.iter().map(|c| c.duration_s).sum();
            let gen = parent_a.as_ref().map(|p| p.generation + 1).unwrap_or(1);

            let exp_note = if !summary.final_note.is_empty() {
                summary.final_note.clone()
            } else if !hard_ok {
                summary
                    .checks
                    .iter()
                    .find(|c| !c.passed)
                    .map(|c| {
                        c.output
                            .lines()
                            .rev()
                            .find(|l| !l.trim().is_empty())
                            .unwrap_or("check failed")
                            .trim()
                            .chars()
                            .take(180)
                            .collect()
                    })
                    .unwrap_or_else(|| summary.error.chars().take(180).collect())
            } else {
                String::new()
            };

            let mut accepted = false;
            let assigned_slug = assigned_subtask
                .as_ref()
                .map(|s| s.slug.clone())
                .or_else(|| {
                    compose_pair
                        .as_ref()
                        .map(|(a, b)| format!("{}+{}", a.slug, b.slug))
                });

            {
                let mut g = st_arc.lock().await;
                g.total_tokens += summary.total_tokens;
                g.completed_count += 1;
                if summary.score.is_some() {
                    g.detected_opt_mode = true;
                }

                let prev_global_best = best_resident(&g.archive).and_then(|e| e.score);
                let mut beat_global = false;
                let mut saved_dst: Option<PathBuf> = None;

                if hard_ok {
                    let beats = match g.archive.get(&niche) {
                        None => true,
                        Some(inc) => {
                            let new_k = fitness_key(summary.checks_passed, summary.score, check_time_s, gen);
                            let old_k = fitness_key(inc.checks_passed, inc.score, inc.check_time_s, inc.generation);
                            new_k > old_k
                        }
                    };
                    if beats {
                        let dst = adir_root.join(&ant_id).join("artifacts");
                        if copy_tree_cow(&art_dir, &dst).is_ok() {
                            accepted = true;
                            saved_dst = Some(dst.clone());
                            g.accepted_count += 1;
                            if let (Some(ns), Some(os)) = (summary.score, prev_global_best) {
                                if ns > os {
                                    beat_global = true;
                                }
                            } else if summary.score.is_some() {
                                beat_global = true;
                            }
                            g.archive.insert(
                                niche.clone(),
                                ArchiveEntry {
                                    niche: niche.clone(),
                                    lineage: lineage_name.to_string(),
                                    size_bucket: sb_name.to_string(),
                                    ant_id: ant_id.clone(),
                                    generation: gen,
                                    checks_passed: summary.checks_passed,
                                    checks_total: summary.checks_total,
                                    score: summary.score,
                                    check_time_s: (check_time_s * 1000.0).round() / 1000.0,
                                    artifact_bytes: bytes,
                                    artifacts_dir: dst.display().to_string(),
                                    parent_a: parent_a.as_ref().map(|p| p.ant_id.clone()),
                                    parent_b: parent_b.as_ref().map(|p| p.ant_id.clone()),
                                },
                            );
                            if promote_incremental {
                                if let Some(top) = best_resident(&g.archive) {
                                    if top.ant_id == ant_id {
                                        let _ = copy_tree_cow(&dst, &proj_art_root);
                                    }
                                }
                            }
                            if !quiet {
                                let sc = summary
                                    .score
                                    .map(|s| format!(", score={:.3}", s))
                                    .unwrap_or_default();
                                let st_tag = assigned_slug
                                    .as_deref()
                                    .map(|s| format!(" [{}]", s))
                                    .unwrap_or_default();
                                eprintln!(
                                    "[evolve] ACCEPTED {} ({}{}) -> niche={} ({}/{} checks{}, {:.1}KB src, archive={})",
                                    ant_id,
                                    kind,
                                    st_tag,
                                    niche,
                                    summary.checks_passed,
                                    summary.checks_total,
                                    sc,
                                    bytes as f64 / 1024.0,
                                    g.archive.len()
                                );
                            }
                        }
                    }
                }

                // Update assigned sub-task record (saving component artifact even if it didn't beat a different niche, so Composer can merge!)
                if let Some(ref st_info) = assigned_subtask {
                    if let Some(st) = g.subtasks.iter_mut().find(|s| s.slug == st_info.slug) {
                        let parent_score = parent_a.as_ref().and_then(|p| p.score);
                        let beat_parent = match (summary.score, parent_score) {
                            (Some(ns), Some(ps)) => ns > ps * 1.02,
                            (Some(_), None) => true,
                            _ => false,
                        };
                        if hard_ok && (beat_global || beat_parent || (accepted && parent_score.is_none())) {
                            let is_new_st_best = match (summary.score, st.best_score) {
                                (Some(ns), Some(os)) => ns > os,
                                (Some(_), None) => true,
                                _ => st.best_ant_id.is_none(),
                            };
                            st.improvements += 1;
                            st.fail_streak = 0;
                            if is_new_st_best {
                                let dst = match saved_dst {
                                    Some(d) => d,
                                    None => {
                                        let d = adir_root.join(&ant_id).join("artifacts");
                                        let _ = copy_tree_cow(&art_dir, &d);
                                        d
                                    }
                                };
                                st.best_score = summary.score;
                                st.best_ant_id = Some(ant_id.clone());
                                st.best_artifacts_dir = Some(dst.display().to_string());
                                st.base_artifacts_dir = parent_a.as_ref().map(|p| p.artifacts_dir.clone());
                            }
                        } else {
                            st.fail_streak += 1;
                        }
                    }
                }

                g.experiments.push(ExperimentEntry {
                    ant_id: ant_id.clone(),
                    kind: kind.to_string(),
                    lineage: lineage_name.to_string(),
                    subtask: assigned_slug.clone(),
                    parent_a: parent_a.as_ref().map(|p| p.ant_id.clone()),
                    parent_b: parent_b.as_ref().map(|p| p.ant_id.clone()),
                    status: summary.status.clone(),
                    accepted,
                    score: summary.score,
                    duration_s: summary.duration_s,
                    note: exp_note,
                });
                write_experiments_md(&exp_path, &g.experiments, &g.subtasks, &g.latest_profile);

                g.genealogy.push(GenealogyEvent {
                    ant_id: ant_id.clone(),
                    kind: kind.to_string(),
                    target_lineage: lineage_name.to_string(),
                    subtask: assigned_slug,
                    parent_a: parent_a.as_ref().map(|p| p.ant_id.clone()),
                    parent_b: parent_b.as_ref().map(|p| p.ant_id.clone()),
                    niche,
                    status: summary.status.clone(),
                    checks_passed: summary.checks_passed,
                    checks_total: summary.checks_total,
                    score: summary.score,
                    artifact_bytes: bytes,
                    accepted,
                    tokens: summary.total_tokens,
                    duration_s: summary.duration_s,
                });
            }

            Some(summary.backend)
        })
    };

    // Synchronized Macro Wave Loop:
    //   Phase 0: Seed Wave (parallel until >= 1 valid Champion exists)
    //   Phase 1+: Immediate Compose (if >= 2 orthogonal subtasks won)
    //          -> Synchronous Macro Profiler (measures live Champion BEFORE wave starts!)
    //          -> Parallel Subtask / Macro-Leap Wave
    //          -> Periodic Bar-Raiser (if enabled)
    let mut next_idx: usize = 1;
    while next_idx <= total_ants {
        {
            let g = state.lock().await;
            if g.total_tokens >= max_batch_tokens {
                break;
            }
        }

        // Phase 0: Seed Wave while archive is empty
        let archive_empty = state.lock().await.archive.is_empty();
        if archive_empty {
            let rem = total_ants - next_idx + 1;
            let seed_n = rem.min(eff_conc.min(3));
            let mut jobs = Vec::with_capacity(seed_n);
            {
                let g = state.lock().await;
                let is_opt = match niche_mode.as_str() {
                    "opt" => true,
                    "app" => false,
                    _ => g.detected_opt_mode,
                };
                let lineages = if is_opt { OPT_LINEAGES } else { APP_LINEAGES };
                let checks = g.ratchet_checks.clone();
                let crit = g.latest_critique.clone();
                let prof = g.latest_profile.clone();
                let nb = render_lab_notebook_prompt(&g.experiments, 2800);
                for _ in 0..seed_n {
                    let idx = next_idx;
                    next_idx += 1;
                    let (lname, lguide) = lineages[(idx - 1) % lineages.len()];
                    jobs.push(AntJob {
                        idx,
                        kind: "seed",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: None,
                        parent_b: None,
                        seed_override: None,
                        merge_note: String::new(),
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: prof.clone(),
                        notebook: nb.clone(),
                    });
                }
            }
            let handles: Vec<_> = jobs.into_iter().map(&spawn_job).collect();
            for h in handles {
                if let Ok(Some(bk)) = h.await {
                    sample_backend = bk;
                }
            }
            continue;
        }

        // Step 1: Immediate Component Composer — runs BEFORE any re-profile can replace subtasks!
        let compose_job: Option<AntJob> = {
            let mut g = state.lock().await;
            let mut cp = std::mem::take(&mut g.composed_pairs);
            let pair = find_composable_pair(&g.subtasks, &mut cp);
            g.composed_pairs = cp;
            pair.map(|(st_a, st_b)| {
                let idx = next_idx;
                next_idx += 1;
                let is_opt = match niche_mode.as_str() {
                    "opt" => true,
                    "app" => false,
                    _ => g.detected_opt_mode,
                };
                let lineages = if is_opt { OPT_LINEAGES } else { APP_LINEAGES };
                let (lname, lguide) = lineages[(idx - 1) % lineages.len()];
                let residents: Vec<ArchiveEntry> = g.archive.values().cloned().collect();
                let pa_dir = st_a.best_artifacts_dir.clone().unwrap_or_default();
                let pb_dir = st_b.best_artifacts_dir.clone().unwrap_or_default();
                let pa_id = st_a.best_ant_id.clone().unwrap_or_default();
                let pb_id = st_b.best_ant_id.clone().unwrap_or_default();
                let pa = residents
                    .iter()
                    .find(|r| r.ant_id == pa_id)
                    .cloned()
                    .unwrap_or_else(|| ArchiveEntry {
                        niche: format!("compose:{}", st_a.slug),
                        lineage: lname.to_string(),
                        size_bucket: "balanced".to_string(),
                        ant_id: pa_id,
                        generation: 2,
                        checks_passed: 1,
                        checks_total: 1,
                        score: st_a.best_score,
                        check_time_s: 0.0,
                        artifact_bytes: 0,
                        artifacts_dir: pa_dir,
                        parent_a: None,
                        parent_b: None,
                    });
                let pb = residents
                    .iter()
                    .find(|r| r.ant_id == pb_id)
                    .cloned()
                    .unwrap_or_else(|| ArchiveEntry {
                        niche: format!("compose:{}", st_b.slug),
                        lineage: lname.to_string(),
                        size_bucket: "balanced".to_string(),
                        ant_id: pb_id,
                        generation: 2,
                        checks_passed: 1,
                        checks_total: 1,
                        score: st_b.best_score,
                        check_time_s: 0.0,
                        artifact_bytes: 0,
                        artifacts_dir: pb_dir,
                        parent_a: None,
                        parent_b: None,
                    });
                let base_dir_str = st_a
                    .base_artifacts_dir
                    .as_deref()
                    .or(st_b.base_artifacts_dir.as_deref());
                let premerge_dir = batch_dir.join(format!("ant-{:04}", idx)).join("premerge");
                let (seed_override, merge_note) = match three_way_merge(
                    base_dir_str.map(Path::new),
                    Path::new(&pa.artifacts_dir),
                    Path::new(&pb.artifacts_dir),
                    &premerge_dir,
                ) {
                    Ok(rep) => {
                        let brief = rep.format_brief();
                        if !quiet && (!rep.copied_disjoint.is_empty() || !rep.clean_merged.is_empty()) {
                            eprintln!(
                                "[evolve] 3-way pre-merge ant-{:04}: {} disjoint, {} git-merged, {} conflicts",
                                idx,
                                rep.copied_disjoint.len(),
                                rep.clean_merged.len(),
                                rep.conflicts.len()
                            );
                        }
                        (Some(premerge_dir), brief)
                    }
                    Err(_) => (None, String::new()),
                };
                if !quiet {
                    eprintln!(
                        "[evolve] COMPOSING ant-{:04}: {} ({}) + {} ({})",
                        idx, st_a.slug, pa.ant_id, st_b.slug, pb.ant_id
                    );
                }
                AntJob {
                    idx,
                    kind: "compose",
                    lineage_name: lname,
                    lineage_guide: lguide,
                    assigned_subtask: None,
                    compose_pair: Some((st_a, st_b)),
                    parent_a: Some(pa),
                    parent_b: Some(pb),
                    seed_override,
                    merge_note,
                    active_checks: g.ratchet_checks.clone(),
                    critique: g.latest_critique.clone(),
                    profile_md: g.latest_profile.clone(),
                    notebook: render_lab_notebook_prompt(&g.experiments, 2800),
                }
            })
        };
        if let Some(job) = compose_job {
            if let Ok(Some(bk)) = spawn_job(job).await {
                sample_backend = bk;
            }
            continue;
        }

        // Step 2: Synchronous Macro Profiler Gate — completes BEFORE wave ants launch!
        let rem = total_ants - next_idx + 1;
        let macro_req = {
            let g = state.lock().await;
            let top = best_resident(&g.archive);
            let has_active_unspent = g
                .subtasks
                .iter()
                .any(|st| st.active && st.ants_spent < st.allocated_ants);
            let champ_changed = top
                .as_ref()
                .map(|t| Some(t.ant_id.clone()) != g.last_profiled_ant_id)
                .unwrap_or(false);
            if macro_every > 0
                && rem >= 3
                && (g.macro_pass_num == 0 || champ_changed || !has_active_unspent)
            {
                top.map(|t| {
                    let is_opt = match niche_mode.as_str() {
                        "opt" => true,
                        "app" => false,
                        _ => g.detected_opt_mode,
                    };
                    (t.ant_id, PathBuf::from(t.artifacts_dir), g.experiments.clone(), is_opt)
                })
            } else {
                None
            }
        };
        if let Some((top_id, top_dir, exp_snap, is_opt)) = macro_req {
            let pnum = {
                let mut g = state.lock().await;
                g.macro_pass_num += 1;
                g.macro_pass_num
            };
            let wave_budget = rem.min(macro_every.max(eff_conc));
            let (new_tasks, prof_md, mtoks) = run_macro_profiler(
                pnum,
                &raiser_llm,
                &inputs_dir,
                &top_dir,
                &batch_dir.join(format!("macro-profiler-{:02}", pnum)),
                &micro_checks_dir,
                &config,
                &teaching,
                &exp_snap,
                wave_budget,
                is_opt,
                &anchor,
                quiet,
            )
            .await;
            let mut g = state.lock().await;
            g.total_tokens += mtoks;
            g.last_profiled_ant_id = Some(top_id);
            if !prof_md.is_empty() {
                g.latest_profile = prof_md;
                let _ = fs::write(batch_dir.join("profile.md"), &g.latest_profile);
            }
            if !new_tasks.is_empty() {
                if !quiet {
                    let slugs: Vec<String> = new_tasks
                        .iter()
                        .map(|t| {
                            let sh = t
                                .time_share_pct
                                .map(|p| format!(":{:.0}%", p))
                                .unwrap_or_default();
                            format!("{}{}({})", t.slug, sh, t.allocated_ants)
                        })
                        .collect();
                    eprintln!(
                        "[macro-profiler-{}] decomposed wave ({} ants) -> {}",
                        pnum,
                        wave_budget,
                        slugs.join(", ")
                    );
                }
                g.subtasks = new_tasks;
                let _ = fs::write(
                    batch_dir.join("subtasks.json"),
                    serde_json::to_string_pretty(&g.subtasks).unwrap_or_default(),
                );
                write_experiments_md(&experiments_path, &g.experiments, &g.subtasks, &g.latest_profile);
            }
        }

        // Step 3: Parallel Subtask / Exploration Wave
        let rem = total_ants - next_idx + 1;
        let mut jobs = Vec::new();
        {
            let mut g = state.lock().await;
            let is_opt = match niche_mode.as_str() {
                "opt" => true,
                "app" => false,
                _ => g.detected_opt_mode,
            };
            let lineages = if is_opt { OPT_LINEAGES } else { APP_LINEAGES };
            let residents: Vec<ArchiveEntry> = g.archive.values().cloned().collect();
            let active_sts = g
                .subtasks
                .iter()
                .filter(|st| st.active && st.ants_spent < st.allocated_ants)
                .count();
            // Reserve 1 ant for Component Composer if near budget end with >= 2 active subtasks!
            let wave_n = if active_sts >= 2 && rem >= 3 && rem <= eff_conc {
                rem - 1
            } else {
                rem.min(eff_conc)
            };
            let checks = g.ratchet_checks.clone();
            let crit = g.latest_critique.clone();
            let prof = g.latest_profile.clone();
            let nb = render_lab_notebook_prompt(&g.experiments, 2800);

            for _ in 0..wave_n {
                let idx = next_idx;
                next_idx += 1;
                let (lname, lguide) = lineages[(idx - 1) % lineages.len()];
                if let Some(st) = pick_subtask(&mut g.subtasks) {
                    let pa = best_resident(&g.archive)
                        .unwrap_or_else(|| residents[(idx * 5) % residents.len()].clone());
                    jobs.push(AntJob {
                        idx,
                        kind: "subtask",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        assigned_subtask: Some(st),
                        compose_pair: None,
                        parent_a: Some(pa),
                        parent_b: None,
                        seed_override: None,
                        merge_note: String::new(),
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: prof.clone(),
                        notebook: nb.clone(),
                    });
                } else if residents.len() >= 2 && idx % 3 == 0 {
                    let pa = best_resident(&g.archive)
                        .unwrap_or_else(|| residents[(idx * 7) % residents.len()].clone());
                    let pb = residents
                        .iter()
                        .find(|r| r.niche != pa.niche)
                        .cloned()
                        .unwrap_or_else(|| residents[(idx * 13 + 1) % residents.len()].clone());
                    jobs.push(AntJob {
                        idx,
                        kind: "crossover",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: Some(pa),
                        parent_b: Some(pb),
                        seed_override: None,
                        merge_note: String::new(),
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: prof.clone(),
                        notebook: nb.clone(),
                    });
                } else {
                    let pa = best_resident(&g.archive)
                        .unwrap_or_else(|| residents[0].clone());
                    let leap_l = if is_opt { OPT_LINEAGES[3] } else { APP_LINEAGES[3] };
                    jobs.push(AntJob {
                        idx,
                        kind: "macro-leap",
                        lineage_name: leap_l.0,
                        lineage_guide: leap_l.1,
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: Some(pa),
                        parent_b: None,
                        seed_override: None,
                        merge_note: String::new(),
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: prof.clone(),
                        notebook: nb.clone(),
                    });
                }
            }
        }
        let handles: Vec<_> = jobs.into_iter().map(&spawn_job).collect();
        for h in handles {
            if let Ok(Some(bk)) = h.await {
                sample_backend = bk;
            }
        }

        // Step 4: Periodic Executable Bar-Raiser (between waves, when raiser_every > 0)
        let raiser_req = {
            let mut g = state.lock().await;
            if raiser_every > 0 && g.accepted_count >= g.next_raiser_at {
                best_resident(&g.archive).map(|top| {
                    g.next_raiser_at = g.accepted_count + raiser_every;
                    let shift_num = g.bar_raisers.len() + 1;
                    let existing: Vec<String> = hard_check_names
                        .iter()
                        .cloned()
                        .chain(
                            g.ratchet_checks
                                .iter()
                                .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from)),
                        )
                        .collect();
                    (shift_num, PathBuf::from(top.artifacts_dir), existing)
                })
            } else {
                None
            }
        };
        if let Some((shift_num, top_dir, existing_names)) = raiser_req {
            let br = run_bar_raiser(
                shift_num,
                &inputs_dir,
                &top_dir,
                &batch_dir.join(format!("bar-raiser-{:02}", shift_num)),
                &ratchet_checks_dir,
                &existing_names,
                &raiser_llm,
                &config,
                &teaching,
                &anchor,
                18,
                quiet,
            )
            .await;
            let mut g = state.lock().await;
            g.total_tokens += br.prompt_tokens + br.completion_tokens;
            for cname in &br.accepted_checks {
                let p = ratchet_checks_dir.join(cname);
                if p.is_file() && !g.ratchet_checks.contains(&p) {
                    g.ratchet_checks.push(p);
                }
            }
            if !br.critique.is_empty() || !br.accepted_checks.is_empty() {
                let mut blocks = Vec::new();
                for name in &br.accepted_checks {
                    if let Some(diag) = br.accepted_failures.get(name) {
                        blocks.push(format!("### {}\n```\n{}\n```", name, diag));
                    }
                }
                g.latest_critique = format!(
                    "Bar-Raiser Shift {} ({}):\n{}\n\n{}",
                    shift_num,
                    br.tier,
                    blocks.join("\n"),
                    br.critique
                );
            }
            g.bar_raisers.push(br);
        }
    }

    if let Some(proxy) = shared_mcp {
        proxy.close().await;
    }

    let mut st = state.lock().await;
    let mut archive_vec: Vec<ArchiveEntry> = st.archive.values().cloned().collect();
    archive_vec.sort_by(|a, b| {
        fitness_key(b.checks_passed, b.score, b.check_time_s, b.generation)
            .cmp(&fitness_key(a.checks_passed, a.score, a.check_time_s, a.generation))
    });

    let mut final_judge = None;
    let mut best_entry = archive_vec.first().cloned();
    let has_objective_score = best_entry.as_ref().and_then(|e| e.score).is_some();
    if archive_vec.len() >= 2 && !has_objective_score {
        let top_k: Vec<RunSummary> = archive_vec
            .iter()
            .take(6)
            .map(|e| RunSummary {
                run_id: e.ant_id.clone(),
                status: "passed".to_string(),
                backend: sample_backend.clone(),
                model: base_llm.model.clone(),
                epochs: 1,
                turns: 0,
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                duration_s: e.check_time_s,
                checks_passed: e.checks_passed,
                checks_total: e.checks_total,
                all_checks_passed: e.checks_passed == e.checks_total,
                score: e.score,
                breaker_passed: None,
                breaker_notes: String::new(),
                artifact_files: Vec::new(),
                checks: Vec::new(),
                final_note: String::new(),
                error: String::new(),
            })
            .collect();
        let cand_args: Vec<(String, PathBuf, &RunSummary)> = archive_vec
            .iter()
            .take(6)
            .enumerate()
            .map(|(i, e)| (e.ant_id.clone(), PathBuf::from(&e.artifacts_dir), &top_k[i]))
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
        st.total_tokens += jr.prompt_tokens + jr.completion_tokens;
        if let Some(ref best_id) = jr.best_run {
            if let Some(found) = archive_vec.iter().find(|e| &e.ant_id == best_id) {
                best_entry = Some(found.clone());
            }
        }
        final_judge = Some(jr);
    }

    let gen_lines: Vec<String> = st
        .genealogy
        .iter()
        .filter_map(|e| serde_json::to_string(e).ok())
        .collect();
    if !gen_lines.is_empty() {
        let _ = fs::write(batch_dir.join("genealogy.jsonl"), gen_lines.join("\n") + "\n");
    }
    if !st.subtasks.is_empty() {
        let _ = fs::write(
            batch_dir.join("subtasks.json"),
            serde_json::to_string_pretty(&st.subtasks).unwrap_or_default(),
        );
    }
    write_experiments_md(&experiments_path, &st.experiments, &st.subtasks, &st.latest_profile);

    let resolved_niche_mode = match niche_mode.as_str() {
        "opt" => "opt".to_string(),
        "app" => "app".to_string(),
        _ => {
            if st.detected_opt_mode {
                "opt (auto)".to_string()
            } else {
                "app (auto)".to_string()
            }
        }
    };

    let summary = EvolveSummary {
        batch_id: batch_id.clone(),
        project_dir: project_dir.display().to_string(),
        model: base_llm.model.clone(),
        raiser_model: raiser_llm.model.clone(),
        sandbox: sample_backend,
        anchor,
        niche_mode: resolved_niche_mode,
        total_ants,
        concurrency: eff_conc,
        exec_slots: exec_slots_count,
        accepted_mutations: st.accepted_count,
        duration_s: (start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        total_tokens: st.total_tokens,
        best_niche: best_entry.as_ref().map(|e| e.niche.clone()),
        best_ant_id: best_entry.as_ref().map(|e| e.ant_id.clone()),
        best_score: best_entry.as_ref().and_then(|e| e.score),
        best_artifacts_dir: best_entry.as_ref().map(|e| e.artifacts_dir.clone()),
        active_ratchet_checks: st
            .ratchet_checks
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
            .collect(),
        subtasks: st.subtasks.clone(),
        archive: archive_vec,
        bar_raisers: st.bar_raisers.clone(),
        final_judge,
    };

    fs::write(
        batch_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    fs::write(batch_dir.join("summary.md"), render_evolve_markdown(&summary))?;
    Ok(summary)
}
