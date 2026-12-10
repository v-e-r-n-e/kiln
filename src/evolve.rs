//! Hierarchical MAP-Elites Evolutionary Archive (`kiln evolve` v0.4).
//!
//! Combines:
//! 1. **Domain-Aware MAP-Elites Niches** (`auto | app | opt`) using source-only byte buckets
//!    (ignoring compiled `.so`/`.pyc` binaries so native C/Cython artifacts keep niche diversity).
//! 2. **Shared Lab Notebook (`EXPERIMENTS.md`)**: every ant's technique, score, and failure notes
//!    are persisted and injected into subsequent ants so generations compound without repeating dead ends.
//! 3. **Macro Sub-Task Coordinator + Dynamic Ant-Budget Allocator (`--macro-every K`)**:
//!    periodically decomposes the current Champion into 2-4 concrete sub-tasks/bottlenecks with
//!    allocated ant budgets, prunes dead-end sub-tasks automatically, and reserves ~25% of ants
//!    for deep `macro-leap` / `crossover` paradigm shifts.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{Mutex, Semaphore};

use crate::llm::LLMClient;
use crate::mcp::MCPProxy;
use crate::ratchet::{king_of_hill_judge, run_bar_raiser, BarRaiserResult, JudgeResult};
use crate::runner::{
    build_symbol_skeleton, collect_artifact_snapshot, discover_checks, read_bounded_file,
    run_single_with_ref, RunConfig, RunSummary,
};
use crate::sandbox::copy_tree_cow;
use crate::teach::{load_teaching_bundle, TeachingBundle};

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
    pub kind: String, // "seed" | "subtask" | "mutate" | "crossover" | "macro-leap"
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
    genealogy: Vec<GenealogyEvent>,
    experiments: Vec<ExperimentEntry>,
    subtasks: Vec<SubTask>,
    bar_raisers: Vec<BarRaiserResult>,
    completed_count: usize,
    accepted_count: usize,
    total_tokens: u64,
    next_raiser_at: usize,
    raiser_running: bool,
    next_macro_at: usize,
    macro_running: bool,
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
                if fname == ".git" || fname == "__pycache__" || fname == ".kiln" {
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
/// with zero improvements) and routes ant budget toward active subtasks with highest yield.
pub fn pick_subtask(subtasks: &mut [SubTask]) -> Option<SubTask> {
    // Auto-prune dead ends so remaining budget shifts to productive subtasks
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
            // Prioritize unexplored (ants_spent == 0) first, then highest improvement yield
            let a_unexplored = u8::from(a.ants_spent == 0);
            let b_unexplored = u8::from(b.ants_spent == 0);
            let a_yield = ((a.improvements + 1) as f64) / ((a.ants_spent + 1) as f64);
            let b_yield = ((b.improvements + 1) as f64) / ((b.ants_spent + 1) as f64);
            a_unexplored
                .cmp(&b_unexplored)
                .then_with(|| a_yield.partial_cmp(&b_yield).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.ants_spent.cmp(&b.ants_spent).reverse())
        })
        .map(|(i, _)| i)?;

    subtasks[best_idx].ants_spent += 1;
    Some(subtasks[best_idx].clone())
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

    // Top 5 highest-scoring accepted experiments first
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

    // Most recent 12 experiments (including FAIL dead-ends so future ants don't repeat them!)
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

fn write_experiments_md(path: &Path, experiments: &[ExperimentEntry], subtasks: &[SubTask]) {
    let mut lines = vec!["# Shared Evolutionary Lab Notebook (`EXPERIMENTS.md`)".to_string(), String::new()];
    if !subtasks.is_empty() {
        lines.push("## Active Macro Sub-Task Decomposition".to_string());
        for st in subtasks {
            let state = if st.active { "active" } else { "pruned" };
            let bs = st
                .best_score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            lines.push(format!(
                "- `{}` ({}, budget {}/{}, improvements={}, best={}): {} — {}",
                st.slug, st.title, st.ants_spent, st.allocated_ants, st.improvements, bs, state, st.directive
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

/// Macro Strategist: inspects the current Champion + Lab Notebook and divides the remaining
/// ant budget across 2-4 concrete, non-overlapping sub-tasks targeting the biggest bottlenecks.
async fn run_macro_decompose(
    llm: &LLMClient,
    inputs_dir: &Path,
    champion_dir: &Path,
    experiments: &[ExperimentEntry],
    remaining_ants: usize,
    is_opt_mode: bool,
    anchor: &str,
) -> (Vec<SubTask>, u64) {
    // Reserve ~25% of remaining ants for macro-leap / crossover explorers
    let subtask_budget = ((remaining_ants * 3) / 4).max(2);
    let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 3500);
    let champ_snap = collect_artifact_snapshot(champion_dir, 9000);
    let notebook = render_lab_notebook_prompt(experiments, 3500);
    let domain_hint = if is_opt_mode {
        "This is a quantitative optimization task (higher KILN_SCORE is better). Decompose into concrete, orthogonal performance bottlenecks (e.g., Python->C marshaling elimination, algorithmic/asymptotic reformulation, bit-parallel/AVX2 C kernel, memory/cache workspace reuse) that individual ants can optimize step-by-step."
    } else {
        "Decompose into 2-4 concrete, non-overlapping engineering/quality sub-tasks (specific modules, mechanics, edge-case hardening, or polish) that individual ants can execute cleanly one at a time."
    };
    let anchor_hint = if anchor.is_empty() {
        String::new()
    } else {
        format!("\nGold-standard anchor: {}", anchor)
    };

    let messages = vec![
        json!({
            "role": "system",
            "content": format!(
                "You are a Macro Evolution Strategist directing a fleet of autonomous engineering ants.\n\
                 {}\n\
                 Given the spec, current Champion code, and Shared Lab Notebook, divide an ant budget of {} ants \
                 across 2 to 4 concrete, NON-OVERLAPPING sub-tasks targeting the highest-leverage bottlenecks or upgrades.\n\
                 Each sub-task must be specific enough for ONE ant to execute cleanly without rewriting unrelated parts.\n\
                 DO NOT propose techniques that already failed in the Lab Notebook.\n\
                 Respond ONLY with valid JSON:\n\
                 {{\"subtasks\": [{{\"slug\": \"short-kebab-slug\", \"title\": \"Short Title\", \"directive\": \"Exact file/function to change, concrete technique, and target bottleneck\", \"ants\": 3}}]}}",
                domain_hint, subtask_budget
            )
        }),
        json!({
            "role": "user",
            "content": format!(
                "# Spec\n{}{}\n\n# Current Best Champion\n{}\n{}\n\nAllocate total {} ants across 2-4 high-leverage sub-tasks.",
                spec_text, anchor_hint, champ_snap, notebook, subtask_budget
            )
        }),
    ];

    let Ok(resp) = llm.chat(&messages, None, Some(0.2)).await else {
        return (Vec::new(), 0);
    };
    let toks = resp.total_tokens;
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
    let Ok(parsed) = serde_json::from_str::<Value>(&json_text) else {
        return (Vec::new(), toks);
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
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("subtask-{}", i + 1));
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
            if !directive.is_empty() {
                out.push(SubTask {
                    slug,
                    title,
                    directive,
                    allocated_ants: ants,
                    ants_spent: 0,
                    improvements: 0,
                    fail_streak: 0,
                    best_score: None,
                    active: true,
                });
            }
        }
    }
    (out, toks)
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
        rows.push("Macro Sub-Tasks:".to_string());
        for st in &summary.subtasks {
            let bs = st
                .best_score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            rows.push(format!(
                "  - {:<24} budget={}/{}  impr={}  best={:<8} [{}]",
                st.slug,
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
        format!("# Hierarchical MAP-Elites Archive `{}`", summary.batch_id),
        String::new(),
        format!("- **Model (Ants):** `{}`", summary.model),
        format!("- **Model (Macro / Raiser / Judge):** `{}`", summary.raiser_model),
        format!("- **Niche Mode:** `{}` | **Sandbox:** `{}`", summary.niche_mode, summary.sandbox),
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
        lines.push("## Macro Sub-Task Decomposition".to_string());
        lines.push(String::new());
        lines.push("| Sub-Task | Budget Used | Improvements | Best Score | Status | Directive |".to_string());
        lines.push("|---|---:|---:|---:|---|---|".to_string());
        for st in &summary.subtasks {
            let bs = st
                .best_score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            lines.push(format!(
                "| `{}` | {}/{} | {} | {} | {} | {} |",
                st.slug,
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
    let experiments_path = batch_dir.join("EXPERIMENTS.md");
    fs::create_dir_all(&archive_dir)?;
    fs::create_dir_all(&ratchet_checks_dir)?;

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

    // Auto-detect optimization mode from spec/checks if niche_mode == "auto"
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
        genealogy: Vec::new(),
        experiments: Vec::new(),
        subtasks: Vec::new(),
        bar_raisers: Vec::new(),
        completed_count: 0,
        accepted_count: 0,
        total_tokens: 0,
        next_raiser_at: if raiser_every > 0 { raiser_every } else { usize::MAX },
        raiser_running: false,
        next_macro_at: if macro_every > 0 { macro_every } else { usize::MAX },
        macro_running: false,
        detected_opt_mode: initial_opt_mode,
    }));

    let eff_conc = concurrency.max(1).min(total_ants.max(1));
    let worker_gate = Arc::new(Semaphore::new(eff_conc));

    let mut ant_cfg = config.clone();
    ant_cfg.max_epochs = 1;
    ant_cfg.max_turns_per_epoch = ant_turns.max(2);

    log(&format!(
        "=== EVOLVE v0.4 HIERARCHICAL MAP-ELITES | ants={}, conc={}, slots={}, ant_turns={}, seed_turns={}, macro_every={}, raiser_every={}, niches={} ===",
        total_ants, eff_conc, exec_slots_count, ant_turns, seed_turns, macro_every, raiser_every,
        if initial_opt_mode { "opt" } else { niche_mode.as_str() }
    ));

    let mut handles = Vec::with_capacity(total_ants);
    let mut sample_backend = config.sandbox.backend.clone();
    let niche_mode_arc = Arc::new(niche_mode.clone());

    for idx in 1..=total_ants {
        let gate = worker_gate.clone();
        let st_arc = state.clone();
        let inp = inputs_dir.clone();
        let proj_art_root = project_dir.join("artifacts");
        let bdir = batch_dir.clone();
        let adir_root = archive_dir.clone();
        let rc_dir = ratchet_checks_dir.clone();
        let exp_path = experiments_path.clone();
        let cfg_ant = ant_cfg.clone();
        let cfg_full = config.clone();
        let teach_c = teaching.clone();
        let sock_c = mcp_sock.clone();
        let msum_c = mcp_summary.clone();
        let hard_c = hard_check_names.clone();
        let anchor_c = anchor.clone();
        let nmode_c = niche_mode_arc.clone();

        let temp = Some(((0.35 + 0.55 * ((idx % 10) as f64 / 9.0)) * 100.0).round() / 100.0);
        let worker_llm = base_llm.clone_with_temp(temp);
        let raiser_c = raiser_llm.clone();

        handles.push(tokio::spawn(async move {
            let _permit = gate.acquire_owned().await.expect("worker_gate");
            let ant_id = format!("ant-{:04}", idx);
            let run_dir = bdir.join(&ant_id);

            // Snapshot parent(s), active subtask, lab notebook, and checks from archive
            let (kind, lineage_name, lineage_guide, assigned_subtask, parent_a, parent_b, active_checks, critique, notebook, skip) = {
                let mut g = st_arc.lock().await;
                if g.total_tokens >= max_batch_tokens {
                    ("skip", "", "", None, None, None, Vec::new(), String::new(), String::new(), true)
                } else {
                    let is_opt = match nmode_c.as_str() {
                        "opt" => true,
                        "app" => false,
                        _ => g.detected_opt_mode,
                    };
                    let lineages = if is_opt { OPT_LINEAGES } else { APP_LINEAGES };
                    let (lname, lguide) = lineages[(idx - 1) % lineages.len()];
                    let residents: Vec<ArchiveEntry> = g.archive.values().cloned().collect();
                    let checks = g.ratchet_checks.clone();
                    let crit = g.latest_critique.clone();
                    let nb = render_lab_notebook_prompt(&g.experiments, 3000);

                    if residents.is_empty() {
                        ("seed", lname, lguide, None, None, None, checks, crit, nb, false)
                    } else if idx % 4 == 0 {
                        // Reserve 25% of ants for deep Macro-Leap (fresh paradigm) or Two-Parent Crossover!
                        if residents.len() >= 2 && idx % 8 == 0 {
                            let pa = best_resident(&g.archive)
                                .unwrap_or_else(|| residents[(idx * 7) % residents.len()].clone());
                            let pb = residents
                                .iter()
                                .find(|r| r.niche != pa.niche)
                                .cloned()
                                .unwrap_or_else(|| residents[(idx * 13 + 1) % residents.len()].clone());
                            ("crossover", lname, lguide, None, Some(pa), Some(pb), checks, crit, nb, false)
                        } else {
                            let pa = best_resident(&g.archive)
                                .unwrap_or_else(|| residents[0].clone());
                            let leap_l = if is_opt { OPT_LINEAGES[3] } else { APP_LINEAGES[3] };
                            ("macro-leap", leap_l.0, leap_l.1, None, Some(pa), None, checks, crit, nb, false)
                        }
                    } else if let Some(st) = pick_subtask(&mut g.subtasks) {
                        // Focused Sub-Task Micro-Ant targeting a specific bottleneck from the Macro Coordinator!
                        let pa = best_resident(&g.archive)
                            .unwrap_or_else(|| residents[(idx * 5) % residents.len()].clone());
                        ("subtask", lname, lguide, Some(st), Some(pa), None, checks, crit, nb, false)
                    } else if residents.len() >= 2 && idx % 3 == 0 {
                        let pa = residents[(idx * 7) % residents.len()].clone();
                        let pb_idx = ((idx * 13) + 1) % residents.len();
                        let pb = if residents[pb_idx].niche == pa.niche {
                            residents[(pb_idx + 1) % residents.len()].clone()
                        } else {
                            residents[pb_idx].clone()
                        };
                        ("crossover", lname, lguide, None, Some(pa), Some(pb), checks, crit, nb, false)
                    } else {
                        let pa = if idx % 2 == 0 {
                            best_resident(&g.archive)
                                .unwrap_or_else(|| residents[(idx * 5) % residents.len()].clone())
                        } else {
                            residents[(idx * 5) % residents.len()].clone()
                        };
                        ("mutate", lname, lguide, None, Some(pa), None, checks, crit, nb, false)
                    }
                }
            };

            if skip {
                return None;
            }

            let seed_art_dir = parent_a.as_ref().map(|p| PathBuf::from(&p.artifacts_dir));
            let ref_champ_dir = parent_b.as_ref().map(|p| PathBuf::from(&p.artifacts_dir));
            let note_footer = "\nWhen finished, end your final response with ONE crisp sentence summarizing: (1) technique tried, (2) measured result/score, and (3) #1 remaining bottleneck (recorded in EXPERIMENTS.md for future ants).";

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
                "macro-leap" => {
                    let pa = parent_a.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("\nCurrent Champion KILN_SCORE={:.4} — aim for a 2x-10x paradigm leap!", s))
                        .unwrap_or_default();
                    format!(
                        "Ant {} (MACRO-LEAP EXPLORER, lineage={}): {}\n\
                         Current Champion ({}, niche={}) is pre-loaded in $KILN_ARTIFACTS as a starting reference.{}\n\
                         DO NOT make a minor tweak. Profile first, read the Lab Notebook below so you do NOT repeat failed attempts, \
                         and execute a bold architectural/algorithmic leap (e.g., radically better algorithm, bit-parallel C/AVX2, zero-copy marshaling). \
                         Verify all checks pass before stopping.{}{}{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, score_hint, notebook, critique, note_footer
                    )
                }
                "subtask" => {
                    let pa = parent_a.as_ref().unwrap();
                    let st = assigned_subtask.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("Current Champion KILN_SCORE={:.4} (higher is better — strictly beat it!).", s))
                        .unwrap_or_default();
                    format!(
                        "Ant {} (FOCUSED SUB-TASK `{}` — {}, budget slot {}/{}):\n\
                         Parent Champion ({}, niche={}, gen={}) is pre-loaded in $KILN_ARTIFACTS. {}\n\n\
                         ## YOUR ASSIGNED SUB-TASK (Stay laser-focused on THIS bottleneck; do not break unrelated parts)\n\
                         {}\n\n\
                         Verify all checks pass before stopping.{}{}{}",
                        ant_id,
                        st.slug,
                        st.title,
                        st.ants_spent,
                        st.allocated_ants,
                        pa.ant_id,
                        pa.niche,
                        pa.generation,
                        score_hint,
                        st.directive,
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
                         Parent A ({}, niche={}) is pre-loaded in $KILN_ARTIFACTS.\n\
                         Parent B ({}, niche={}) is mounted READ-ONLY at $KILN_CHAMPION.{}\n\
                         Parent B symbol map:\n{}\n\n\
                         Graft Parent B's strongest traits into $KILN_ARTIFACTS, verify all checks pass, then stop.{}{}{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, pb.ant_id, pb.niche, score_hint, pb_skel, notebook, critique, note_footer
                    )
                }
                _ => {
                    let pa = parent_a.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("\nCurrent Parent KILN_SCORE={:.4} (higher is better) — measurably beat this score while passing all checks!", s))
                        .unwrap_or_default();
                    format!(
                        "Ant {} (MUTATION, target lineage={}): {}\n\
                         Parent ({}, niche={}, gen={}) is pre-loaded in $KILN_ARTIFACTS.{}\n\
                         Make ONE focused, meaningful upgrade aligned with '{}' (and fix any failing ratchet checks), verify checks pass, then stop.{}{}{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, pa.generation, score_hint, lineage_name, notebook, critique, note_footer
                    )
                }
            };

            // Deep runway for seed & macro-leap ants; focused runway for sub-task / mutation micro-ants
            let mut my_cfg = cfg_ant;
            if kind == "seed" || kind == "macro-leap" {
                my_cfg.max_epochs = cfg_full.max_epochs.min(2);
                my_cfg.max_turns_per_epoch = seed_turns.max(ant_turns);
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

            // Build concise lab-notebook note from ant's final output or failure reason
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

            let mut trigger_raiser: Option<(usize, PathBuf, Vec<String>)> = None;
            let mut trigger_macro: Option<(PathBuf, Vec<ExperimentEntry>, usize, bool)> = None;
            let mut accepted = false;
            let assigned_slug = assigned_subtask.as_ref().map(|s| s.slug.clone());

            {
                let mut g = st_arc.lock().await;
                g.total_tokens += summary.total_tokens;
                g.completed_count += 1;
                if summary.score.is_some() {
                    g.detected_opt_mode = true;
                }

                let prev_global_best = best_resident(&g.archive).and_then(|e| e.score);
                let mut beat_global = false;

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
                            if g.accepted_count >= g.next_raiser_at && !g.raiser_running {
                                if let Some(top) = best_resident(&g.archive) {
                                    g.raiser_running = true;
                                    g.next_raiser_at = g.accepted_count + raiser_every;
                                    let shift_num = g.bar_raisers.len() + 1;
                                    let existing: Vec<String> = hard_c
                                        .iter()
                                        .cloned()
                                        .chain(
                                            g.ratchet_checks
                                                .iter()
                                                .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from)),
                                        )
                                        .collect();
                                    trigger_raiser = Some((shift_num, PathBuf::from(top.artifacts_dir), existing));
                                }
                            }
                        }
                    }
                }

                // Update assigned subtask yield / dead-end streak
                if let Some(ref slug) = assigned_slug {
                    if let Some(st) = g.subtasks.iter_mut().find(|s| &s.slug == slug) {
                        if accepted || beat_global {
                            st.improvements += 1;
                            st.fail_streak = 0;
                            if let Some(sc) = summary.score {
                                st.best_score = Some(st.best_score.map(|p| p.max(sc)).unwrap_or(sc));
                            }
                        } else {
                            st.fail_streak += 1;
                        }
                    }
                }

                // Append to Shared Lab Notebook (EXPERIMENTS.md)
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
                write_experiments_md(&exp_path, &g.experiments, &g.subtasks);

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

                // Trigger Macro Sub-Task Decomposition every `macro_every` completed ants!
                let rem_ants = total_ants.saturating_sub(g.completed_count);
                if macro_every > 0
                    && g.completed_count >= g.next_macro_at
                    && !g.macro_running
                    && rem_ants >= 2
                {
                    if let Some(top) = best_resident(&g.archive) {
                        g.macro_running = true;
                        g.next_macro_at = g.completed_count + macro_every;
                        let is_opt = match nmode_c.as_str() {
                            "opt" => true,
                            "app" => false,
                            _ => g.detected_opt_mode,
                        };
                        trigger_macro = Some((
                            PathBuf::from(top.artifacts_dir),
                            g.experiments.clone(),
                            rem_ants,
                            is_opt,
                        ));
                    }
                }
            }

            // Macro Sub-Task Coordinator pass (fast LLM call updating subtask queue + ant budgets)
            if let Some((top_dir, exp_snap, rem_ants, is_opt)) = trigger_macro {
                let (new_tasks, mtoks) = run_macro_decompose(
                    &raiser_c,
                    &inp,
                    &top_dir,
                    &exp_snap,
                    rem_ants,
                    is_opt,
                    &anchor_c,
                )
                .await;
                let mut g = st_arc.lock().await;
                g.total_tokens += mtoks;
                if !new_tasks.is_empty() {
                    if !quiet {
                        let slugs: Vec<String> = new_tasks
                            .iter()
                            .map(|t| format!("{}({})", t.slug, t.allocated_ants))
                            .collect();
                        eprintln!(
                            "[macro] decomposed remaining {} ants -> {}",
                            rem_ants,
                            slugs.join(", ")
                        );
                    }
                    // Retire old exhausted/pruned subtasks and install fresh macro plan
                    g.subtasks = new_tasks;
                    let _ = fs::write(
                        bdir.join("subtasks.json"),
                        serde_json::to_string_pretty(&g.subtasks).unwrap_or_default(),
                    );
                    write_experiments_md(&exp_path, &g.experiments, &g.subtasks);
                }
                g.macro_running = false;
            }

            // Periodic Executable Bar-Raiser environmental shift
            if let Some((shift_num, top_dir, existing_names)) = trigger_raiser {
                let br = run_bar_raiser(
                    shift_num,
                    &inp,
                    &top_dir,
                    &bdir.join(format!("bar-raiser-{:02}", shift_num)),
                    &rc_dir,
                    &existing_names,
                    &raiser_c,
                    &cfg_full,
                    &teach_c,
                    &anchor_c,
                    18,
                    quiet,
                )
                .await;
                let mut g = st_arc.lock().await;
                g.total_tokens += br.prompt_tokens + br.completion_tokens;
                for cname in &br.accepted_checks {
                    let p = rc_dir.join(cname);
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
                g.raiser_running = false;
            }

            Some(summary.backend)
        }));
    }

    for h in handles {
        if let Ok(Some(bk)) = h.await {
            sample_backend = bk;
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
    write_experiments_md(&experiments_path, &st.experiments, &st.subtasks);

    let resolved_niche_mode = match niche_mode.as_str() {
        "opt" => "opt".to_string(),
        "app" => "app".to_string(),
        _ => if st.detected_opt_mode { "opt (auto)".to_string() } else { "app (auto)".to_string() },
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
