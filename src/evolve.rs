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
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;

use crate::llm::{bash_tool_schema, extract_bash_args, LLMClient};
use crate::mcp::MCPProxy;
use crate::ratchet::{king_of_hill_judge, run_bar_raiser, BarRaiserResult, JudgeResult};
use crate::runner::{
    build_symbol_skeleton, collect_artifact_snapshot, discover_checks, parse_kiln_score,
    read_bounded_file, run_single_with_ref, LiveTokenMeter, RunConfig, RunSummary,
};
use crate::sandbox::{copy_tree_cow, promote_tree_atomic, Sandbox};
use crate::teach::{load_teaching_bundle, TeachingBundle};
use crate::tools::{apply_structural_diffusion, is_ignored_dir_name, three_way_merge};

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
    #[serde(default)]
    pub species_id: String,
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
pub struct Species {
    pub id: String,
    pub name: String,
    pub paradigm_brief: String,
    #[serde(default)]
    pub thesis: String,
    pub champion: Option<ArchiveEntry>,
    #[serde(default)]
    pub subtasks: Vec<SubTask>,
    #[serde(default)]
    pub profile_md: String,
    #[serde(default)]
    pub last_profiled_ant_id: Option<String>,
    #[serde(default)]
    pub last_profiled_score: Option<f64>,
    #[serde(skip)]
    pub composed_pairs: HashSet<(String, String)>,
    #[serde(default)]
    pub nursery_waves_left: usize,
    #[serde(default)]
    pub ants_spent: usize,
    #[serde(default)]
    pub waves_without_gain: usize,
    #[serde(default)]
    pub prev_wave_score: Option<f64>,
    #[serde(default)]
    pub velocity: f64,
    #[serde(default)]
    pub distilled_ant_id: Option<String>,
    #[serde(default)]
    pub retired: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeciesSummary {
    pub id: String,
    pub name: String,
    pub thesis: String,
    pub status: String, // "nursery" | "active" | "retired"
    pub ants_spent: usize,
    pub best_ant_id: Option<String>,
    pub best_score: Option<f64>,
    pub artifact_bytes: u64,
    pub velocity: f64,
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
    #[serde(default)]
    pub total_completion_tokens: u64,
    pub best_niche: Option<String>,
    pub best_ant_id: Option<String>,
    #[serde(default)]
    pub best_score: Option<f64>,
    pub best_artifacts_dir: Option<String>,
    pub active_ratchet_checks: Vec<String>,
    #[serde(default)]
    pub subtasks: Vec<SubTask>,
    #[serde(default)]
    pub species: Vec<SpeciesSummary>,
    #[serde(default)]
    pub pareto_frontier: Vec<ArchiveEntry>,
    pub archive: Vec<ArchiveEntry>,
    pub bar_raisers: Vec<BarRaiserResult>,
    pub final_judge: Option<JudgeResult>,
}

struct SharedState {
    archive: BTreeMap<String, ArchiveEntry>,
    species: Vec<Species>,
    scientist_notes: String,
    ratchet_checks: Vec<PathBuf>,
    latest_critique: String,
    latest_profile: String,
    genealogy: Vec<GenealogyEvent>,
    experiments: Vec<ExperimentEntry>,
    bar_raisers: Vec<BarRaiserResult>,
    completed_count: usize,
    accepted_count: usize,
    total_tokens: u64,
    total_completion_tokens: u64,
    tabula_attempts: usize,
    next_raiser_at: usize,
    macro_pass_num: usize,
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
                let Ok(ft) = e.file_type() else {
                    continue;
                };
                if ft.is_symlink() {
                    continue;
                }
                let p = e.path();
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if is_ignored_dir_name(fname) {
                    continue;
                }
                if ft.is_dir() {
                    stack.push(p);
                } else if ft.is_file() {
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

/// Compute the `(Score ↑, SourceBytes ↓)` Pareto frontier across all surviving archive entries.
/// Ensures vastly simpler solutions are NEVER dominated or starved by bloated incumbents.
pub fn pareto_frontier(entries: &[ArchiveEntry]) -> Vec<ArchiveEntry> {
    let mut front = Vec::new();
    for (i, a) in entries.iter().enumerate() {
        let dominated = entries.iter().enumerate().any(|(j, b)| {
            if i == j {
                return false;
            }
            let chk_ge = b.checks_passed >= a.checks_passed;
            let sc_a = a.score.unwrap_or(0.0);
            let sc_b = b.score.unwrap_or(0.0);
            let sc_ge = sc_b >= sc_a;
            let sz_le = b.artifact_bytes <= a.artifact_bytes;
            let strictly = b.checks_passed > a.checks_passed
                || sc_b > sc_a + 1e-9
                || b.artifact_bytes < a.artifact_bytes;
            chk_ge && sc_ge && sz_le && strictly
        });
        if !dominated {
            front.push(a.clone());
        }
    }
    front.sort_by(|a, b| {
        b.score
            .unwrap_or(f64::NEG_INFINITY)
            .partial_cmp(&a.score.unwrap_or(f64::NEG_INFINITY))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.artifact_bytes.cmp(&b.artifact_bytes))
    });
    front
}

/// Choose which living Species gets the next Deepen wave:
/// 1. Protected Nursery FIRST — every rough new paradigm gets its own children before competing!
/// 2. Otherwise: Velocity (`Δscore / ant`) + Pareto Simplicity bonus − plateau penalty.
pub fn select_active_species(species: &[Species], pareto_ids: &HashSet<String>) -> Option<usize> {
    if let Some((idx, _)) = species
        .iter()
        .enumerate()
        .find(|(_, s)| !s.retired && s.champion.is_some() && s.nursery_waves_left > 0)
    {
        return Some(idx);
    }
    species
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.retired && s.champion.is_some())
        .max_by(|(_, a), (_, b)| {
            let prio = |s: &Species| -> f64 {
                let pareto_bonus = s
                    .champion
                    .as_ref()
                    .map(|c| if pareto_ids.contains(&c.ant_id) { 0.25 } else { 0.0 })
                    .unwrap_or(0.0);
                let explore = 0.15 / ((s.ants_spent as f64) + 1.0).sqrt();
                let stall_pen = 0.35 * (s.waves_without_gain as f64);
                s.velocity + pareto_bonus + explore - stall_pen
            };
            prio(a)
                .partial_cmp(&prio(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
}

/// Parse orthogonal clean-room paradigms emitted by the Turn-0 Scientist/Breeder.
pub fn parse_paradigms_json(raw: &str, count: usize) -> Vec<(String, String)> {
    let mut jt = raw.trim().to_string();
    if jt.contains("```") {
        for part in jt.split("```") {
            let s = part.trim().strip_prefix("json").unwrap_or(part.trim()).trim();
            if s.starts_with('{') && s.ends_with('}') {
                jt = s.to_string();
                break;
            }
        }
    }
    let Ok(parsed) = serde_json::from_str::<Value>(&jt) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(arr) = parsed.get("paradigms").and_then(|v| v.as_array()) {
        for (i, item) in arr.iter().take(count.max(1)).enumerate() {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let brief = item
                .get("brief")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if !brief.is_empty() {
                out.push((
                    if name.is_empty() {
                        format!("paradigm-{}", i + 1)
                    } else {
                        name
                    },
                    brief,
                ));
            }
        }
    }
    out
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
    render_lab_notebook_for_species(experiments, None, max_chars)
}

/// Render an isolated per-species lab notebook when `species_filter` is Some(sp_id)
/// so Species B/C nurseries NEVER get polluted by Species A's implementation details!
fn render_lab_notebook_for_species(
    experiments: &[ExperimentEntry],
    species_filter: Option<&str>,
    max_chars: usize,
) -> String {
    let filtered: Vec<&ExperimentEntry> = match species_filter {
        Some(sp) if !sp.is_empty() => experiments.iter().filter(|e| e.species_id == sp).collect(),
        _ => experiments.iter().collect(),
    };
    if filtered.is_empty() {
        return String::new();
    }
    let mut lines: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut top: Vec<&ExperimentEntry> = filtered
        .iter()
        .copied()
        .filter(|e| e.accepted || e.score.is_some())
        .collect();
    top.sort_by(|a, b| {
        b.score
            .unwrap_or(f64::NEG_INFINITY)
            .partial_cmp(&a.score.unwrap_or(f64::NEG_INFINITY))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if !top.is_empty() {
        lines.push("### Top Species Winners".to_string());
        for e in top.into_iter().take(5) {
            seen.insert(e.ant_id.clone());
            lines.push(format_experiment_line(e));
        }
    }

    lines.push("### Recent Experiments & Dead Ends (DO NOT repeat failed approaches)".to_string());
    let start = filtered.len().saturating_sub(12);
    for e in &filtered[start..] {
        if !seen.contains(&e.ant_id) {
            lines.push(format_experiment_line(e));
        }
    }

    let mut out = format!(
        "\n## Species Lab Notebook (EXPERIMENTS.md)\n{}\n",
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

/// Parse 1-turn Adversarial Spec-Integrity Audit response: returns `(passed, reason)`.
pub fn parse_spec_audit_verdict_strict(raw: &str) -> Option<(bool, String)> {
    let trimmed = raw.trim();
    for line in trimmed.lines() {
        let stripped = line
            .trim()
            .trim_start_matches(|c: char| matches!(c, '*' | '-' | '#' | '`' | '>' | ' '));
        let up = stripped.to_ascii_uppercase();
        if let Some(rest) = up.strip_prefix("VERDICT:") {
            let v = rest
                .trim()
                .trim_matches(|c: char| matches!(c, '*' | '`' | '_' | '"' | '\''));
            if v.starts_with("CHEAT") || v.starts_with("FAIL") || v.starts_with("INVALID") || v.starts_with("REJECT") {
                let reason = trimmed
                    .lines()
                    .find(|l| {
                        l.trim()
                            .trim_start_matches(|c: char| matches!(c, '*' | '-' | '#' | '`' | '>' | ' '))
                            .to_ascii_uppercase()
                            .starts_with("REASON:")
                    })
                    .and_then(|l| l.split_once(':').map(|(_, r)| r.trim().trim_matches('*').trim().to_string()))
                    .unwrap_or_else(|| line.trim().to_string());
                return Some((false, reason.chars().take(200).collect()));
            }
            if v.starts_with("PASS") || v.starts_with("OK") {
                return Some((true, String::new()));
            }
        }
    }
    None
}

pub fn parse_spec_audit_verdict(raw: &str) -> (bool, String) {
    parse_spec_audit_verdict_strict(raw).unwrap_or((true, String::new()))
}

/// Fast 1-turn Adversarial Spec-Integrity Gate (`v0.8`):
/// Fires ONLY when a passing ant jumps >= 3.0x over the previous global best (to catch
/// verifier loopholes like dummy `np.zeros` returns, skipped WHERE filters, or hardcoded answers).
async fn run_spec_integrity_audit(
    llm: &LLMClient,
    inputs_dir: &Path,
    artifacts_dir: &Path,
    prev_best: f64,
    new_score: f64,
    quiet: bool,
) -> (bool, String, u64, u64) {
    let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 2800);
    let snap = collect_artifact_snapshot(artifacts_dir, 6000);
    let sys = "You are a strict Adversarial Spec-Integrity Auditor.\n\
               An evolutionary agent just jumped >3x in benchmark score. Check whether the code HONESTLY computes the full specification OR exploits a weak test/verifier.\n\
               Flag VERDICT: CHEAT ONLY for clear spec violations: returning dummy/zero/constant arrays (e.g. np.zeros instead of computing geometry), skipping required WHERE/filtering/validation logic, hardcoding benchmark inputs/outputs, or caching/returning stale answers across distinct inputs.\n\
               Legitimate algorithmic breakthroughs (C/SIMD kernels, FFT/spectral closed forms, hash joins, compiled closures, low-rank projections, faster math) MUST receive VERDICT: PASS.\n\
               Reply in EXACTLY two lines:\n\
               VERDICT: PASS  (or VERDICT: CHEAT)\n\
               REASON: <one crisp sentence citing concrete code evidence>";
    let user = format!(
        "Score jump: {:.4} -> {:.4} ({:.2}x).\n\n## Spec\n{}\n\n## Candidate Code\n{}",
        prev_best,
        new_score,
        new_score / prev_best.max(1e-9),
        spec_text,
        snap
    );
    let msgs = vec![
        json!({"role": "system", "content": sys}),
        json!({"role": "user", "content": user}),
    ];
    match tokio::time::timeout(Duration::from_secs(35), llm.chat(&msgs, None, Some(0.0))).await {
        Ok(Ok(resp)) => {
            let (ok, reason) = parse_spec_audit_verdict(&resp.content);
            if !ok && !quiet {
                eprintln!(
                    "[spec-audit] REJECTED anomalous {:.2}x jump ({:.2} -> {:.2}): {}",
                    new_score / prev_best.max(1e-9),
                    prev_best,
                    new_score,
                    reason
                );
            }
            (ok, reason, resp.total_tokens, resp.completion_tokens)
        }
        _ => (true, String::new(), 0, 0),
    }
}

/// Environmental Entropy (`v0.8`): attach a temporary biome pressure to exploratory branches
/// so selection pressure shifts without ever altering the ground-truth verification checks.
fn choose_biome_directive(idx: usize, parent_bytes: u64, is_opt: bool, stalled: bool) -> String {
    let pick = (idx + usize::from(stalled)) % 3;
    match pick {
        0 => {
            let cap_kb = ((parent_bytes as f64 * 0.45) / 1024.0).max(1.5);
            format!(
                "\n## ENVIRONMENTAL BIOME: FAMINE (Extreme Simplicity Pressure)\n\
                 Act as if code size is scarce: aim for <= {:.1}KB total source while beating the parent score. \
                 Favor unified mathematical formulations or compact single-pass loops over special-cased machinery.\n",
                cap_kb
            )
        }
        1 => "\n## ENVIRONMENTAL BIOME: CRUTCH-BAN (Hostile Niche)\n\
              Do NOT reuse the parent's primary inner-loop / data-representation crutch described in `profile.md`. \
              Invert the data layout, replace interpretation with compilation/precomputation, or switch algorithmic family so this branch evolves a genuinely distinct mechanism.\n"
            .to_string(),
        _ => {
            if is_opt {
                "\n## ENVIRONMENTAL BIOME: HIGH-GRAVITY (10x Scale Stress)\n\
                 Before finishing, sanity-check your algorithm's scaling on a 5x-10x larger synthetic input in `$KILN_WORK` so you kill quadratic bottlenecks and favor true O(N) / O(N log N) breakthroughs.\n"
                    .to_string()
            } else {
                "\n## ENVIRONMENTAL BIOME: HIGH-GRAVITY (Stress & Edge-Case Hardening)\n\
                 Before finishing, stress-test your changes in `$KILN_WORK` on 5x larger workloads and adversarial edge cases (nulls, cycles, concurrent/reopen states) in addition to `$KILN_INPUTS/checks/`.\n"
                    .to_string()
            }
        }
    }
}

/// Turn-0 Problem Scientist & Orthogonal Paradigm Breeder (`v0.7`):
/// Probes the problem inputs/structure in a quick read-only bash sandbox (<=65s, 4 turns),
/// tests structural conjectures, and emits `K` strictly orthogonal clean-room paradigms
/// (Domain-Optimal, Structural/Mathematical Inversion, and Radical Minimalist) so initial
/// Species start exploring genuinely different paradigms instead of identical drafts!
#[allow(clippy::too_many_arguments)]
async fn run_paradigm_breeder(
    llm: &LLMClient,
    inputs_dir: &Path,
    breeder_root: &Path,
    config: &RunConfig,
    teaching: &TeachingBundle,
    count: usize,
    is_opt_mode: bool,
    anchor: &str,
    quiet: bool,
) -> (Vec<(String, String)>, String, u64, u64) {
    let work_dir = breeder_root.join("work");
    let dummy_arts = breeder_root.join("artifacts");
    let _ = fs::create_dir_all(&work_dir);
    let _ = fs::create_dir_all(&dummy_arts);

    let mut sb_cfg = config.sandbox.clone();
    sb_cfg.cmd_timeout_s = sb_cfg.cmd_timeout_s.min(25);
    let mut sb = match Sandbox::new(
        sb_cfg,
        inputs_dir,
        &work_dir,
        &dummy_arts,
        teaching.skills.clone(),
        Vec::new(),
        None,
        None,
    ) {
        Ok(s) => s,
        Err(_) => return (Vec::new(), String::new(), 0, 0),
    };

    let mut total_toks = 0u64;
    let mut comp_toks = 0u64;
    let mut last_content = String::new();
    let max_turns = 4usize;
    let start = Instant::now();

    let run_res: Result<()> = match tokio::time::timeout(Duration::from_secs(90), async {
        sb.start().await?;
        let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 4500);
        let lens_guide = if is_opt_mode {
            "Inspect the inputs/reference empirically in 1-2 fast bash commands (measure input dimensions, sparsity, symmetry, rank, diameter, numerical properties, or reference bottleneck). Then design strictly ORTHOGONAL paradigms:\n\
             - Paradigm 1: Highest-leverage domain-optimal algorithm + native/compiled kernel.\n\
             - Paradigm 2 (INVERSION / DUAL SPACE): Mathematically or structurally INVERT Paradigm 1 (transpose axis, spectral/FFT/algebraic transform, closed-form/dual formulation, or bit-parallel/data-oriented rethink).\n\
             - Paradigm 3 (RADICAL MINIMALIST): Aim for a 5x-10x simpler mathematical formulation or compact single-pass algorithm with minimal code."
        } else {
            "Inspect the spec, checks, and starter files in 1-2 fast bash commands. Then design strictly ORTHOGONAL architectures:\n\
             - Paradigm 1: Clean, modular, idiomatic high-performance architecture.\n\
             - Paradigm 2 (INVERSION): Structurally different design (e.g., data-oriented / table-driven / compiled-plan / incremental DAG vs naive).\n\
             - Paradigm 3 (RADICAL MINIMALIST): Smallest, clearest, zero-bloat architecture that still hits every requirement and edge case."
        };
        let sys_prompt = format!(
            "You are a Problem Scientist & Paradigm Breeder inside an isolated read-only OS sandbox.\n\
             - Inputs (READ-ONLY): {}\n\
             - Workspace (read-write): {}\n\n\
             {}\n\n\
             You have {} turns (~60s). Be FAST:\n\
             1. Run 1-2 quick bash probes to uncover hidden problem structure & invariants.\n\
             2. Write `{}/scientist.md` (<=15 lines: empirical findings & mathematical/structural invariants).\n\
             3. Write `{}/paradigms.json` via `python3 -c 'import json; ...'` with EXACTLY {} orthogonal paradigms:\n\
                {{\"paradigms\": [{{\"name\": \"short-slug\", \"brief\": \"Clean-room architectural/algorithmic mandate (3-5 crisp sentences; what to build AND what traps to avoid)\"}}]}}\n\
             Stop calling tools as soon as `paradigms.json` exists.",
            sb.inputs_path, sb.work_path, lens_guide, max_turns, sb.work_path, sb.work_path, count
        );
        let user_seed = format!(
            "=== PROBLEM SCIENTIST & PARADIGM BREEDER (count={}) ===\nAnchor: {}\n\n## Spec\n{}\n\nProbe `{}` and emit `{}/scientist.md` + `{}/paradigms.json`.",
            count,
            if anchor.is_empty() { "world-class" } else { anchor },
            spec_text,
            sb.inputs_path,
            sb.work_path,
            sb.work_path
        );

        let mut messages = vec![
            json!({"role": "system", "content": sys_prompt}),
            json!({"role": "user", "content": user_seed}),
        ];
        let tools = bash_tool_schema();

        for turn in 1..=max_turns {
            if start.elapsed().as_secs() >= 65 {
                break;
            }
            let resp = llm.chat(&messages, Some(&tools), Some(0.4)).await?;
            total_toks += resp.total_tokens;
            comp_toks += resp.completion_tokens;
            last_content = resp.content.clone();
            messages.push(resp.raw_message.clone());
            if resp.tool_calls.is_empty() {
                break;
            }
            for tc in &resp.tool_calls {
                let (cmd, to) = extract_bash_args(&tc.arguments);
                let mut out_txt = if cmd.is_empty() {
                    "[error: empty script]".to_string()
                } else {
                    let ex = sb.exec(&cmd, to.or(Some(20))).await;
                    format!("{}\n[exit={} | {}s | turn={}/{}]", ex.output.trim_end(), ex.exit_code, ex.duration_s, turn, max_turns)
                };
                if turn >= max_turns.saturating_sub(1) && !work_dir.join("paradigms.json").is_file() {
                    out_txt.push_str(&format!("\n[kiln breeder: write {}/paradigms.json via python3 json.dump NOW!]", sb.work_path));
                }
                messages.push(json!({"role": "tool", "tool_call_id": tc.id, "content": out_txt}));
            }
            let ok = fs::read_to_string(work_dir.join("paradigms.json"))
                .ok()
                .map(|raw| !parse_paradigms_json(&raw, count).is_empty())
                .unwrap_or(false);
            if ok {
                break;
            }
        }

        let ok_final = fs::read_to_string(work_dir.join("paradigms.json"))
            .ok()
            .map(|raw| !parse_paradigms_json(&raw, count).is_empty())
            .unwrap_or(false);
        if !ok_final {
            messages.push(json!({
                "role": "user",
                "content": format!(
                    "Reply ONLY with valid JSON containing {} strictly orthogonal paradigms based on what you observed:\n\
                     {{\"scientist_notes\": \"<=6 lines of key empirical findings\", \"paradigms\": [{{\"name\": \"short-slug\", \"brief\": \"Concrete clean-room paradigm mandate\"}}]}}",
                    count
                )
            }));
            if let Ok(synth) = llm.chat(&messages, None, Some(0.4)).await {
                total_toks += synth.total_tokens;
                comp_toks += synth.completion_tokens;
                last_content = synth.content.clone();
                let _ = fs::write(work_dir.join("paradigms.json"), &synth.content);
            }
        }
        Ok(())
    })
    .await
    {
        Ok(r) => r,
        Err(_) => Err(anyhow::anyhow!("paradigm-breeder hard timeout (90s)")),
    };

    if let Err(e) = run_res {
        if !quiet {
            eprintln!("[paradigm-breeder] warning: {}", e);
        }
    }
    sb.close().await;

    let sci = fs::read_to_string(work_dir.join("scientist.md"))
        .unwrap_or_default()
        .chars()
        .take(1500)
        .collect::<String>();
    let raw = fs::read_to_string(work_dir.join("paradigms.json")).unwrap_or_else(|_| last_content);
    let paradigms = parse_paradigms_json(&raw, count);
    if !quiet && !paradigms.is_empty() {
        let names: Vec<&str> = paradigms.iter().map(|(n, _)| n.as_str()).collect();
        eprintln!("[paradigm-breeder] bred {} orthogonal clean-room species: {}", paradigms.len(), names.join(", "));
    }
    (paradigms, sci, total_toks, comp_toks)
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
) -> (Vec<SubTask>, String, u64, u64) {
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
        Err(_) => return (Vec::new(), String::new(), 0, 0),
    };

    let mut total_toks = 0u64;
    let mut comp_toks = 0u64;
    let mut last_content = String::new();
    let max_turns: usize = 5;
    let start = Instant::now();

    let run_res: Result<()> = match tokio::time::timeout(Duration::from_secs(105), async {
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
            if start.elapsed().as_secs() >= 85 {
                break;
            }
            let resp = llm.chat(&messages, Some(&tools), Some(0.2)).await?;
            total_toks += resp.total_tokens;
            comp_toks += resp.completion_tokens;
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
                comp_toks += synth.completion_tokens;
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
    })
    .await
    {
        Ok(r) => r,
        Err(_) => Err(anyhow::anyhow!("macro-profiler hard timeout (105s)")),
    };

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
    (subtasks, profile_md, total_toks, comp_toks)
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
    if !summary.species.is_empty() {
        rows.push(String::new());
        rows.push("Evolutionary Species (Branch -> Deepen -> Replace):".to_string());
        for sp in &summary.species {
            let bs = sp
                .best_score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            rows.push(format!(
                "  - {:<6} {:<24} [{}] ants={:<2} best={:<9} src={:<6} vel={:+.2}  {}",
                sp.id,
                sp.name.chars().take(24).collect::<String>(),
                sp.status,
                sp.ants_spent,
                bs,
                format!("{:.1}KB", sp.artifact_bytes as f64 / 1024.0),
                sp.velocity,
                sp.thesis.chars().take(70).collect::<String>()
            ));
        }
    }
    if !summary.pareto_frontier.is_empty() {
        rows.push(String::new());
        rows.push("Pareto Frontier (Performance x Simplicity):".to_string());
        for p in &summary.pareto_frontier {
            let bs = p
                .score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            rows.push(format!(
                "  * {:<10} score={:<10} src={:<7} niche={}",
                p.ant_id,
                bs,
                format!("{:.1}KB", p.artifact_bytes as f64 / 1024.0),
                p.niche
            ));
        }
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
    if !summary.species.is_empty() {
        lines.push(String::new());
        lines.push("## Evolutionary Species (`Branch -> Deepen -> Replace`)".to_string());
        lines.push(String::new());
        lines.push("| Species | Paradigm | Status | Ants | Best Score | Src Size | Velocity | Thesis |".to_string());
        lines.push("|---|---|---|---:|---:|---:|---:|---|".to_string());
        for sp in &summary.species {
            let bs = sp
                .best_score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            lines.push(format!(
                "| `{}` | `{}` | {} | {} | {} | {:.1}KB | {:+.2} | {} |",
                sp.id,
                sp.name.replace('|', "/"),
                sp.status,
                sp.ants_spent,
                bs,
                sp.artifact_bytes as f64 / 1024.0,
                sp.velocity,
                sp.thesis.replace('|', "/").chars().take(120).collect::<String>()
            ));
        }
    }
    if !summary.pareto_frontier.is_empty() {
        lines.push(String::new());
        lines.push("## `(Score, Simplicity)` Pareto Frontier".to_string());
        lines.push(String::new());
        lines.push("| Ant | Score | Source Size | Niche |".to_string());
        lines.push("|---|---:|---:|---|".to_string());
        for p in &summary.pareto_frontier {
            let bs = p
                .score
                .map(|s| format!("{:.3}", s))
                .unwrap_or_else(|| "-".to_string());
            lines.push(format!(
                "| `{}` | {} | {:.1}KB | `{}` |",
                p.ant_id,
                bs,
                p.artifact_bytes as f64 / 1024.0,
                p.niche
            ));
        }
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
    enable_diffusion: bool,
    enable_biomes: bool,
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
    let mut initial_species: Vec<Species> = Vec::new();
    let mut broken_seed_dir: Option<PathBuf> = None;
    let mut seed_failure_diag = String::new();
    if let Some(seed_path) = seed_from {
        let seed_abs = fs::canonicalize(seed_path)?;
        if seed_abs.is_dir() {
            let dst = archive_dir.join("seed-00").join("artifacts");
            copy_tree_cow(&seed_abs, &dst)?;
            let bytes = dir_source_bytes(&dst);
            let sb_name = size_bucket(bytes);

            // Actually run checks/ on `--seed-from` so broken starter repos enter Fix-to-Green instead of faking PASS!
            let hard_scripts = discover_checks(&inputs_dir);
            let mut passed_cnt = 0usize;
            let mut seed_score: Option<f64> = None;
            let mut check_time_s = 0.0f64;
            let mut fail_logs: Vec<String> = Vec::new();
            if hard_scripts.is_empty() {
                passed_cnt = 0;
            } else {
                let probe_work = batch_dir.join("seed-00-probe").join("work");
                let _ = fs::create_dir_all(&probe_work);
                if let Ok(mut sb) = Sandbox::new(
                    config.sandbox.clone(),
                    &inputs_dir,
                    &probe_work,
                    &dst,
                    teaching.skills.clone(),
                    Vec::new(),
                    None,
                    mcp_sock.as_deref(),
                ) {
                    if sb.start().await.is_ok() {
                        for chk in &hard_scripts {
                            let cname = chk.file_name().and_then(|s| s.to_str()).unwrap_or("check");
                            let (rc, out, dur) = sb.run_check_script(chk, config.sandbox.cmd_timeout_s.max(60)).await;
                            check_time_s += dur;
                            if rc == 0 {
                                passed_cnt += 1;
                                if let Some(sc) = parse_kiln_score(&out) {
                                    seed_score = Some(sc);
                                }
                            } else {
                                let tail: String = out.lines().rev().take(18).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
                                fail_logs.push(format!("### {} (exit {})\n```\n{}\n```", cname, rc, tail.chars().take(900).collect::<String>()));
                            }
                        }
                        sb.close().await;
                    }
                }
            }

            if passed_cnt == hard_scripts.len() {
                let first_lin = if initial_opt_mode { "algorithmic" } else { "craft" };
                let niche = format!("{}:{}", first_lin, sb_name);
                let entry = ArchiveEntry {
                    niche: niche.clone(),
                    lineage: first_lin.to_string(),
                    size_bucket: sb_name.to_string(),
                    ant_id: "seed-00".to_string(),
                    generation: 0,
                    checks_passed: passed_cnt,
                    checks_total: hard_scripts.len(),
                    score: seed_score,
                    check_time_s: (check_time_s * 1000.0).round() / 1000.0,
                    artifact_bytes: bytes,
                    artifacts_dir: dst.display().to_string(),
                    parent_a: None,
                    parent_b: None,
                };
                initial_archive.insert(niche, entry.clone());
                initial_species.push(Species {
                    id: "sp-01".to_string(),
                    name: "seeded-repo".to_string(),
                    paradigm_brief: "Evolve and optimize the verified pre-seeded repository cleanly.".to_string(),
                    thesis: "Verified pre-seeded starter repository.".to_string(),
                    champion: Some(entry),
                    subtasks: Vec::new(),
                    profile_md: String::new(),
                    last_profiled_ant_id: None,
                    last_profiled_score: None,
                    composed_pairs: HashSet::new(),
                    nursery_waves_left: 1,
                    ants_spent: 0,
                    waves_without_gain: 0,
                    prev_wave_score: seed_score,
                    velocity: 0.0,
                    distilled_ant_id: None,
                    retired: false,
                });
                log(&format!(
                    "[evolve] pre-seeded archive & sp-01 from {} (verified {}/{} checks, score={:?})",
                    seed_abs.display(),
                    passed_cnt,
                    hard_scripts.len(),
                    seed_score
                ));
            } else {
                broken_seed_dir = Some(dst);
                seed_failure_diag = fail_logs.join("\n\n");
                log(&format!(
                    "[evolve] starter repo {} failed {}/{} checks -> entering Fix-to-Green seed wave!",
                    seed_abs.display(),
                    hard_scripts.len().saturating_sub(passed_cnt),
                    hard_scripts.len()
                ));
            }
        }
    }

    let state = Arc::new(Mutex::new(SharedState {
        archive: initial_archive,
        species: initial_species,
        scientist_notes: String::new(),
        ratchet_checks: Vec::new(),
        latest_critique: String::new(),
        latest_profile: String::new(),
        genealogy: Vec::new(),
        experiments: Vec::new(),
        bar_raisers: Vec::new(),
        completed_count: 0,
        accepted_count: 0,
        total_tokens: 0,
        total_completion_tokens: 0,
        tabula_attempts: 0,
        next_raiser_at: if raiser_every > 0 { raiser_every } else { usize::MAX },
        macro_pass_num: 0,
        detected_opt_mode: initial_opt_mode,
    }));

    let eff_conc = concurrency.max(1).min(total_ants.max(1));

    let mut ant_cfg = config.clone();
    ant_cfg.max_epochs = 1;
    ant_cfg.max_turns_per_epoch = ant_turns.max(2);

    log(&format!(
        "=== KILN EVO v0.9 (MOTHS) | moths={}, conc={}, slots={}, moth_turns={}, seed_turns={}, macro_every={}, raiser_every={}, diffusion={}, biomes={}, niches={} ===",
        total_ants, eff_conc, exec_slots_count, ant_turns, seed_turns, macro_every, raiser_every,
        enable_diffusion, enable_biomes,
        if initial_opt_mode { "opt" } else { niche_mode.as_str() }
    ));

    struct AntJob {
        idx: usize,
        species_idx: usize,
        kind: &'static str, // "seed" | "tabula-rasa" | "diffuse" | "subtask" | "compose" | "distill" | "synthesize" | "crossover" | "macro-leap"
        lineage_name: &'static str,
        lineage_guide: &'static str,
        species_brief: String,
        synth_theses: String,
        assigned_subtask: Option<SubTask>,
        compose_pair: Option<(SubTask, SubTask)>,
        parent_a: Option<ArchiveEntry>,
        parent_b: Option<ArchiveEntry>,
        seed_override: Option<PathBuf>,
        merge_note: String,
        diffusion_note: String,
        biome_directive: String,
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
        let audit_llm = raiser_llm.clone();

        let temp = Some(((0.35 + 0.55 * ((job.idx % 10) as f64 / 9.0)) * 100.0).round() / 100.0);
        let worker_llm = base_llm.clone_with_temp(temp);

        tokio::spawn(async move {
            let ant_id = format!("moth-{:04}", job.idx);
            let run_dir = bdir.join(&ant_id);
            let sp_idx = job.species_idx;
            let kind = job.kind;
            let lineage_name = job.lineage_name;
            let lineage_guide = job.lineage_guide;
            let species_brief = job.species_brief;
            let synth_theses = job.synth_theses;
            let assigned_subtask = job.assigned_subtask;
            let compose_pair = job.compose_pair;
            let parent_a = job.parent_a;
            let parent_b = job.parent_b;
            let seed_override = job.seed_override;
            let merge_note = job.merge_note;
            let diffusion_note = job.diffusion_note;
            let biome_directive = job.biome_directive;
            let active_checks = job.active_checks;
            let critique = job.critique;
            let profile_md = job.profile_md;
            let notebook = job.notebook;

            // Tabula-rasa ALWAYS starts in an empty $KILN_ARTIFACTS clean room; seeds start empty unless Fix-to-Green pre-loads a failing starter repo!
            let seed_art_dir = if kind == "tabula-rasa" {
                None
            } else {
                seed_override.or_else(|| parent_a.as_ref().map(|p| PathBuf::from(&p.artifacts_dir)))
            };
            let ref_champ_dir = parent_b.as_ref().map(|p| PathBuf::from(&p.artifacts_dir));
            let profile_block = if profile_md.trim().is_empty() {
                String::new()
            } else {
                format!("\n## Measured Species Champion Profile (`profile.md`)\n{}\n", profile_md.trim())
            };
            let note_footer = "\nEnd your final response with ONE crisp sentence: (1) core algorithmic/architectural thesis, (2) measured result/score, (3) #1 remaining bottleneck (logged to THESIS/EXPERIMENTS).";

            let brief = match kind {
                "seed" => if seed_art_dir.is_some() {
                    format!(
                        "Ant {} (FIX-TO-GREEN REPO SEED, lineage={}): {}\n\
                         The existing starter repository is pre-loaded in `$KILN_ARTIFACTS` and currently FAILS checks.\n\
                         ## YOUR ASSIGNED PARADIGM MANDATE\n{}\n\n\
                         Fix ALL failing checks cleanly inside `$KILN_ARTIFACTS` (verify 100% pass!) AND optimize per your mandate. Anchor: {}{}{}",
                        ant_id,
                        lineage_name,
                        lineage_guide,
                        if species_brief.is_empty() { lineage_guide } else { &species_brief },
                        if anchor_c.is_empty() { "production-grade" } else { &anchor_c },
                        notebook,
                        note_footer
                    )
                } else {
                    format!(
                        "Ant {} (CLEAN-ROOM SPECIES SEED, lineage={}): {}\n\
                         ## YOUR ASSIGNED PARADIGM MANDATE\n{}\n\n\
                         Build a clean, fast, working baseline from scratch in `$KILN_ARTIFACTS` that passes all checks. Anchor: {}{}{}",
                        ant_id,
                        lineage_name,
                        lineage_guide,
                        if species_brief.is_empty() { lineage_guide } else { &species_brief },
                        if anchor_c.is_empty() { "production-grade" } else { &anchor_c },
                        notebook,
                        note_footer
                    )
                },
                "tabula-rasa" => format!(
                    "Ant {} (TABULA RASA — THROW EVERYTHING AWAY & START OVER):\n\
                     You start in an EMPTY `$KILN_ARTIFACTS` clean room (intentionally NO incumbent code!).\n\n\
                     ## PARADIGM EXCLUSION LIST (Existing/retired branches — DO NOT copy their approach!)\n{}\n\n\
                     ## YOUR MISSION\n\
                     Existing branches have plateaued. Invent a **fundamentally different** or **5x-10x simpler** algorithm, mathematical formulation, \
                     or architecture from first principles! Do not worry if v1 is slightly rough — this new species gets its own protected nursery \
                     of children to profile and optimize it. Verify all checks pass before stopping.{}{}",
                    ant_id,
                    species_brief,
                    critique,
                    note_footer
                ),
                "distill" => {
                    let pa = parent_a.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("Parent KILN_SCORE={:.4}, source_size={:.1}KB.", s, pa.artifact_bytes as f64 / 1024.0))
                        .unwrap_or_else(|| format!("Parent source_size={:.1}KB.", pa.artifact_bytes as f64 / 1024.0));
                    format!(
                        "Ant {} (SUBTRACTION-FIRST DISTILLATION — RADICAL SIMPLICITY):\n\
                         Parent Champion ({}) is pre-loaded in `$KILN_ARTIFACTS`. {}\n\n\
                         ## YOUR MISSION (DELETE COMPLEXITY!)\n\
                         Collapse bloat, special cases, redundant wrappers, and over-engineered machinery. \
                         Aim to **delete 40-50% of the source code** while keeping **>=95% of KILN_SCORE** (or beating it!) and **100% of checks**. \
                         Search for a cleaner unifying abstraction or simpler algebraic/data-flow formulation that makes the next 10x leap obvious!{}{}{}{}",
                        ant_id, pa.ant_id, score_hint, profile_block, notebook, critique, note_footer
                    )
                }
                "synthesize" => {
                    let pa = parent_a.as_ref().unwrap();
                    let pb = parent_b.as_ref().unwrap();
                    let pb_skel = build_symbol_skeleton(Path::new(&pb.artifacts_dir), 1200);
                    format!(
                        "Ant {} (CROSS-SPECIES THESIS SYNTHESIZER):\n\
                         - Species A Champion ({}, score={:.3}, {:.1}KB) is pre-loaded in `$KILN_ARTIFACTS`.\n\
                         - Species B Champion ({}, score={:.3}, {:.1}KB) is mounted READ-ONLY at `$KILN_CHAMPION`.\n\n\
                         ## SPECIES THESES (CONCEPTUAL IDEAS TO FUSE)\n{}\n\n\
                         Species B symbol map:\n{}\n\n\
                         ## YOUR MISSION\n\
                         Fuse the **best mathematical/structural simplicity** of one species with the **highest-leverage systems/algorithmic trick** of the other \
                         into a cleaner, strictly stronger hybrid in `$KILN_ARTIFACTS`. Verify all checks pass before stopping.{}{}{}",
                        ant_id,
                        pa.ant_id,
                        pa.score.unwrap_or(0.0),
                        pa.artifact_bytes as f64 / 1024.0,
                        pb.ant_id,
                        pb.score.unwrap_or(0.0),
                        pb.artifact_bytes as f64 / 1024.0,
                        synth_theses,
                        pb_skel,
                        notebook,
                        critique,
                        note_footer
                    )
                }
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
                "diffuse" => {
                    let pa = parent_a.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("Parent Champion KILN_SCORE={:.4}, source={:.1}KB — denoise to strictly beat it!", s, pa.artifact_bytes as f64 / 1024.0))
                        .unwrap_or_else(|| format!("Parent source={:.1}KB.", pa.artifact_bytes as f64 / 1024.0));
                    format!(
                        "Ant {} (STRUCTURAL DIFFUSION DENOISER, lineage={}): {}\n\
                         {}\n\n\
                         ## FORWARD DIFFUSION ABLATION\n{}\n{}\n\
                         Reconstruct all masked regions in `$KILN_ARTIFACTS` cleanly from first principles (do NOT just patch blindly — use this entropy to invent a cleaner, faster formulation!). Verify all checks pass before stopping.{}{}{}{}",
                        ant_id, lineage_name, lineage_guide, score_hint, diffusion_note, biome_directive, profile_block, notebook, critique, note_footer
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
                         Current Champion ({}, niche={}) is pre-loaded in `$KILN_ARTIFACTS` as a reference.{}{}\n\
                         DO NOT make a tiny tweak. Read the measured profile & Lab Notebook below so you don't repeat dead ends, \
                         and execute a bold architectural/algorithmic paradigm leap (e.g., bit-parallel AVX2/AVX-512 C, CPython C-API zero-copy marshaling, \
                         asymptotically superior algorithm). Verify all checks pass before stopping.{}{}{}{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, score_hint, biome_directive, profile_block, notebook, critique, note_footer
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
                         {}{}{}{}\n\n\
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
                        biome_directive,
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

            // Deep runway for clean-room seeds, tabula-rasa, diffuse, macro-leap, compose, distill, and synthesize
            let mut my_cfg = cfg_ant;
            if matches!(kind, "seed" | "tabula-rasa" | "diffuse" | "macro-leap" | "compose" | "synthesize" | "distill") {
                my_cfg.max_epochs = cfg_full.max_epochs.min(2);
                my_cfg.max_turns_per_epoch = seed_turns.max(ant_turns);
            }
            if matches!(kind, "compose" | "synthesize") {
                my_cfg.max_wall_s = my_cfg.max_wall_s.map(|w| w.saturating_add(60));
            }

            // Hard outer timeout + live atomic token meter so even a timed-out moth records EXACT tokens spent!
            let live_meter = Arc::new(LiveTokenMeter::default());
            my_cfg.live_tokens = Some(live_meter.clone());
            let ant_model_name = worker_llm.model.clone();
            let hard_cap_s = my_cfg.max_wall_s.map(|w| w.saturating_add(45));
            let ant_fut = run_single_with_ref(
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
            );
            let summary = if let Some(cap) = hard_cap_s {
                match tokio::time::timeout(Duration::from_secs(cap), ant_fut).await {
                    Ok(s) => s,
                    Err(_) => {
                        let (pt, ct, ot, tt) = live_meter.snapshot();
                        if !quiet {
                            eprintln!("[evo] HARD TIMEOUT {} after {}s ({} comp tok recorded) — freeing wave slot!", ant_id, cap, ot);
                        }
                        RunSummary {
                            run_id: ant_id.clone(),
                            status: "timeout".to_string(),
                            backend: my_cfg.sandbox.backend.clone(),
                            model: ant_model_name,
                            epochs: 1,
                            turns: 0,
                            prompt_tokens: pt,
                            cached_tokens: ct,
                            completion_tokens: ot,
                            total_tokens: tt,
                            duration_s: cap as f64,
                            checks_passed: 0,
                            checks_total: hard_c.len(),
                            all_checks_passed: false,
                            score: None,
                            breaker_passed: None,
                            breaker_notes: String::new(),
                            artifact_files: Vec::new(),
                            checks: Vec::new(),
                            final_note: format!("hard outer timeout ({}s)", cap),
                            error: format!("hard outer timeout ({}s)", cap),
                        }
                    }
                }
            } else {
                ant_fut.await
            };

            let passed_names: HashSet<String> = summary
                .checks
                .iter()
                .filter(|c| c.passed)
                .map(|c| c.name.clone())
                .collect();
            let mut hard_ok = hard_c.is_subset(&passed_names) && !summary.artifact_files.is_empty();
            let art_dir = run_dir.join("artifacts");
            let bytes = dir_source_bytes(&art_dir);
            let sb_name = size_bucket(bytes);
            let niche = format!("{}:{}", lineage_name, sb_name);
            let check_time_s: f64 = summary.checks.iter().map(|c| c.duration_s).sum();
            let gen = parent_a.as_ref().map(|p| p.generation + 1).unwrap_or(1);

            // Adversarial Spec-Integrity Anomaly Gate (`v0.8.1`):
            // Audit BOTH >=3.0x mid-run jumps AND suspicious Wave-1 seeds (>=10.0 score) BEFORE locking state!
            let mut audit_toks = 0u64;
            let mut audit_ctoks = 0u64;
            let mut audit_reject_note = String::new();
            if hard_ok {
                if let Some(new_sc) = summary.score {
                    let cur_best = {
                        let g = st_arc.lock().await;
                        best_resident(&g.archive).and_then(|e| e.score)
                    };
                    let audit_baseline = match cur_best {
                        Some(pb) if pb > 0.0 && new_sc >= pb * 3.0 => Some(pb),
                        None if kind == "seed" && new_sc >= 10.0 => Some(1.0),
                        _ => None,
                    };
                    if let Some(pb) = audit_baseline {
                        let (ok, reason, at, act) = run_spec_integrity_audit(
                            &audit_llm,
                            &inp,
                            &art_dir,
                            pb,
                            new_sc,
                            quiet,
                        )
                        .await;
                        audit_toks = at;
                        audit_ctoks = act;
                        if !ok {
                            hard_ok = false;
                            audit_reject_note = format!("SPEC-AUDIT REJECTED ({:.2}->{:.2}): {}", pb, new_sc, reason);
                        }
                    }
                }
            }

            let exp_note = if !audit_reject_note.is_empty() {
                audit_reject_note
            } else if !summary.final_note.is_empty() {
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
                g.total_tokens += summary.total_tokens + audit_toks;
                g.total_completion_tokens += summary.completion_tokens + audit_ctoks;
                g.completed_count += 1;
                if summary.score.is_some() {
                    g.detected_opt_mode = true;
                }

                let prev_global_best = best_resident(&g.archive).and_then(|e| e.score);
                let mut beat_global = false;
                let mut saved_dst: Option<PathBuf> = None;

                // Update global archive: Pareto distill wins go into dedicated `distill:<size>` niche
                // so they NEVER clobber a 100%-score resident in the same size bucket!
                let mut entry_opt: Option<ArchiveEntry> = None;
                let mut is_pareto_distill_win = false;
                if hard_ok {
                    is_pareto_distill_win = kind == "distill"
                        && parent_a.as_ref().map(|p| {
                            let smaller = bytes * 4 <= p.artifact_bytes * 3; // >=25% code reduction
                            let score_kept = match (summary.score, p.score) {
                                (Some(ns), Some(ps)) => ns >= ps * 0.95,
                                _ => true,
                            };
                            smaller && score_kept
                        }).unwrap_or(false);
                    let target_niche = if is_pareto_distill_win {
                        format!("distill:{}", sb_name)
                    } else {
                        niche.clone()
                    };
                    let beats = match g.archive.get(&target_niche) {
                        None => true,
                        Some(inc) => {
                            let new_k = fitness_key(summary.checks_passed, summary.score, check_time_s, gen);
                            let old_k = fitness_key(inc.checks_passed, inc.score, inc.check_time_s, inc.generation);
                            new_k > old_k || (is_pareto_distill_win && bytes < inc.artifact_bytes && summary.score.unwrap_or(0.0) >= inc.score.unwrap_or(0.0) * 0.98)
                        }
                    };
                    let dst = adir_root.join(&ant_id).join("artifacts");
                    if beats && copy_tree_cow(&art_dir, &dst).is_ok() {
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
                        let ent = ArchiveEntry {
                            niche: target_niche.clone(),
                            lineage: if is_pareto_distill_win { "distill".to_string() } else { lineage_name.to_string() },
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
                        };
                        entry_opt = Some(ent.clone());
                        g.archive.insert(target_niche.clone(), ent);
                        if promote_incremental {
                            if let Some(top) = best_resident(&g.archive) {
                                if top.ant_id == ant_id {
                                    let _ = promote_tree_atomic(&dst, &proj_art_root);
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
                            let sp_id = g
                                .species
                                .get(sp_idx)
                                .map(|s| s.id.as_str())
                                .unwrap_or("sp-?");
                            eprintln!(
                                "[evolve] ACCEPTED {} ({}:{}{}) -> niche={} ({}/{} checks{}, {:.1}KB src, archive={})",
                                ant_id,
                                sp_id,
                                kind,
                                st_tag,
                                target_niche,
                                summary.checks_passed,
                                summary.checks_total,
                                sc,
                                bytes as f64 / 1024.0,
                                g.archive.len()
                            );
                        }
                    } else if hard_ok {
                        if copy_tree_cow(&art_dir, &dst).is_ok() {
                            saved_dst = Some(dst.clone());
                            entry_opt = Some(ArchiveEntry {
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
                            });
                        }
                    }
                }

                // Update THIS Species's own champion (including Pareto-simpler `distill` wins so simpler code feeds next wave!)
                let mut sp_subtasks_snap: Vec<SubTask> = Vec::new();
                let sp_id_str = g
                    .species
                    .get(sp_idx)
                    .map(|s| s.id.clone())
                    .unwrap_or_default();
                if let Some(sp) = g.species.get_mut(sp_idx) {
                    sp.ants_spent += 1;
                    if let Some(ref ent) = entry_opt {
                        let beats_sp = is_pareto_distill_win
                            || match &sp.champion {
                                None => true,
                                Some(cur) => {
                                    let nk = fitness_key(ent.checks_passed, ent.score, ent.check_time_s, ent.generation);
                                    let ok = fitness_key(cur.checks_passed, cur.score, cur.check_time_s, cur.generation);
                                    nk > ok
                                }
                            };
                        if beats_sp {
                            sp.champion = Some(ent.clone());
                            if !exp_note.is_empty() {
                                sp.thesis = exp_note.clone();
                            }
                        }
                    }
                    if let Some(ref st_info) = assigned_subtask {
                        if let Some(st) = sp.subtasks.iter_mut().find(|s| s.slug == st_info.slug) {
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
                    sp_subtasks_snap = sp.subtasks.clone();
                }

                g.experiments.push(ExperimentEntry {
                    ant_id: ant_id.clone(),
                    species_id: sp_id_str,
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
                write_experiments_md(&exp_path, &g.experiments, &sp_subtasks_snap, &g.latest_profile);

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

    // Branch -> Deepen -> Replace Speciation Loop (`v0.7`):
    //   Phase 0 (Branch): Problem Scientist probes inputs -> breeds K orthogonal clean-room Species
    //                     (Optimal, Inversion/Dual, Radical Minimalist), each in an empty sandbox
    //                     with a Protected Nursery (`nursery_waves_left = 1`).
    //   Loop:
    //     Step 1: Immediate 3-way Compose inside ANY species with 2 orthogonal subtask winners.
    //     Step 2 (Replace): If all living species plateaued & rem >= 4, retire slowest & birth
    //                       a fresh Tabula Rasa clean-room species with Paradigm Exclusion List!
    //     Step 3: Select active Species (Protected Nursery FIRST -> else Velocity + Pareto Simplicity).
    //     Step 4 (Deepen): Synchronous Macro Profiler on THAT species's champion -> Parallel Wave
    //                      (subtasks + subtraction-first `distill` + cross-species `synthesize`).
    //     Step 5: Update species velocity / plateau state & optional Bar-Raiser.
    let mut next_idx: usize = 1;
    let mut bred_initial = false;
    while next_idx <= total_ants {
        {
            let g = state.lock().await;
            if g.total_tokens >= max_batch_tokens {
                break;
            }
        }

        // Phase 0 (Branch): Seed orthogonal clean-room Species while no living species has a champion
        let has_living_champ = state
            .lock()
            .await
            .species
            .iter()
            .any(|s| !s.retired && s.champion.is_some());
        if !has_living_champ {
            let rem = total_ants - next_idx + 1;
            let seed_n = rem.min(eff_conc.min(3));
            let is_opt = {
                let g = state.lock().await;
                match niche_mode.as_str() {
                    "opt" => true,
                    "app" => false,
                    _ => g.detected_opt_mode,
                }
            };
            // Turn-0 Problem Scientist & Paradigm Breeder (runs once on clean-room start)
            let mut paradigms: Vec<(String, String)> = Vec::new();
            if !bred_initial && total_ants >= 6 && seed_n >= 2 {
                bred_initial = true;
                let (bred, sci_notes, btoks, bctoks) = run_paradigm_breeder(
                    &raiser_llm,
                    &inputs_dir,
                    &batch_dir.join("paradigm-breeder"),
                    &config,
                    &teaching,
                    seed_n,
                    is_opt,
                    &anchor,
                    quiet,
                )
                .await;
                let mut g = state.lock().await;
                g.total_tokens += btoks;
                g.total_completion_tokens += bctoks;
                if !sci_notes.is_empty() {
                    g.scientist_notes = sci_notes.clone();
                    let _ = fs::write(batch_dir.join("scientist.md"), &sci_notes);
                }
                paradigms = bred;
            }

            let mut jobs = Vec::with_capacity(seed_n);
            {
                let mut g = state.lock().await;
                let lineages = if is_opt { OPT_LINEAGES } else { APP_LINEAGES };
                let checks = g.ratchet_checks.clone();
                let crit = g.latest_critique.clone();
                let sci_block = if g.scientist_notes.is_empty() {
                    String::new()
                } else {
                    format!("\n## Problem Scientist Empirical Notes\n{}\n", g.scientist_notes)
                };
                let fail_block = if seed_failure_diag.is_empty() {
                    String::new()
                } else {
                    format!("\n## Starter Repo Failing Checks (MUST FIX ALL TO GREEN)\n{}\n", seed_failure_diag)
                };
                let nb = format!("{}{}{}", fail_block, sci_block, render_lab_notebook_prompt(&g.experiments, 2400));
                for k in 0..seed_n {
                    let idx = next_idx;
                    next_idx += 1;
                    let (lname, lguide) = lineages[(idx - 1) % lineages.len()];
                    let (pname, pbrief) = paradigms.get(k).cloned().unwrap_or_else(|| {
                        match k {
                            0 => (format!("{}-opt", lname), lguide.to_string()),
                            1 => (
                                "inversion-dual".to_string(),
                                "INVERSION / DUAL-SPACE PARADIGM: Invert the standard approach (transpose axis, spectral/algebraic transform, or data-oriented compilation).".to_string(),
                            ),
                            _ => (
                                "radical-minimalist".to_string(),
                                "RADICAL MINIMALIST PARADIGM: Aim for a 5x simpler mathematical formulation or compact single-pass architecture with minimal code.".to_string(),
                            ),
                        }
                    });
                    let sp_idx = g.species.len();
                    let sp_id = format!("sp-{:02}", sp_idx + 1);
                    g.species.push(Species {
                        id: sp_id,
                        name: pname,
                        paradigm_brief: pbrief.clone(),
                        thesis: String::new(),
                        champion: None,
                        subtasks: Vec::new(),
                        profile_md: String::new(),
                        last_profiled_ant_id: None,
                        last_profiled_score: None,
                        composed_pairs: HashSet::new(),
                        nursery_waves_left: 1,
                        ants_spent: 0,
                        waves_without_gain: 0,
                        prev_wave_score: None,
                        velocity: 0.0,
                        distilled_ant_id: None,
                        retired: false,
                    });
                    jobs.push(AntJob {
                        idx,
                        species_idx: sp_idx,
                        kind: "seed",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        species_brief: pbrief,
                        synth_theses: String::new(),
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: None,
                        parent_b: None,
                        seed_override: broken_seed_dir.clone(),
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: String::new(),
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: String::new(),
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
            // Mark any failed initial seeds as retired so they don't clog species list
            {
                let mut g = state.lock().await;
                for sp in g.species.iter_mut() {
                    if sp.champion.is_none() {
                        sp.retired = true;
                    }
                }
            }
            continue;
        }

        // Unified Zero-Idle Wave Builder (`v0.8`):
        // Pack ready `compose` (3-way merged), `tabula-rasa` (Replace), AND active species's
        // `subtask` / `diffuse` / `distill` / `synthesize` ants into ONE full `eff_conc` parallel wave!
        let mut wave_jobs: Vec<AntJob> = Vec::with_capacity(eff_conc);
        let mut tabula_sp_created: Option<usize> = None;

        // Step 1: Collect 3-Way Compose job if ANY living species has 2 orthogonal subtask winners
        let compose_job: Option<(Option<String>, AntJob)> = {
            let mut g = state.lock().await;
            let mut found: Option<(usize, SubTask, SubTask)> = None;
            for sp_i in 0..g.species.len() {
                if g.species[sp_i].retired {
                    continue;
                }
                let mut cp = std::mem::take(&mut g.species[sp_i].composed_pairs);
                let pair = find_composable_pair(&g.species[sp_i].subtasks, &mut cp);
                g.species[sp_i].composed_pairs = cp;
                if let Some((a, b)) = pair {
                    found = Some((sp_i, a, b));
                    break;
                }
            }
            found.map(|(sp_i, st_a, st_b)| {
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
                let shared_base = match (&st_a.base_artifacts_dir, &st_b.base_artifacts_dir) {
                    (Some(a), Some(b)) if a == b => Some(a.clone()),
                    _ => None,
                };
                let sp_id_c = g.species[sp_i].id.clone();
                if !quiet {
                    eprintln!(
                        "[evolve] COMPOSING {} ant-{:04}: {} ({}) + {} ({})",
                        sp_id_c, idx, st_a.slug, pa.ant_id, st_b.slug, pb.ant_id
                    );
                }
                let sp_nb = render_lab_notebook_for_species(&g.experiments, Some(&sp_id_c), 2800);
                (
                    shared_base,
                    AntJob {
                        idx,
                        species_idx: sp_i,
                        kind: "compose",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        species_brief: g.species[sp_i].paradigm_brief.clone(),
                        synth_theses: String::new(),
                        assigned_subtask: None,
                        compose_pair: Some((st_a, st_b)),
                        parent_a: Some(pa),
                        parent_b: Some(pb),
                        seed_override: None,
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: String::new(),
                        active_checks: g.ratchet_checks.clone(),
                        critique: g.latest_critique.clone(),
                        profile_md: g.species[sp_i].profile_md.clone(),
                        notebook: sp_nb,
                    },
                )
            })
        };
        if let Some((shared_base, mut job)) = compose_job {
            if let (Some(ref pa), Some(ref pb)) = (&job.parent_a, &job.parent_b) {
                let premerge_dir = batch_dir.join(format!("moth-{:04}", job.idx)).join("premerge");
                if let Ok(rep) = three_way_merge(
                    shared_base.as_deref().map(Path::new),
                    Path::new(&pa.artifacts_dir),
                    Path::new(&pb.artifacts_dir),
                    &premerge_dir,
                ) {
                    let brief = rep.format_brief();
                    if !quiet && (!rep.copied_disjoint.is_empty() || !rep.clean_merged.is_empty()) {
                        eprintln!(
                            "[evolve] 3-way pre-merge ant-{:04}: {} disjoint, {} git-merged, {} conflicts",
                            job.idx,
                            rep.copied_disjoint.len(),
                            rep.clean_merged.len(),
                            rep.conflicts.len()
                        );
                    }
                    job.seed_override = Some(premerge_dir);
                    job.merge_note = brief;
                }
            }
            wave_jobs.push(job);
        }

        // Step 2 (Replace): Birth a fresh TABULA RASA clean-room species into this wave (never solo!)
        let rem_for_tabula = total_ants.saturating_sub(next_idx - 1);
        if wave_jobs.len() < eff_conc && rem_for_tabula >= 4 {
            let tabula_job: Option<AntJob> = {
                let mut g = state.lock().await;
                let living: Vec<usize> = g
                    .species
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.retired && s.champion.is_some())
                    .map(|(i, _)| i)
                    .collect();
                let any_nursery = living.iter().any(|&i| g.species[i].nursery_waves_left > 0);
                let global_top_sp = living
                    .iter()
                    .copied()
                    .max_by(|&a, &b| {
                        let sa = g.species[a].champion.as_ref().and_then(|c| c.score).unwrap_or(f64::NEG_INFINITY);
                        let sb = g.species[b].champion.as_ref().and_then(|c| c.score).unwrap_or(f64::NEG_INFINITY);
                        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                    });
                let stalled: Vec<usize> = living
                    .iter()
                    .copied()
                    .filter(|&i| g.species[i].waves_without_gain >= 1)
                    .collect();
                if !any_nursery && !stalled.is_empty() && g.tabula_attempts < 2 {
                    g.tabula_attempts += 1;
                    if let Some(&worst_i) = stalled
                        .iter()
                        .filter(|&&i| Some(i) != global_top_sp || stalled.len() > 1)
                        .min_by(|&&a, &&b| {
                            let sa = g.species[a].champion.as_ref().and_then(|c| c.score).unwrap_or(f64::NEG_INFINITY);
                            let sb = g.species[b].champion.as_ref().and_then(|c| c.score).unwrap_or(f64::NEG_INFINITY);
                            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                        })
                    {
                        if Some(worst_i) != global_top_sp {
                            g.species[worst_i].retired = true;
                            if !quiet {
                                eprintln!(
                                    "[evolve] REPLACE: retired stalled {} ({}) -> birthing fresh Tabula Rasa species!",
                                    g.species[worst_i].id, g.species[worst_i].name
                                );
                            }
                        }
                    }
                    let excl: Vec<String> = g
                        .species
                        .iter()
                        .map(|s| {
                            let sc = s
                                .champion
                                .as_ref()
                                .and_then(|c| c.score)
                                .map(|v| format!("{:.2}", v))
                                .unwrap_or_else(|| "-".to_string());
                            let th = if s.thesis.is_empty() { &s.paradigm_brief } else { &s.thesis };
                            format!("- {} ({}, score={}): {}", s.id, s.name, sc, th.chars().take(160).collect::<String>())
                        })
                        .collect();
                    let excl_text = excl.join("\n");
                    let sp_idx_new = g.species.len();
                    let sp_id = format!("sp-{:02}", sp_idx_new + 1);
                    g.species.push(Species {
                        id: sp_id.clone(),
                        name: format!("tabula-rasa-{}", sp_idx_new + 1),
                        paradigm_brief: excl_text.clone(),
                        thesis: String::new(),
                        champion: None,
                        subtasks: Vec::new(),
                        profile_md: String::new(),
                        last_profiled_ant_id: None,
                        last_profiled_score: None,
                        composed_pairs: HashSet::new(),
                        nursery_waves_left: 1,
                        ants_spent: 0,
                        waves_without_gain: 0,
                        prev_wave_score: None,
                        velocity: 0.0,
                        distilled_ant_id: None,
                        retired: false,
                    });
                    let idx = next_idx;
                    next_idx += 1;
                    let is_opt = match niche_mode.as_str() {
                        "opt" => true,
                        "app" => false,
                        _ => g.detected_opt_mode,
                    };
                    let leap_l = if is_opt { OPT_LINEAGES[3] } else { APP_LINEAGES[3] };
                    Some(AntJob {
                        idx,
                        species_idx: sp_idx_new,
                        kind: "tabula-rasa",
                        lineage_name: leap_l.0,
                        lineage_guide: leap_l.1,
                        species_brief: excl_text,
                        synth_theses: String::new(),
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: None,
                        parent_b: None,
                        seed_override: None,
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: String::new(),
                        active_checks: g.ratchet_checks.clone(),
                        critique: g.latest_critique.clone(),
                        profile_md: String::new(),
                        notebook: String::new(),
                    })
                } else {
                    None
                }
            };
            if let Some(job) = tabula_job {
                tabula_sp_created = Some(job.species_idx);
                wave_jobs.push(job);
            }
        }

        // Step 3: Select Active Species (Protected Nursery FIRST -> else Velocity + Pareto Simplicity)
        let active_sp_idx = {
            let g = state.lock().await;
            let mut pool: Vec<ArchiveEntry> = g.archive.values().cloned().collect();
            let mut seen_ids: HashSet<String> = pool.iter().map(|e| e.ant_id.clone()).collect();
            for s in &g.species {
                if !s.retired {
                    if let Some(ref c) = s.champion {
                        if seen_ids.insert(c.ant_id.clone()) {
                            pool.push(c.clone());
                        }
                    }
                }
            }
            let pf = pareto_frontier(&pool);
            let pareto_ids: HashSet<String> = pf.into_iter().map(|e| e.ant_id).collect();
            select_active_species(&g.species, &pareto_ids)
        };
        let Some(sp_idx) = active_sp_idx else {
            if !wave_jobs.is_empty() {
                let handles: Vec<_> = wave_jobs.into_iter().map(&spawn_job).collect();
                for h in handles {
                    if let Ok(Some(bk)) = h.await {
                        sample_backend = bk;
                    }
                }
                if let Some(new_sp) = tabula_sp_created {
                    let mut g = state.lock().await;
                    if g.species.get(new_sp).map(|s| s.champion.is_none()).unwrap_or(false) {
                        g.species[new_sp].retired = true;
                    }
                }
                continue;
            }
            break;
        };

        // Step 4: PARALLEL Macro Profilers (`v0.8`) across ALL living species needing a fresh profile!
        // Skips redundant re-profiling when champion gained < 15% and subtasks remain active.
        let rem_for_prof = total_ants.saturating_sub(next_idx - 1);
        let macro_reqs: Vec<(usize, String, String, Option<f64>, PathBuf, Vec<ExperimentEntry>, bool, usize)> = if macro_every > 0 && rem_for_prof >= 2 {
            let g = state.lock().await;
            let is_opt = match niche_mode.as_str() {
                "opt" => true,
                "app" => false,
                _ => g.detected_opt_mode,
            };
            let living_cnt = g.species.iter().filter(|s| !s.retired && s.champion.is_some()).count();
            let mut targets: Vec<usize> = Vec::new();
            // Profile ALL unprofiled nursery species in parallel in ONE shot!
            for (i, s) in g.species.iter().enumerate() {
                if !s.retired && s.champion.is_some() && s.nursery_waves_left > 0 && s.last_profiled_ant_id.is_none() {
                    targets.push(i);
                }
            }
            if !targets.contains(&sp_idx) {
                targets.push(sp_idx);
            }
            let mut reqs = Vec::new();
            for ti in targets {
                let sp = &g.species[ti];
                let Some(ref champ) = sp.champion else {
                    continue;
                };
                let has_active_unspent = sp
                    .subtasks
                    .iter()
                    .any(|st| st.active && st.ants_spent < st.allocated_ants);
                let big_score_jump = match (sp.last_profiled_score, champ.score) {
                    (Some(prev), Some(cur)) if prev > 0.0 => cur >= prev * 1.15,
                    (None, Some(_)) => true,
                    _ => Some(champ.ant_id.clone()) != sp.last_profiled_ant_id,
                };
                let needs_prof = sp.last_profiled_ant_id.is_none()
                    || (!has_active_unspent && Some(champ.ant_id.clone()) != sp.last_profiled_ant_id)
                    || (big_score_jump && Some(champ.ant_id.clone()) != sp.last_profiled_ant_id);
                if needs_prof {
                    let sp_exps: Vec<ExperimentEntry> = g
                        .experiments
                        .iter()
                        .filter(|e| e.species_id == sp.id)
                        .cloned()
                        .collect();
                    let wave_cap = if sp.nursery_waves_left > 0 && living_cnt >= 2 { 2 } else { eff_conc.min(4) };
                    reqs.push((
                        ti,
                        sp.id.clone(),
                        champ.ant_id.clone(),
                        champ.score,
                        PathBuf::from(&champ.artifacts_dir),
                        sp_exps,
                        is_opt,
                        wave_cap,
                    ));
                }
            }
            reqs
        } else {
            Vec::new()
        };

        if !macro_reqs.is_empty() {
            let mut prof_handles = Vec::with_capacity(macro_reqs.len());
            for (ti, sp_id, top_id, top_sc, top_dir, exp_snap, is_opt, wave_cap) in macro_reqs {
                let pnum = {
                    let mut g = state.lock().await;
                    g.macro_pass_num += 1;
                    g.macro_pass_num
                };
                let wave_budget = rem_for_prof.min(eff_conc.min(wave_cap)).max(2);
                let sp_mc_dir = micro_checks_dir.join(&sp_id);
                let r_llm = raiser_llm.clone();
                let inp_c = inputs_dir.clone();
                let bdir_c = batch_dir.clone();
                let cfg_c = config.clone();
                let teach_c = teaching.clone();
                let anch_c = anchor.clone();
                prof_handles.push(tokio::spawn(async move {
                    let res = run_macro_profiler(
                        pnum,
                        &r_llm,
                        &inp_c,
                        &top_dir,
                        &bdir_c.join(format!("macro-profiler-{:02}-{}", pnum, sp_id)),
                        &sp_mc_dir,
                        &cfg_c,
                        &teach_c,
                        &exp_snap,
                        wave_budget,
                        is_opt,
                        &anch_c,
                        quiet,
                    )
                    .await;
                    (ti, pnum, sp_id, top_id, top_sc, wave_budget, res)
                }));
            }
            for h in prof_handles {
                if let Ok((ti, pnum, sp_id, top_id, top_sc, wave_budget, (new_tasks, prof_md, mtoks, mctoks))) = h.await {
                    let mut g = state.lock().await;
                    g.total_tokens += mtoks;
                    g.total_completion_tokens += mctoks;
                    let mut st_snap: Vec<SubTask> = Vec::new();
                    if let Some(sp) = g.species.get_mut(ti) {
                        sp.last_profiled_ant_id = Some(top_id);
                        sp.last_profiled_score = top_sc;
                        if !prof_md.is_empty() {
                            sp.profile_md = prof_md.clone();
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
                                    "[macro-profiler-{} {}] decomposed wave ({} ants) -> {}",
                                    pnum,
                                    sp_id,
                                    wave_budget,
                                    slugs.join(", ")
                                );
                            }
                            sp.subtasks = new_tasks;
                            let _ = fs::write(
                                batch_dir.join("subtasks.json"),
                                serde_json::to_string_pretty(&sp.subtasks).unwrap_or_default(),
                            );
                        }
                        st_snap = sp.subtasks.clone();
                    }
                    if !prof_md.is_empty() {
                        g.latest_profile = prof_md;
                        let _ = fs::write(batch_dir.join("profile.md"), &g.latest_profile);
                    }
                    write_experiments_md(&experiments_path, &g.experiments, &st_snap, &g.latest_profile);
                }
            }
        }

        // Step 5 (Deepen + Diffusion + Biomes): Fill remaining wave slots on Active Species (`sp_idx`)
        let pre_wave_score = state
            .lock()
            .await
            .species
            .get(sp_idx)
            .and_then(|s| s.champion.as_ref())
            .and_then(|c| c.score);
        let rem = total_ants.saturating_sub(next_idx - 1);
        let slots_left = eff_conc.saturating_sub(wave_jobs.len()).min(rem);
        let mut diffusion_prep: Vec<(usize, PathBuf, f64, u64)> = Vec::new();
        if slots_left > 0 {
            let mut g = state.lock().await;
            let is_opt = match niche_mode.as_str() {
                "opt" => true,
                "app" => false,
                _ => g.detected_opt_mode,
            };
            let lineages = if is_opt { OPT_LINEAGES } else { APP_LINEAGES };
            let checks = g.ratchet_checks.clone();
            let crit = g.latest_critique.clone();
            let sp_id_str = g.species[sp_idx].id.clone();
            let living_cnt = g.species.iter().filter(|s| !s.retired && s.champion.is_some()).count();
            let sci_hdr = if g.scientist_notes.is_empty() {
                String::new()
            } else {
                format!("\n## Empirical Problem Invariants (scientist.md)\n{}\n", g.scientist_notes)
            };
            let nb = format!(
                "{}{}",
                sci_hdr,
                render_lab_notebook_for_species(&g.experiments, Some(&sp_id_str), 2400)
            );

            let sibling_opt: Option<(ArchiveEntry, String)> = g
                .species
                .iter()
                .enumerate()
                .filter(|(i, s)| *i != sp_idx && !s.retired && s.champion.is_some())
                .max_by(|(_, a), (_, b)| {
                    a.champion
                        .as_ref()
                        .and_then(|c| c.score)
                        .unwrap_or(f64::NEG_INFINITY)
                        .partial_cmp(&b.champion.as_ref().and_then(|c| c.score).unwrap_or(f64::NEG_INFINITY))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .and_then(|(_, s)| {
                    s.champion.clone().map(|c| {
                        let th = if s.thesis.is_empty() { s.paradigm_brief.clone() } else { s.thesis.clone() };
                        (c, format!("{} ({}): {}", s.id, s.name, th))
                    })
                });

            let sp = &mut g.species[sp_idx];
            let sp_champ = sp.champion.clone().unwrap();
            let sp_prof = sp.profile_md.clone();
            let sp_brief = sp.paradigm_brief.clone();
            let sp_stalled = sp.waves_without_gain >= 1;
            let sp_thesis = format!(
                "{} ({}): {}",
                sp.id,
                sp.name,
                if sp.thesis.is_empty() { &sp.paradigm_brief } else { &sp.thesis }
            );
            let active_sts = sp
                .subtasks
                .iter()
                .filter(|st| st.active && st.ants_spent < st.allocated_ants)
                .count();
            let max_wave = if sp.nursery_waves_left > 0 && living_cnt >= 2 {
                slots_left.min(2)
            } else {
                slots_left
            };
            let wave_n = if active_sts >= 2 && rem >= 3 && rem <= max_wave {
                rem - 1
            } else {
                rem.min(max_wave)
            };

            let mut want_distill = sp.nursery_waves_left == 0
                && sp_champ.artifact_bytes >= 3_500
                && sp.distilled_ant_id.as_deref() != Some(sp_champ.ant_id.as_str())
                && wave_n >= 2;
            let mut want_synth = sp.nursery_waves_left == 0
                && !want_distill
                && sibling_opt.is_some()
                && wave_n >= 2;
            let mut want_diffuse = enable_diffusion
                && sp_champ.artifact_bytes >= 800
                && (sp_stalled || (sp.nursery_waves_left == 0 && wave_n >= 3));

            for slot in 0..wave_n {
                let idx = next_idx;
                next_idx += 1;
                let (lname, lguide) = lineages[(idx - 1) % lineages.len()];
                if want_distill && slot + 1 == wave_n {
                    want_distill = false;
                    sp.distilled_ant_id = Some(sp_champ.ant_id.clone());
                    wave_jobs.push(AntJob {
                        idx,
                        species_idx: sp_idx,
                        kind: "distill",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        species_brief: sp_brief.clone(),
                        synth_theses: String::new(),
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: Some(sp_champ.clone()),
                        parent_b: None,
                        seed_override: None,
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: String::new(),
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: sp_prof.clone(),
                        notebook: nb.clone(),
                    });
                } else if want_synth && slot + 1 == wave_n {
                    want_synth = false;
                    let (sib_champ, sib_thesis) = sibling_opt.clone().unwrap();
                    let both_theses = format!("- Species A: {}\n- Species B: {}", sp_thesis, sib_thesis);
                    wave_jobs.push(AntJob {
                        idx,
                        species_idx: sp_idx,
                        kind: "synthesize",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        species_brief: sp_brief.clone(),
                        synth_theses: both_theses,
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: Some(sp_champ.clone()),
                        parent_b: Some(sib_champ),
                        seed_override: None,
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: String::new(),
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: sp_prof.clone(),
                        notebook: nb.clone(),
                    });
                } else if want_diffuse && (slot + 2 == wave_n || (slot + 1 == wave_n && !want_distill && !want_synth)) {
                    want_diffuse = false;
                    let noise_t = if sp_stalled { 0.55 } else { 0.30 };
                    let biome = if enable_biomes {
                        choose_biome_directive(idx, sp_champ.artifact_bytes, is_opt, sp_stalled)
                    } else {
                        String::new()
                    };
                    let job_pos = wave_jobs.len();
                    diffusion_prep.push((job_pos, PathBuf::from(&sp_champ.artifacts_dir), noise_t, idx as u64 * 1337 + 7));
                    wave_jobs.push(AntJob {
                        idx,
                        species_idx: sp_idx,
                        kind: "diffuse",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        species_brief: sp_brief.clone(),
                        synth_theses: String::new(),
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: Some(sp_champ.clone()),
                        parent_b: None,
                        seed_override: None,
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: biome,
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: sp_prof.clone(),
                        notebook: nb.clone(),
                    });
                } else if let Some(st) = pick_subtask(&mut sp.subtasks) {
                    let biome = if enable_biomes && slot % 2 == 1 {
                        choose_biome_directive(idx, sp_champ.artifact_bytes, is_opt, sp_stalled)
                    } else {
                        String::new()
                    };
                    wave_jobs.push(AntJob {
                        idx,
                        species_idx: sp_idx,
                        kind: "subtask",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        species_brief: sp_brief.clone(),
                        synth_theses: String::new(),
                        assigned_subtask: Some(st),
                        compose_pair: None,
                        parent_a: Some(sp_champ.clone()),
                        parent_b: None,
                        seed_override: None,
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: biome,
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: sp_prof.clone(),
                        notebook: nb.clone(),
                    });
                } else if let Some((sib_champ, sib_thesis)) = sibling_opt.clone() {
                    let both_theses = format!("- Species A: {}\n- Species B: {}", sp_thesis, sib_thesis);
                    wave_jobs.push(AntJob {
                        idx,
                        species_idx: sp_idx,
                        kind: "synthesize",
                        lineage_name: lname,
                        lineage_guide: lguide,
                        species_brief: sp_brief.clone(),
                        synth_theses: both_theses,
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: Some(sp_champ.clone()),
                        parent_b: Some(sib_champ),
                        seed_override: None,
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: String::new(),
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: sp_prof.clone(),
                        notebook: nb.clone(),
                    });
                } else {
                    let leap_l = if is_opt { OPT_LINEAGES[3] } else { APP_LINEAGES[3] };
                    let biome = if enable_biomes {
                        choose_biome_directive(idx, sp_champ.artifact_bytes, is_opt, true)
                    } else {
                        String::new()
                    };
                    wave_jobs.push(AntJob {
                        idx,
                        species_idx: sp_idx,
                        kind: "macro-leap",
                        lineage_name: leap_l.0,
                        lineage_guide: leap_l.1,
                        species_brief: sp_brief.clone(),
                        synth_theses: String::new(),
                        assigned_subtask: None,
                        compose_pair: None,
                        parent_a: Some(sp_champ.clone()),
                        parent_b: None,
                        seed_override: None,
                        merge_note: String::new(),
                        diffusion_note: String::new(),
                        biome_directive: biome,
                        active_checks: checks.clone(),
                        critique: crit.clone(),
                        profile_md: sp_prof.clone(),
                        notebook: nb.clone(),
                    });
                }
            }
        }

        // Apply Forward Structural Diffusion AFTER dropping state lock!
        for (job_pos, src_dir, noise_t, seed) in diffusion_prep {
            let job = &mut wave_jobs[job_pos];
            let diff_dir = batch_dir.join(format!("moth-{:04}", job.idx)).join("diffused");
            if let Ok(rep) = apply_structural_diffusion(&src_dir, &diff_dir, noise_t, seed) {
                if !rep.masked_blocks.is_empty() {
                    if !quiet {
                        eprintln!(
                            "[evolve] DIFFUSE ant-{:04} (t={:.2}): masked {}/{} blocks ({}B erased)",
                            job.idx,
                            rep.noise_t,
                            rep.masked_blocks.len(),
                            rep.total_blocks,
                            rep.bytes_removed
                        );
                    }
                    job.seed_override = Some(diff_dir);
                    job.diffusion_note = rep.format_brief();
                } else {
                    job.kind = "macro-leap";
                }
            } else {
                job.kind = "macro-leap";
            }
        }

        let handles: Vec<_> = wave_jobs.into_iter().map(&spawn_job).collect();
        for h in handles {
            if let Ok(Some(bk)) = h.await {
                sample_backend = bk;
            }
        }
        if let Some(new_sp) = tabula_sp_created {
            let mut g = state.lock().await;
            if g.species.get(new_sp).map(|s| s.champion.is_none()).unwrap_or(false) {
                g.species[new_sp].retired = true;
            }
        }

        // Update Species nursery, velocity (relative Δscore), and plateau counter (including stalled nurseries!)
        {
            let mut g = state.lock().await;
            if let Some(sp) = g.species.get_mut(sp_idx) {
                let post_score = sp.champion.as_ref().and_then(|c| c.score);
                let rel_gain = match (pre_wave_score, post_score) {
                    (Some(pre), Some(post)) if pre > 0.0 => (post - pre) / pre,
                    (None, Some(_)) => 1.0,
                    _ => 0.0,
                };
                sp.velocity = 0.5 * sp.velocity + 0.5 * rel_gain.max(0.0);
                sp.prev_wave_score = post_score;
                if sp.nursery_waves_left > 0 {
                    sp.nursery_waves_left -= 1;
                }
                if rel_gain < 0.03 {
                    sp.waves_without_gain += 1;
                } else {
                    sp.waves_without_gain = 0;
                }
            }
        }

        // Step 6: Periodic Executable Bar-Raiser (between waves, when raiser_every > 0)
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
            g.total_completion_tokens += br.completion_tokens;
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

    // Final-Champion Spec-Integrity Audit (`v0.8.1`): verify top scored champion(s) once before final promotion
    // so even Wave-1 verifier cheats (e.g. returning np.zeros on a shape-only verifier) are rejected cleanly!
    if has_objective_score && !archive_vec.is_empty() {
        let cands_to_audit: Vec<ArchiveEntry> = archive_vec.iter().take(4).cloned().collect();
        drop(st);
        let mut audited_best: Option<ArchiveEntry> = None;
        let mut extra_toks = 0u64;
        let mut extra_ctoks = 0u64;
        for cand in cands_to_audit {
            let sc = cand.score.unwrap_or(0.0);
            let (ok, reason, at, act) = run_spec_integrity_audit(
                &raiser_llm,
                &inputs_dir,
                Path::new(&cand.artifacts_dir),
                1.0,
                sc,
                quiet,
            )
            .await;
            extra_toks += at;
            extra_ctoks += act;
            if ok {
                audited_best = Some(cand);
                break;
            } else if !quiet {
                eprintln!(
                    "[spec-audit] FINAL CHAMPION REJECTED ({} score={:.2}): {}",
                    cand.ant_id, sc, reason
                );
            }
        }
        st = state.lock().await;
        st.total_tokens += extra_toks;
        st.total_completion_tokens += extra_ctoks;
        best_entry = audited_best;
        if promote_incremental {
            if let Some(ref b) = best_entry {
                let _ = promote_tree_atomic(Path::new(&b.artifacts_dir), &proj_art_root_base);
            }
        }
    }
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
        st.total_completion_tokens += jr.completion_tokens;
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
    let all_subtasks: Vec<SubTask> = st
        .species
        .iter()
        .flat_map(|s| s.subtasks.iter().cloned())
        .collect();
    if !all_subtasks.is_empty() {
        let _ = fs::write(
            batch_dir.join("subtasks.json"),
            serde_json::to_string_pretty(&all_subtasks).unwrap_or_default(),
        );
    }
    write_experiments_md(&experiments_path, &st.experiments, &all_subtasks, &st.latest_profile);

    let mut pareto_pool = archive_vec.clone();
    let mut seen_p: HashSet<String> = pareto_pool.iter().map(|e| e.ant_id.clone()).collect();
    for s in &st.species {
        if let Some(ref c) = s.champion {
            if seen_p.insert(c.ant_id.clone()) {
                pareto_pool.push(c.clone());
            }
        }
    }
    let pareto_vec = pareto_frontier(&pareto_pool);
    let species_vec: Vec<SpeciesSummary> = st
        .species
        .iter()
        .map(|s| {
            let status = if s.retired {
                "retired"
            } else if s.nursery_waves_left > 0 {
                "nursery"
            } else {
                "active"
            };
            SpeciesSummary {
                id: s.id.clone(),
                name: s.name.clone(),
                thesis: if s.thesis.is_empty() {
                    s.paradigm_brief.clone()
                } else {
                    s.thesis.clone()
                },
                status: status.to_string(),
                ants_spent: s.ants_spent,
                best_ant_id: s.champion.as_ref().map(|c| c.ant_id.clone()),
                best_score: s.champion.as_ref().and_then(|c| c.score),
                artifact_bytes: s.champion.as_ref().map(|c| c.artifact_bytes).unwrap_or(0),
                velocity: (s.velocity * 100.0).round() / 100.0,
            }
        })
        .collect();
    if !species_vec.is_empty() {
        let _ = fs::write(
            batch_dir.join("species.json"),
            serde_json::to_string_pretty(&species_vec).unwrap_or_default(),
        );
    }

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
        total_completion_tokens: st.total_completion_tokens,
        best_niche: best_entry.as_ref().map(|e| e.niche.clone()),
        best_ant_id: best_entry.as_ref().map(|e| e.ant_id.clone()),
        best_score: best_entry.as_ref().and_then(|e| e.score),
        best_artifacts_dir: best_entry.as_ref().map(|e| e.artifacts_dir.clone()),
        active_ratchet_checks: st
            .ratchet_checks
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
            .collect(),
        subtasks: all_subtasks,
        species: species_vec,
        pareto_frontier: pareto_vec,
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
