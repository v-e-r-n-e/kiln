//! MAP-Elites Evolutionary Micro-Agent Archive (`kiln evolve`).
//!
//! Runs N tiny micro-agents (10..1,000) across a 2D behavioral archive of niches
//! `(size_tier x lineage)` using mutation + two-parent crossover, bounded by
//! `--concurrency` (HTTP) and `--exec-slots` (local CPU), with periodic Executable
//! Bar-Raiser pressure raising the floor across the entire archive.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::Local;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, Semaphore};

use crate::llm::LLMClient;
use crate::mcp::MCPProxy;
use crate::ratchet::{king_of_hill_judge, run_bar_raiser, BarRaiserResult, JudgeResult};
use crate::runner::{
    build_symbol_skeleton, discover_checks, run_single_with_ref, RunConfig, RunSummary,
};
use crate::sandbox::copy_tree_cow;
use crate::teach::{load_teaching_bundle, TeachingBundle};

const LINEAGES: &[(&str, &str)] = &[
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
pub struct GenealogyEvent {
    pub ant_id: String,
    pub kind: String, // "seed" | "mutate" | "crossover"
    pub target_lineage: String,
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
    pub archive: Vec<ArchiveEntry>,
    pub bar_raisers: Vec<BarRaiserResult>,
    pub final_judge: Option<JudgeResult>,
}

struct SharedState {
    archive: BTreeMap<String, ArchiveEntry>,
    ratchet_checks: Vec<PathBuf>,
    latest_critique: String,
    genealogy: Vec<GenealogyEvent>,
    bar_raisers: Vec<BarRaiserResult>,
    accepted_count: usize,
    total_tokens: u64,
    next_raiser_at: usize,
    raiser_running: bool,
}

fn dir_total_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&cur) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Ok(m) = e.metadata() {
                    total += m.len();
                }
            }
        }
    }
    total
}

fn size_bucket(bytes: u64) -> &'static str {
    if bytes < 12_000 {
        "compact"
    } else if bytes < 48_000 {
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

pub fn render_evolve_table(summary: &EvolveSummary) -> String {
    let mut rows = vec![
        format!(
            "Evolve {} | model={} | sandbox={} | ants={} (accepted={}) | conc={} | slots={} | wall={}s | tokens={}",
            summary.batch_id,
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
            "NICHE", "ANT", "GEN", "CHECKS", "SCORE", "SIZE", "LINEAGE PARENTS"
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
            "Best Resident: {}/{} (niche={})",
            summary.batch_id,
            best_ant,
            summary.best_niche.as_deref().unwrap_or("-")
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
        format!("# MAP-Elites Evolutionary Archive `{}`", summary.batch_id),
        String::new(),
        format!("- **Model (Micro-Ants):** `{}`", summary.model),
        format!("- **Model (Bar-Raiser / Judge):** `{}`", summary.raiser_model),
        format!("- **Sandbox:** `{}`", summary.sandbox),
        format!(
            "- **Ants:** {} total, {} accepted into archive (concurrency={}, exec_slots={})",
            summary.total_ants, summary.accepted_mutations, summary.concurrency, summary.exec_slots
        ),
        format!("- **Total tokens:** {}", summary.total_tokens),
        format!("- **Wall time:** {}s", summary.duration_s),
        format!(
            "- **Best Resident:** `{}` (`{}`)",
            summary.best_ant_id.as_deref().unwrap_or("none"),
            summary.best_niche.as_deref().unwrap_or("-")
        ),
        String::new(),
        "## Surviving Archive Niches".to_string(),
        String::new(),
        "| Niche | Ant | Gen | Checks | Size | Parents |".to_string(),
        "|---|---|---:|---:|---:|---|".to_string(),
    ];
    for e in &summary.archive {
        let parents = match (&e.parent_a, &e.parent_b) {
            (Some(a), Some(b)) => format!("`{}` × `{}`", a, b),
            (Some(a), None) => format!("`{}`", a),
            _ => "seed".to_string(),
        };
        lines.push(format!(
            "| `{}` | `{}` | {} | {}/{} | {:.1}KB | {} |",
            e.niche,
            e.ant_id,
            e.generation,
            e.checks_passed,
            e.checks_total,
            e.artifact_bytes as f64 / 1024.0,
            parents
        ));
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
        lines.push(format!("kiln promote {} {}/{}", summary.project_dir, summary.batch_id, best_ant));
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
    raiser_every: usize,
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
    fs::create_dir_all(&archive_dir)?;
    fs::create_dir_all(&ratchet_checks_dir)?;

    let start = Instant::now();
    let log = |msg: &str| {
        if !quiet {
            eprintln!("{}", msg);
        }
    };

    let shared_mcp = if !teaching.mcp_servers.is_empty() {
        let sock = PathBuf::from(format!("/tmp/kiln-mcp-{}.sock", &batch_id[batch_id.len().saturating_sub(8)..]));
        Some(MCPProxy::start(&teaching.mcp_servers, sock).await?)
    } else {
        None
    };
    let mcp_sock = shared_mcp.as_ref().map(|p| p.socket_path.clone());
    let mcp_summary = shared_mcp.as_ref().map(|p| p.summary_lines()).unwrap_or_default();

    let hard_check_names: Arc<HashSet<String>> = Arc::new(
        discover_checks(&inputs_dir)
            .into_iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
            .collect(),
    );

    let mut initial_archive = BTreeMap::new();
    // Optional: pre-seed the archive directly from an existing artifacts/ directory!
    if let Some(seed_path) = seed_from {
        let seed_abs = fs::canonicalize(seed_path)?;
        if seed_abs.is_dir() {
            let dst = archive_dir.join("seed-00").join("artifacts");
            copy_tree_cow(&seed_abs, &dst)?;
            let bytes = dir_total_bytes(&dst);
            let sb = size_bucket(bytes);
            let niche = format!("craft:{}", sb);
            initial_archive.insert(
                niche.clone(),
                ArchiveEntry {
                    niche,
                    lineage: "craft".to_string(),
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
        bar_raisers: Vec::new(),
        accepted_count: 0,
        total_tokens: 0,
        next_raiser_at: if raiser_every > 0 { raiser_every } else { usize::MAX },
        raiser_running: false,
    }));

    let eff_conc = concurrency.max(1).min(total_ants.max(1));
    let worker_gate = Arc::new(Semaphore::new(eff_conc));

    // Micro-ant config: short lifespan, lean context!
    let mut ant_cfg = config.clone();
    ant_cfg.max_epochs = 1;
    ant_cfg.max_turns_per_epoch = ant_turns.max(2);

    log(&format!(
        "=== EVOLVE MAP-ELITES | ants={}, conc={}, exec_slots={}, ant_turns={}, raiser_every={} ===",
        total_ants, eff_conc, exec_slots_count, ant_turns, raiser_every
    ));

    let mut handles = Vec::with_capacity(total_ants);
    let mut sample_backend = config.sandbox.backend.clone();

    for idx in 1..=total_ants {
        let gate = worker_gate.clone();
        let st_arc = state.clone();
        let inp = inputs_dir.clone();
        let proj_art_root = project_dir.join("artifacts");
        let bdir = batch_dir.clone();
        let adir_root = archive_dir.clone();
        let rc_dir = ratchet_checks_dir.clone();
        let cfg_ant = ant_cfg.clone();
        let cfg_full = config.clone();
        let teach_c = teaching.clone();
        let sock_c = mcp_sock.clone();
        let msum_c = mcp_summary.clone();
        let hard_c = hard_check_names.clone();
        let anchor_c = anchor.clone();

        // Diverse temperature across micro-ants for real exploration!
        let temp = Some(((0.35 + 0.55 * ((idx % 10) as f64 / 9.0)) * 100.0).round() / 100.0);
        let worker_llm = base_llm.clone_with_temp(temp);
        let raiser_c = raiser_llm.clone();

        handles.push(tokio::spawn(async move {
            let _permit = gate.acquire_owned().await.expect("worker_gate");
            let ant_id = format!("ant-{:04}", idx);
            let run_dir = bdir.join(&ant_id);

            // Snapshot parent(s) and active checks from archive
            let (kind, lineage_name, lineage_guide, parent_a, parent_b, active_checks, critique, skip) = {
                let g = st_arc.lock().await;
                if g.total_tokens >= max_batch_tokens {
                    ("skip", "", "", None, None, Vec::new(), String::new(), true)
                } else {
                    let (lname, lguide) = LINEAGES[(idx - 1) % LINEAGES.len()];
                    let residents: Vec<ArchiveEntry> = g.archive.values().cloned().collect();
                    let checks = g.ratchet_checks.clone();
                    let crit = g.latest_critique.clone();
                    if residents.is_empty() {
                        ("seed", lname, lguide, None, None, checks, crit, false)
                    } else if residents.len() >= 2 && idx % 3 == 0 {
                        // 33% crossover between two distinct niches!
                        let pa = residents[(idx * 7) % residents.len()].clone();
                        let pb_idx = ((idx * 13) + 1) % residents.len();
                        let pb = if residents[pb_idx].niche == pa.niche {
                            residents[(pb_idx + 1) % residents.len()].clone()
                        } else {
                            residents[pb_idx].clone()
                        };
                        ("crossover", lname, lguide, Some(pa), Some(pb), checks, crit, false)
                    } else {
                        // 67% targeted mutation: alternate between top-scoring resident (exploit) and diverse niche (explore)
                        let pa = if idx % 2 == 0 {
                            best_resident(&g.archive).unwrap_or_else(|| residents[(idx * 5) % residents.len()].clone())
                        } else {
                            residents[(idx * 5) % residents.len()].clone()
                        };
                        ("mutate", lname, lguide, Some(pa), None, checks, crit, false)
                    }
                }
            };

            if skip {
                return None;
            }

            let seed_art_dir = parent_a.as_ref().map(|p| PathBuf::from(&p.artifacts_dir));
            let ref_champ_dir = parent_b.as_ref().map(|p| PathBuf::from(&p.artifacts_dir));

            let brief = match kind {
                "seed" => format!(
                    "Micro-ant {} (SEED, lineage={}): {}\nBuild a crisp, complete working baseline in artifacts/ that passes all checks. Anchor: {}",
                    ant_id, lineage_name, lineage_guide, if anchor_c.is_empty() { "production-grade" } else { &anchor_c }
                ),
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
                        "Micro-ant {} (CROSSOVER, target lineage={}): {}\n\
                         Parent A ({}, niche={}) is pre-loaded in $KILN_ARTIFACTS.\n\
                         Parent B ({}, niche={}) is mounted READ-ONLY at $KILN_CHAMPION.{}\n\
                         Parent B symbol map:\n{}\n\n\
                         Make ONE focused, high-leverage crossover grafting Parent B's strongest traits into $KILN_ARTIFACTS, verify all checks pass, then stop.\n{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, pb.ant_id, pb.niche, score_hint, pb_skel, critique
                    )
                }
                _ => {
                    let pa = parent_a.as_ref().unwrap();
                    let score_hint = pa
                        .score
                        .map(|s| format!("\nCurrent Parent KILN_SCORE={:.4} (higher is better) — measurably beat this score while passing all checks!", s))
                        .unwrap_or_default();
                    format!(
                        "Micro-ant {} (MUTATION, target lineage={}): {}\n\
                         Parent ({}, niche={}, gen={}) is pre-loaded in $KILN_ARTIFACTS.{}\n\
                         Make ONE focused, meaningful upgrade aligned with '{}' (and fix any failing ratchet checks), verify checks pass, then stop.\n{}",
                        ant_id, lineage_name, lineage_guide, pa.ant_id, pa.niche, pa.generation, score_hint, lineage_name, critique
                    )
                }
            };

            // Seed ants get a slightly fuller turn budget to create initial working baseline;
            // evolutionary micro-ants stay ultra-lean!
            let mut my_cfg = cfg_ant;
            if kind == "seed" {
                my_cfg.max_epochs = cfg_full.max_epochs.min(4);
                my_cfg.max_turns_per_epoch = cfg_full.max_turns_per_epoch;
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
            let bytes = dir_total_bytes(&art_dir);
            let sb_name = size_bucket(bytes);
            let niche = format!("{}:{}", lineage_name, sb_name);
            let check_time_s: f64 = summary.checks.iter().map(|c| c.duration_s).sum();
            let gen = parent_a.as_ref().map(|p| p.generation + 1).unwrap_or(1);

            let mut trigger_raiser: Option<(usize, PathBuf, Vec<String>)> = None;
            let mut accepted = false;

            {
                let mut g = st_arc.lock().await;
                g.total_tokens += summary.total_tokens;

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
                                eprintln!(
                                    "[evolve] ACCEPTED {} ({}) -> niche={} ({}/{} checks{}, {:.1}KB, archive={})",
                                    ant_id,
                                    kind,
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

                g.genealogy.push(GenealogyEvent {
                    ant_id: ant_id.clone(),
                    kind: kind.to_string(),
                    target_lineage: lineage_name.to_string(),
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

            // Periodic Executable Bar-Raiser environmental shift!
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

    // Final King-of-the-Hill Judge across the top surviving archive niches
    // (Skipped automatically when an objective quantitative KILN_SCORE is present!)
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

    // Flush genealogy.jsonl
    let gen_lines: Vec<String> = st
        .genealogy
        .iter()
        .filter_map(|e| serde_json::to_string(e).ok())
        .collect();
    if !gen_lines.is_empty() {
        let _ = fs::write(batch_dir.join("genealogy.jsonl"), gen_lines.join("\n") + "\n");
    }

    let summary = EvolveSummary {
        batch_id: batch_id.clone(),
        project_dir: project_dir.display().to_string(),
        model: base_llm.model.clone(),
        raiser_model: raiser_llm.model.clone(),
        sandbox: sample_backend,
        anchor,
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
