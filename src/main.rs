//! kiln CLI — compiled Rust/Tokio OS-sandboxed bash reconciler & Monotonic Ratchet.

mod evolve;
mod llm;
mod mcp;
mod ratchet;
mod runner;
mod sandbox;
mod search;
mod teach;
mod tools;

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use tokio::sync::Semaphore;

use crate::evolve::{render_evolve_table, run_evolve, EvolveSummary};
use crate::llm::{resolve_base_url, resolve_model, LLMClient, DEFAULT_MODEL};
use crate::ratchet::{render_ratchet_table, run_ratchet, RatchetSummary};
use crate::runner::RunConfig;
use crate::sandbox::{default_exec_slots, promote_tree_atomic, SandboxConfig};
use crate::search::{render_search_table, run_search, SearchSummary};
use crate::teach::load_teaching_bundle;

const SPEC_TEMPLATE: &str = r#"# Specification

Describe the deliverable(s) you want produced in `artifacts/`.

## Requirements
- Be concrete about file names, CLI interface, or output formats expected in `artifacts/`.
- State constraints, edge cases, and non-goals clearly.

## Taste / Quality
- Prefer simple, readable, zero-bloat solutions.
"#;

const AGENTS_TEMPLATE: &str = r#"# AGENTS.md

Project-wide conventions, taste rules, and Toy Ban enforced across Challengers, Bar-Raiser, and Judge.

- No mocks, stubs, hardcoded demo cases, or silent error swallowing.
- Always test edge cases before stopping.
"#;

const CHECK_TEMPLATE: &str = r#"#!/usr/bin/env bash
set -euo pipefail

# Checks run with cwd=$KILN_ARTIFACTS and KILN_INPUTS / KILN_WORK / KILN_ARTIFACTS set.
test -n "$(ls -A "$KILN_ARTIFACTS")"
echo "basic non-empty artifacts check passed"
"#;

#[derive(Parser)]
#[command(
    name = "kiln",
    version,
    about = "Zero-chat, bash-native OS reconciler with Monotonic Ratchet & Executable Bar-Raiser"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Scaffold a new project with inputs/spec.md, AGENTS.md, skills/, and checks/
    Init {
        #[arg(default_value = ".")]
        dir: PathBuf,
    },
    /// List available models from the configured OpenAI-compatible API
    Models {
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        filter: Option<String>,
    },
    /// Run a single verified pass (default: --rounds 1) or opt-in multi-round adversarial Ratchet (--rounds 3)
    Run {
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Ratchet rounds (default 1: fast single-round verified run; pass 3 for adversarial Bar-Raiser rounds)
        #[arg(long, default_value_t = 1)]
        rounds: usize,
        /// Parallel challengers per round
        #[arg(short = 'n', long = "runs", default_value_t = 3)]
        runs: usize,
        /// Max concurrent agent tasks (decoupled from CPU via --exec-slots)
        #[arg(short = 'j', long = "concurrency", default_value_t = 3)]
        concurrency: usize,
        /// Max simultaneous local CPU bash/check subprocesses (default: host CPU count)
        #[arg(long)]
        exec_slots: Option<usize>,
        /// Challenger model ID
        #[arg(short = 'm', long)]
        model: Option<String>,
        /// Optional distinct model for Executable Bar-Raiser & King-of-the-Hill Judge
        #[arg(long)]
        raiser_model: Option<String>,
        /// Optional distinct model for Judge (defaults to --raiser-model / --model)
        #[arg(long)]
        judge_model: Option<String>,
        /// Gold-standard domain exemplar for Bar-Raiser (e.g. sqlite3, ripgrep, jq)
        #[arg(long, default_value = "")]
        anchor: String,
        /// Max bash turns per Bar-Raiser pass
        #[arg(long, default_value_t = 20)]
        raiser_turns: usize,
        /// OpenAI-compatible API base URL
        #[arg(long)]
        base_url: Option<String>,
        /// Pin sampling temperature
        #[arg(long)]
        temperature: Option<f64>,
        /// OS sandbox backend: auto | container | docker | seatbelt | local
        #[arg(long, default_value = "auto")]
        sandbox: String,
        /// Container image for container/docker backends
        #[arg(long, default_value = "python:3.12-slim")]
        image: String,
        /// Allow outbound network inside sandboxes
        #[arg(long)]
        allow_network: bool,
        /// Max epochs per challenger (default 1: single unbroken KV-cached context window)
        #[arg(long, default_value_t = 1)]
        max_epochs: usize,
        /// Max tool turns per worker
        #[arg(long, default_value_t = 48)]
        max_turns: usize,
        /// Per-epoch context ceiling (high default preserves KV cache without mid-task resets)
        #[arg(long, default_value_t = 256000)]
        max_epoch_tokens: u64,
        /// Hard cumulative token cap per challenger run
        #[arg(long, default_value_t = 500000)]
        max_total_tokens: u64,
        /// Hard cumulative token budget across all Ratchet rounds
        #[arg(long, default_value_t = 4_000_000)]
        max_batch_tokens: u64,
        /// Optional per-run wall-clock limit in seconds (triggers 70% deadline nudge + graceful verify)
        #[arg(long, default_value_t = 0)]
        max_wall_s: u64,
        /// Per-command timeout in seconds
        #[arg(long, default_value_t = 60)]
        cmd_timeout: u64,
        /// Max stdout lines kept in LLM context (rest spilled to disk)
        #[arg(long, default_value_t = 60)]
        max_output_lines: usize,
        /// Max stdout chars kept in LLM context
        #[arg(long, default_value_t = 4000)]
        max_output_chars: usize,
        /// Extra AGENTS.md file to include
        #[arg(long)]
        agents_file: Option<PathBuf>,
        /// Extra Agent Skills directory (repeatable)
        #[arg(long = "skills-dir")]
        skills_dirs: Vec<PathBuf>,
        /// Path to mcp.json
        #[arg(long)]
        mcp_config: Option<PathBuf>,
        /// Live-workspace mode: edit the host/container filesystem directly (do not require files in artifacts/)
        #[arg(long)]
        live_workspace: bool,
        /// Enable optional Node.js `js_eval` Code Mode tool (off by default)
        #[arg(long)]
        code_mode: bool,
        /// Enable per-run prose Breaker pass inside each challenger
        #[arg(long)]
        breaker: bool,
        /// Disable LLM Judge tie-breaking
        #[arg(long)]
        no_judge: bool,
        /// Auto-promote final Champion into project/artifacts/
        #[arg(long)]
        promote_best: bool,
        /// Emit summary JSON to stdout (for outer execution graphs)
        #[arg(long)]
        json: bool,
        /// Suppress live stderr progress logs
        #[arg(short = 'q', long)]
        quiet: bool,
    },
    /// Show ranking / climb table for a batch (default: latest)
    Inspect {
        #[arg(default_value = ".")]
        dir: PathBuf,
        batch: Option<String>,
    },
    /// Promote a run's artifacts/ to project/artifacts/
    Promote {
        dir: PathBuf,
        /// Batch/run reference, e.g. 20261208-100524-ab1e/round-03/run-02
        run_ref: String,
    },
    /// Evolutionary search (`kiln evo`) — Branch -> Deepen -> Replace speciation with Moths, Diffusion & Biomes
    #[command(visible_alias = "evolve")]
    Evo {
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Total moths to spawn across the evolutionary archive (alias: --ants)
        #[arg(long = "moths", visible_alias = "ants", default_value_t = 10)]
        moths: usize,
        /// Simultaneous in-flight moths
        #[arg(short = 'j', long = "concurrency", default_value_t = 3)]
        concurrency: usize,
        /// Max simultaneous local CPU bash/check subprocesses
        #[arg(long)]
        exec_slots: Option<usize>,
        /// Max turns per focused moth (subtask/mutation; alias: --ant-turns)
        #[arg(long = "moth-turns", visible_alias = "ant-turns", default_value_t = 22)]
        moth_turns: usize,
        /// Max turns for clean-room seeds, diffusion, distill, compose, and tabula-rasa moths
        #[arg(long, default_value_t = 28)]
        seed_turns: usize,
        /// Trigger an Executable Bar-Raiser shift every K accepted mutations (0 = off)
        #[arg(long, default_value_t = 0)]
        raiser_every: usize,
        /// Run Macro Profiler to decompose bottlenecks & allocate moth budgets (0 = off)
        #[arg(long, default_value_t = 4)]
        macro_every: usize,
        /// MAP-Elites lineage set: auto (detects KILN_SCORE) | app | opt
        #[arg(long, default_value = "auto")]
        niches: String,
        /// Pre-seed the archive from an existing artifacts/ directory
        #[arg(long)]
        seed_from: Option<PathBuf>,
        /// Disable structural diffusion masking (for clean A/B ablations)
        #[arg(long)]
        no_diffusion: bool,
        /// Disable environmental biome directives (for clean A/B ablations)
        #[arg(long)]
        no_biomes: bool,
        /// Enable optional Node.js `js_eval` Code Mode tool (off by default)
        #[arg(long)]
        code_mode: bool,
        /// Micro-ant model ID
        #[arg(short = 'm', long)]
        model: Option<String>,
        /// Optional distinct model for Bar-Raiser & final Archive Judge
        #[arg(long)]
        raiser_model: Option<String>,
        /// Gold-standard domain exemplar for Bar-Raiser & ambition lineage
        #[arg(long, default_value = "")]
        anchor: String,
        /// OpenAI-compatible API base URL (e.g. http://llm-hub:8000/v1)
        #[arg(long)]
        base_url: Option<String>,
        /// OS sandbox backend: auto | container | docker | seatbelt | local
        #[arg(long, default_value = "auto")]
        sandbox: String,
        /// Max context tokens per moth (single unbroken KV-cached window)
        #[arg(long, default_value_t = 256000)]
        max_epoch_tokens: u64,
        /// Hard token budget across the entire evolutionary run
        #[arg(long, default_value_t = 15_000_000)]
        max_batch_tokens: u64,
        /// Optional per-ant wall-clock limit in seconds
        #[arg(long, default_value_t = 0)]
        max_wall_s: u64,
        /// Per-command timeout in seconds
        #[arg(long, default_value_t = 60)]
        cmd_timeout: u64,
        /// Max stdout lines kept in context
        #[arg(long, default_value_t = 100)]
        max_output_lines: usize,
        /// Max stdout chars kept in context
        #[arg(long, default_value_t = 7000)]
        max_output_chars: usize,
        /// Extra AGENTS.md file
        #[arg(long)]
        agents_file: Option<PathBuf>,
        /// Extra Agent Skills directory (repeatable)
        #[arg(long = "skills-dir")]
        skills_dirs: Vec<PathBuf>,
        /// Path to mcp.json
        #[arg(long)]
        mcp_config: Option<PathBuf>,
        /// Auto-promote the winning archive resident into project/artifacts/
        #[arg(long)]
        promote_best: bool,
        /// Emit summary JSON to stdout
        #[arg(long)]
        json: bool,
        /// Suppress live stderr logs
        #[arg(short = 'q', long)]
        quiet: bool,
    },
    /// Best-First Generative Graph Search (`kiln search` v1.1) — A*/PUCT frontier, UCB1 move bandit & hybrid profiled micro-agent nodes
    Search {
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Total graph node evaluations (default: 12 for 10-turn micro-agent mode; pass 50-60 with --node-turns 0)
        #[arg(long, default_value_t = 12)]
        budget: usize,
        /// Simultaneous in-flight graph expansions
        #[arg(short = 'j', long = "concurrency", default_value_t = 3)]
        concurrency: usize,
        /// Initial orthogonal clean-room Teleport roots
        #[arg(long, default_value_t = 4)]
        roots: usize,
        /// Interactive tool turns per graph node (default: 10 micro-agent turns; set 0 for pure 1-shot patch mode)
        #[arg(long, default_value_t = 10)]
        node_turns: usize,
        /// Max simultaneous local CPU bash/check subprocesses
        #[arg(long)]
        exec_slots: Option<usize>,
        /// Pre-seed node-0000 from an existing artifacts/ directory
        #[arg(long)]
        seed_from: Option<PathBuf>,
        /// Move-generator model ID
        #[arg(short = 'm', long)]
        model: Option<String>,
        /// OpenAI-compatible API base URL
        #[arg(long)]
        base_url: Option<String>,
        /// OS sandbox backend: auto | container | docker | seatbelt | local
        #[arg(long, default_value = "auto")]
        sandbox: String,
        /// Container image for container/docker backends
        #[arg(long, default_value = "python:3.12-slim")]
        image: String,
        /// Allow outbound network inside sandboxes
        #[arg(long)]
        allow_network: bool,
        /// Optional pinned sampling temperature override
        #[arg(long)]
        temperature: Option<f64>,
        /// Per-turn output token cap (0 = model default / uncapped thinking)
        #[arg(long, default_value_t = 0)]
        max_node_tokens: u64,
        /// Reasoning effort for reasoning models: default | low | medium | high | none
        #[arg(long, default_value = "default")]
        reasoning_effort: String,
        /// Hard cumulative token budget across the search
        #[arg(long, default_value_t = 8_000_000)]
        max_batch_tokens: u64,
        /// Optional graceful wall-clock limit in seconds (exits search loop cleanly before auditing & promoting)
        #[arg(long, default_value_t = 0)]
        max_wall_s: u64,
        /// Per-command timeout in seconds
        #[arg(long, default_value_t = 60)]
        cmd_timeout: u64,
        /// Extra AGENTS.md file
        #[arg(long)]
        agents_file: Option<PathBuf>,
        /// Extra Agent Skills directory (repeatable)
        #[arg(long = "skills-dir")]
        skills_dirs: Vec<PathBuf>,
        /// Auto-promote the audited best node into project/artifacts/
        #[arg(long)]
        promote_best: bool,
        /// Emit summary JSON to stdout
        #[arg(long)]
        json: bool,
        /// Suppress live stderr logs
        #[arg(short = 'q', long)]
        quiet: bool,
    },
}

fn expand_tilde(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    p.to_path_buf()
}

fn cmd_init(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    let target = fs::canonicalize(dir)?;
    let inputs_dir = target.join("inputs");
    let checks_dir = inputs_dir.join("checks");
    let skills_dir = inputs_dir.join("skills");
    fs::create_dir_all(&checks_dir)?;
    fs::create_dir_all(&skills_dir)?;
    fs::create_dir_all(target.join("artifacts"))?;

    let spec_file = inputs_dir.join("spec.md");
    if !spec_file.exists() {
        fs::write(&spec_file, SPEC_TEMPLATE)?;
    }
    let agents_file = inputs_dir.join("AGENTS.md");
    if !agents_file.exists() {
        fs::write(&agents_file, AGENTS_TEMPLATE)?;
    }
    let check_file = checks_dir.join("01_basic.sh");
    if !check_file.exists() {
        fs::write(&check_file, CHECK_TEMPLATE)?;
        let mut perms = fs::metadata(&check_file)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&check_file, perms)?;
    }

    println!("Initialized project at {}", target.display());
    println!("  1. Edit {} and {}", spec_file.display(), agents_file.display());
    println!("  2. Add executable checks in {}", checks_dir.display());
    println!("  3. (Optional) Add skills in {}/<name>/SKILL.md or {}", skills_dir.display(), inputs_dir.join("mcp.json").display());
    println!("  4. Run: kiln run {} --rounds 3 -n 3", target.display());
    Ok(())
}

fn cmd_promote(dir: &Path, run_ref: &str, to_stderr: bool) -> Result<()> {
    let project_dir = fs::canonicalize(dir)?;
    let trimmed = run_ref.trim_matches('/');
    let mut src_art = if let Some((batch_id, rest)) = trimmed.split_once('/') {
        let direct = project_dir.join("runs").join(batch_id).join(rest).join("artifacts");
        if direct.is_dir() {
            direct
        } else {
            project_dir.join("runs").join(batch_id).join("archive").join(rest).join("artifacts")
        }
    } else {
        let mut batches: Vec<PathBuf> = fs::read_dir(project_dir.join("runs"))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        batches.sort();
        let latest = batches
            .last()
            .ok_or_else(|| anyhow::anyhow!("No batches found"))?;
        let direct = latest.join(trimmed).join("artifacts");
        if direct.is_dir() {
            direct
        } else {
            latest.join("archive").join(trimmed).join("artifacts")
        }
    };
    if !src_art.is_dir() {
        let alt = src_art.clone();
        bail!("Artifacts not found at {}", alt.display());
    }
    let _ = &mut src_art;
    let dst_art = project_dir.join("artifacts");
    promote_tree_atomic(&src_art, &dst_art)?;
    if to_stderr {
        eprintln!("Promoted {} -> {}", src_art.display(), dst_art.display());
    } else {
        println!("Promoted {} -> {}", src_art.display(), dst_art.display());
    }
    Ok(())
}

fn cmd_inspect(dir: &Path, batch: Option<&str>) -> Result<()> {
    let project_dir = fs::canonicalize(dir)?;
    let runs_root = project_dir.join("runs");
    if !runs_root.is_dir() {
        bail!("No runs found in {}", project_dir.display());
    }
    let batch_dir = match batch {
        Some(b) => runs_root.join(b),
        None => {
            let mut batches: Vec<PathBuf> = fs::read_dir(&runs_root)?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && p.join("summary.json").is_file())
                .collect();
            batches.sort_by_key(|p| {
                fs::metadata(p.join("summary.json"))
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
            });
            batches
                .last()
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("No completed batches found in {}", runs_root.display()))?
        }
    };
    let raw = fs::read_to_string(batch_dir.join("summary.json"))?;
    if let Ok(srch) = serde_json::from_str::<SearchSummary>(&raw) {
        println!("{}", render_search_table(&srch));
    } else if let Ok(evo) = serde_json::from_str::<EvolveSummary>(&raw) {
        println!("{}", render_evolve_table(&evo));
    } else {
        let summary: RatchetSummary = serde_json::from_str(&raw)?;
        println!("{}", render_ratchet_table(&summary));
    }
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    match real_main().await {
        Ok(code) => code,
        Err(e) => {
            eprintln!("Error: {}", e);
            ExitCode::from(1)
        }
    }
}

async fn real_main() -> Result<ExitCode> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Init { dir } => {
            cmd_init(&dir)?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Models { base_url, filter } => {
            let url = resolve_base_url(base_url);
            let client = LLMClient::new(DEFAULT_MODEL, url, None, None)?;
            let ids = client.list_models().await?;
            let flt = filter.unwrap_or_default().to_ascii_lowercase();
            for id in ids {
                if flt.is_empty() || id.to_ascii_lowercase().contains(&flt) {
                    println!("{}", id);
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Inspect { dir, batch } => {
            cmd_inspect(&dir, batch.as_deref())?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Promote { dir, run_ref } => {
            cmd_promote(&dir, &run_ref, false)?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Evo {
            dir,
            moths,
            concurrency,
            exec_slots,
            moth_turns,
            seed_turns,
            raiser_every,
            macro_every,
            niches,
            seed_from,
            no_diffusion,
            no_biomes,
            code_mode,
            model,
            raiser_model,
            anchor,
            base_url,
            sandbox,
            max_epoch_tokens,
            max_batch_tokens,
            max_wall_s,
            cmd_timeout,
            max_output_lines,
            max_output_chars,
            agents_file,
            skills_dirs,
            mcp_config,
            promote_best,
            json: json_out,
            quiet,
        } => {
            let url = resolve_base_url(base_url);
            let ant_model = resolve_model(model, &url);
            let r_model = raiser_model.unwrap_or_else(|| ant_model.clone());
            let slots = exec_slots.unwrap_or_else(default_exec_slots).max(1);
            let base_llm = LLMClient::new(&ant_model, &url, None, None)?;
            let raiser_llm = base_llm.clone_with_model(&r_model, Some(0.2));

            let cfg = RunConfig {
                max_epochs: 1,
                max_turns_per_epoch: seed_turns.max(moth_turns),
                max_epoch_tokens,
                max_total_tokens: 4_000_000,
                max_wall_s: if max_wall_s > 0 { Some(max_wall_s) } else { None },
                live_workspace: false,
                code_mode,
                breaker: false,
                max_breaker_rounds: 0,
                live_tokens: None,
                sandbox: SandboxConfig {
                    backend: sandbox,
                    image: "python:3.12-slim".to_string(),
                    allow_network: false,
                    cmd_timeout_s: cmd_timeout,
                    max_output_lines,
                    max_output_chars,
                    cpus: 2,
                    memory: "2g".to_string(),
                    exec_slots: Arc::new(Semaphore::new(slots)),
                },
            };

            let project_abs = fs::canonicalize(&dir)?;
            let extra_agents = agents_file.map(|p| expand_tilde(&p));
            let extra_skills: Vec<PathBuf> = skills_dirs.iter().map(|p| expand_tilde(p)).collect();
            let extra_mcp = mcp_config.map(|p| expand_tilde(&p));
            let teaching = load_teaching_bundle(
                &project_abs,
                &project_abs.join("inputs"),
                extra_agents.as_deref(),
                &extra_skills,
                extra_mcp.as_deref(),
            )?;

            let seed_abs = seed_from.map(|p| expand_tilde(&p));
            let summary = run_evolve(
                &project_abs,
                base_llm,
                raiser_llm,
                cfg,
                moths.max(1),
                concurrency.max(1),
                slots,
                moth_turns.max(2),
                seed_turns.max(moth_turns.max(2)),
                raiser_every,
                macro_every,
                niches,
                anchor,
                seed_abs.as_deref(),
                max_batch_tokens,
                promote_best,
                !no_diffusion,
                !no_biomes,
                quiet,
                Some(teaching),
            )
            .await?;

            if promote_best {
                if let Some(ref best_ant) = summary.best_ant_id {
                    cmd_promote(&project_abs, &format!("{}/{}", summary.batch_id, best_ant), json_out)?;
                }
            }

            if json_out {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!();
                println!("{}", render_evolve_table(&summary));
                println!(
                    "\nDetails: {}",
                    project_abs
                        .join("runs")
                        .join(&summary.batch_id)
                        .join("summary.md")
                        .display()
                );
            }

            Ok(if summary.best_ant_id.is_some() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
        Commands::Search {
            dir,
            budget,
            concurrency,
            roots,
            node_turns,
            exec_slots,
            seed_from,
            model,
            base_url,
            sandbox,
            image,
            allow_network,
            temperature,
            max_node_tokens,
            reasoning_effort,
            max_batch_tokens,
            max_wall_s,
            cmd_timeout,
            agents_file,
            skills_dirs,
            promote_best,
            json: json_out,
            quiet,
        } => {
            let url = resolve_base_url(base_url);
            let search_model = resolve_model(model, &url);
            let slots = exec_slots.unwrap_or_else(default_exec_slots).max(1);
            let base_llm = LLMClient::new(&search_model, &url, None, temperature)?
                .with_generation_limits(
                    if max_node_tokens > 0 { Some(max_node_tokens) } else { None },
                    Some(reasoning_effort),
                );

            let cfg = RunConfig {
                max_epochs: 1,
                max_turns_per_epoch: node_turns,
                max_epoch_tokens: 256_000,
                max_total_tokens: 500_000,
                max_wall_s: if max_wall_s > 0 { Some(max_wall_s) } else { None },
                live_workspace: false,
                code_mode: false,
                breaker: false,
                max_breaker_rounds: 0,
                live_tokens: None,
                sandbox: SandboxConfig {
                    backend: sandbox,
                    image,
                    allow_network,
                    cmd_timeout_s: cmd_timeout,
                    max_output_lines: 100,
                    max_output_chars: 6000,
                    cpus: 2,
                    memory: "2g".to_string(),
                    exec_slots: Arc::new(Semaphore::new(slots)),
                },
            };

            let project_abs = fs::canonicalize(&dir)?;
            let extra_agents = agents_file.map(|p| expand_tilde(&p));
            let extra_skills: Vec<PathBuf> = skills_dirs.iter().map(|p| expand_tilde(p)).collect();
            let teaching = load_teaching_bundle(
                &project_abs,
                &project_abs.join("inputs"),
                extra_agents.as_deref(),
                &extra_skills,
                None,
            )?;

            let seed_abs = seed_from.map(|p| expand_tilde(&p));
            let summary = run_search(
                &project_abs,
                base_llm,
                cfg,
                budget.max(1),
                concurrency.max(1),
                roots.max(1),
                seed_abs.as_deref(),
                max_batch_tokens,
                promote_best,
                quiet,
                Some(teaching),
            )
            .await?;

            if json_out {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!();
                println!("{}", render_search_table(&summary));
                println!(
                    "\nDetails: {}",
                    project_abs
                        .join("runs")
                        .join(&summary.batch_id)
                        .join("summary.md")
                        .display()
                );
            }

            Ok(if summary.best_node_id.is_some() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
        Commands::Run {
            dir,
            rounds,
            runs,
            concurrency,
            exec_slots,
            model,
            raiser_model,
            judge_model,
            anchor,
            raiser_turns,
            base_url,
            temperature,
            sandbox,
            image,
            allow_network,
            max_epochs,
            max_turns,
            max_epoch_tokens,
            max_total_tokens,
            max_batch_tokens,
            max_wall_s,
            cmd_timeout,
            max_output_lines,
            max_output_chars,
            agents_file,
            skills_dirs,
            mcp_config,
            live_workspace,
            code_mode,
            breaker,
            no_judge,
            promote_best,
            json: json_out,
            quiet,
        } => {
            let url = resolve_base_url(base_url);
            let chal_model = resolve_model(model, &url);
            let r_model = raiser_model
                .or(judge_model)
                .unwrap_or_else(|| chal_model.clone());

            let slots = exec_slots.unwrap_or_else(default_exec_slots).max(1);
            let base_llm = LLMClient::new(&chal_model, &url, None, temperature)?;
            let raiser_llm = base_llm.clone_with_model(&r_model, Some(0.2));

            let cfg = RunConfig {
                max_epochs,
                max_turns_per_epoch: max_turns,
                max_epoch_tokens,
                max_total_tokens,
                max_wall_s: if max_wall_s > 0 { Some(max_wall_s) } else { None },
                live_workspace,
                code_mode,
                breaker,
                max_breaker_rounds: 1,
                live_tokens: None,
                sandbox: SandboxConfig {
                    backend: sandbox,
                    image,
                    allow_network,
                    cmd_timeout_s: cmd_timeout,
                    max_output_lines,
                    max_output_chars,
                    cpus: 2,
                    memory: "2g".to_string(),
                    exec_slots: Arc::new(Semaphore::new(slots)),
                },
            };

            let project_abs = fs::canonicalize(&dir)?;
            let extra_agents = agents_file.map(|p| expand_tilde(&p));
            let extra_skills: Vec<PathBuf> = skills_dirs.iter().map(|p| expand_tilde(p)).collect();
            let extra_mcp = mcp_config.map(|p| expand_tilde(&p));
            let teaching = load_teaching_bundle(
                &project_abs,
                &project_abs.join("inputs"),
                extra_agents.as_deref(),
                &extra_skills,
                extra_mcp.as_deref(),
            )?;

            let summary = run_ratchet(
                &project_abs,
                base_llm,
                raiser_llm,
                cfg,
                rounds.max(1),
                runs.max(1),
                concurrency.max(1),
                slots,
                temperature,
                !no_judge,
                anchor,
                raiser_turns,
                max_batch_tokens,
                promote_best,
                quiet,
                Some(teaching),
            )
            .await?;

            if promote_best {
                if let Some(ref cref) = summary.champion_ref {
                    cmd_promote(&project_abs, &format!("{}/{}", summary.batch_id, cref), json_out)?;
                }
            }

            if json_out {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!();
                println!("{}", render_ratchet_table(&summary));
                println!(
                    "\nDetails: {}",
                    project_abs
                        .join("runs")
                        .join(&summary.batch_id)
                        .join("summary.md")
                        .display()
                );
            }

            Ok(if summary.champion_ref.is_some() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::{truncate_and_spill, Sandbox};
    use crate::teach::{expand_env, parse_skill_frontmatter};

    #[test]
    fn test_truncate_and_spill() {
        let td = std::env::temp_dir().join(format!("kiln-test-spill-{}", std::process::id()));
        let _ = fs::create_dir_all(&td);
        let spill = td.join("001.log");
        let big: String = (0..200).map(|i| format!("line-{}\n", i)).collect();
        let (out, trunc, nlines, _) = truncate_and_spill(&big, &spill, "/work/.kiln/out/001.log", 20, 2000);
        assert!(trunc);
        assert_eq!(nlines, 200);
        assert!(out.contains("line-0"));
        assert!(out.contains("line-199"));
        assert_eq!(fs::read_to_string(&spill).unwrap(), big);
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn test_skill_frontmatter_and_env_expand() {
        std::env::set_var("KILN_RS_TEST_VAR", "val42");
        assert_eq!(expand_env("Bearer ${KILN_RS_TEST_VAR}!"), "Bearer val42!");

        let td = std::env::temp_dir().join(format!("kiln-test-skill-{}", std::process::id()));
        let sk_dir = td.join("demo-skill");
        fs::create_dir_all(&sk_dir).unwrap();
        let smd = sk_dir.join("SKILL.md");
        fs::write(&smd, "---\nname: demo-skill\ndescription: >\n  Multi-line skill\n  description.\n---\n# Body\n").unwrap();
        let (name, desc) = parse_skill_frontmatter(&smd);
        assert_eq!(name, "demo-skill");
        assert_eq!(desc, "Multi-line skill description.");
        let _ = fs::remove_dir_all(&td);
    }

    #[tokio::test]
    async fn test_sandbox_exec_slots_ro_inputs_and_cwd() {
        let td = std::env::temp_dir().join(format!("kiln-test-sb-{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        let inp = td.join("inputs");
        fs::create_dir_all(&inp).unwrap();
        fs::write(inp.join("spec.md"), "immutable\n").unwrap();

        let cfg = SandboxConfig {
            backend: "local".to_string(),
            image: "python:3.12-slim".to_string(),
            allow_network: false,
            cmd_timeout_s: 30,
            max_output_lines: 60,
            max_output_chars: 4000,
            cpus: 2,
            memory: "2g".to_string(),
            exec_slots: Arc::new(Semaphore::new(4)),
        };
        let mut sb = Sandbox::new(
            cfg,
            &inp,
            &td.join("run/work"),
            &td.join("run/artifacts"),
            Vec::new(),
            Vec::new(),
            None,
            None,
        )
        .unwrap();
        sb.start().await.unwrap();

        let r_ro = sb.exec("echo hacked >> \"$KILN_INPUTS/spec.md\"", None).await;
        assert_ne!(r_ro.exit_code, 0);
        assert_eq!(fs::read_to_string(inp.join("spec.md")).unwrap(), "immutable\n");

        sb.exec("mkdir -p sub && cd sub", None).await;
        let r_pwd = sb.exec("pwd", None).await;
        assert_eq!(r_pwd.exit_code, 0);
        assert!(r_pwd.output.trim().ends_with("/sub"));

        sb.close().await;
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn test_symbol_skeleton_hot_seed() {
        use crate::runner::build_symbol_skeleton;

        let td = std::env::temp_dir().join(format!("kiln-test-sym-{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(
            td.join("kv.py"),
            "import json\n\nclass Store:\n    def get(self, k):\n        pass\n\ndef compact(path):\n    pass\n",
        )
        .unwrap();
        fs::write(
            td.join("lib.rs"),
            "pub struct Engine;\npub async fn run_loop() {}\n",
        )
        .unwrap();
        let skel = build_symbol_skeleton(&td, 2000);
        assert!(skel.contains("kv.py"));
        assert!(skel.contains("L3: class Store:"));
        assert!(skel.contains("L4: def get(self, k):"));
        assert!(skel.contains("L7: def compact(path):"));
        assert!(skel.contains("L1: pub struct Engine;"));
        assert!(skel.contains("L2: pub async fn run_loop() {}"));
        let _ = fs::remove_dir_all(&td);
    }

    #[tokio::test]
    async fn test_1000_concurrent_tasks_bounded_by_exec_slots() {
        // Proves 1,000 Tokio coroutines schedule cleanly over 4 exec_slots in milliseconds!
        let slots = Arc::new(Semaphore::new(4));
        let mut handles = Vec::with_capacity(1000);
        for i in 0..1000usize {
            let s = slots.clone();
            handles.push(tokio::spawn(async move {
                let _p = s.acquire().await.unwrap();
                i * 2
            }));
        }
        let mut sum = 0usize;
        for h in handles {
            sum += h.await.unwrap();
        }
        assert_eq!(sum, 999 * 1000);
    }

    #[test]
    fn test_parse_kiln_score() {
        use crate::runner::parse_kiln_score;
        assert_eq!(parse_kiln_score("PASS\nKILN_SCORE: 14.372\n"), Some(14.372));
        assert_eq!(
            parse_kiln_score("KILN_SCORE: 1.5\nKILN_SCORE: 9.25 extra text\n"),
            Some(9.25)
        );
        assert_eq!(parse_kiln_score("KILN_SCORE: NaN\n"), None);
        assert_eq!(parse_kiln_score("all good"), None);
    }

    #[test]
    fn test_extract_bash_args_script_and_timeout() {
        use crate::llm::extract_bash_args;
        let (s1, t1) = extract_bash_args(&serde_json::json!({"script": "echo hi\nls", "timeout_sec": 900}));
        assert_eq!(s1, "echo hi\nls");
        assert_eq!(t1, Some(600)); // clamped to 600s max
        let (s2, t2) = extract_bash_args(&serde_json::json!({"command": "pwd"}));
        assert_eq!(s2, "pwd");
        assert_eq!(t2, None);
    }

    #[test]
    fn test_dir_source_bytes_ignores_binaries() {
        use crate::evolve::dir_source_bytes;
        let td = std::env::temp_dir().join(format!("kiln-srcbytes-{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(td.join("solver.py"), "print(1)\n").unwrap();
        fs::write(td.join("_fast.so"), vec![0u8; 50_000]).unwrap();
        fs::write(td.join("compiled.pyc"), vec![0u8; 4_000]).unwrap();
        assert_eq!(dir_source_bytes(&td), 9);
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn test_subtask_budget_allocator_prunes_dead_ends() {
        use crate::evolve::{find_composable_pair, pick_subtask, SubTask};
        use std::collections::HashSet;
        let mut tasks = vec![
            SubTask {
                slug: "dead-end".into(),
                title: "Dead".into(),
                target_symbol: "threads".into(),
                owned_paths: Vec::new(),
                time_share_pct: Some(10.0),
                directive: "try threads".into(),
                allocated_ants: 4,
                ants_spent: 2,
                improvements: 0,
                fail_streak: 2,
                best_score: None,
                best_ant_id: None,
                best_artifacts_dir: None,
                base_artifacts_dir: None,
                micro_check: None,
                active: true,
            },
            SubTask {
                slug: "winner-a".into(),
                title: "Kernel".into(),
                target_symbol: "bfs_kernel".into(),
                owned_paths: Vec::new(),
                time_share_pct: Some(55.0),
                directive: "bit-parallel C".into(),
                allocated_ants: 4,
                ants_spent: 1,
                improvements: 1,
                fail_streak: 0,
                best_score: Some(180.0),
                best_ant_id: Some("ant-0005".into()),
                best_artifacts_dir: Some("/tmp/a".into()),
                base_artifacts_dir: None,
                micro_check: None,
                active: true,
            },
            SubTask {
                slug: "winner-b".into(),
                title: "Marshaling".into(),
                target_symbol: "parse_edges".into(),
                owned_paths: Vec::new(),
                time_share_pct: Some(35.0),
                directive: "zero-copy CSR".into(),
                allocated_ants: 4,
                ants_spent: 1,
                improvements: 1,
                fail_streak: 0,
                best_score: Some(140.0),
                best_ant_id: Some("ant-0006".into()),
                best_artifacts_dir: Some("/tmp/b".into()),
                base_artifacts_dir: None,
                micro_check: None,
                active: true,
            },
        ];
        let picked = pick_subtask(&mut tasks).expect("should pick highest-leverage active subtask");
        assert_eq!(picked.slug, "winner-a");
        assert!(!tasks[0].active, "dead-end subtask with fail_streak>=2 should be pruned");

        let mut composed = HashSet::new();
        let pair = find_composable_pair(&tasks, &mut composed).expect("should find orthogonal winners");
        assert_eq!(pair.0.slug, "winner-a");
        assert_eq!(pair.1.slug, "winner-b");
        assert!(
            find_composable_pair(&tasks, &mut composed).is_none(),
            "should not re-compose the same ant pair twice"
        );
    }

    #[test]
    fn test_parse_subtasks_json_validation_and_micro_check_matching() {
        use crate::evolve::parse_subtasks_json;
        let td = std::env::temp_dir().join(format!("kiln-mc-{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();
        fs::write(td.join("marshal_c_lists.sh"), "#!/usr/bin/env bash\necho ok\n").unwrap();

        let broken = r#"{"subtasks": [{"slug": "marshal-c-lists", "directive": "oops"),]}"#;
        assert!(parse_subtasks_json(broken, 4, &td).is_empty());

        let valid = r#"{"subtasks": [{"slug": "marshal-c-lists", "title": "Marshal", "target_symbol": "solve", "time_share_pct": 72.0, "directive": "Use Python.h", "ants": 2}]}"#;
        let parsed = parse_subtasks_json(valid, 4, &td);
        assert_eq!(parsed.len(), 1);
        assert!(parsed[0].micro_check.as_deref().unwrap_or("").ends_with("marshal_c_lists.sh"));
        let _ = fs::remove_dir_all(&td);
    }

    #[tokio::test]
    async fn test_surgical_read_edit_and_js_codemode() {
        use crate::tools::{exec_edit_file, exec_js_eval, exec_read_file};
        let td = std::env::temp_dir().join(format!("kiln-v06-tools-{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        let inp = td.join("inputs");
        let work = td.join("work");
        let arts = td.join("artifacts");
        fs::create_dir_all(&inp).unwrap();
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&arts).unwrap();
        fs::write(inp.join("spec.md"), "readonly\n").unwrap();
        fs::write(arts.join("app.ts"), "export const x = 1;\nexport const y = 2;\n").unwrap();

        let cfg = SandboxConfig {
            backend: "local".to_string(),
            image: "python:3.12-slim".to_string(),
            allow_network: false,
            cmd_timeout_s: 30,
            max_output_lines: 60,
            max_output_chars: 4000,
            cpus: 2,
            memory: "2g".to_string(),
            exec_slots: Arc::new(Semaphore::new(4)),
        };
        let mut sb = Sandbox::new(cfg, &inp, &work, &arts, Vec::new(), Vec::new(), None, None).unwrap();
        sb.start().await.unwrap();

        let r = exec_read_file(&serde_json::json!({"path": "$KILN_ARTIFACTS/app.ts"}), &sb, &work, &arts, &inp, None, false).await;
        assert_eq!(r.exit_code, 0);
        assert!(r.output.contains("1: export const x = 1;"));

        let e_ro = exec_edit_file(&serde_json::json!({"path": "$KILN_INPUTS/spec.md", "target": "readonly", "replacement": "hacked"}), &sb, &work, &arts, &inp, None, false).await;
        assert_ne!(e_ro.exit_code, 0, "edit_file must refuse read-only inputs/");

        let e_ok = exec_edit_file(&serde_json::json!({"path": "$KILN_ARTIFACTS/app.ts", "target": "x = 1", "replacement": "x = 42"}), &sb, &work, &arts, &inp, None, false).await;
        assert_eq!(e_ok.exit_code, 0);
        assert!(fs::read_to_string(arts.join("app.ts")).unwrap().contains("x = 42"));

        // Non-unique target MUST be rejected unless replace_all: true!
        let e_amb = exec_edit_file(&serde_json::json!({"path": "$KILN_ARTIFACTS/app.ts", "target": "export const", "replacement": "const"}), &sb, &work, &arts, &inp, None, false).await;
        assert_ne!(e_amb.exit_code, 0, "edit_file must reject ambiguous non-unique target by default");

        if crate::sandbox::which("node").is_some() {
            let j = exec_js_eval(
                &serde_json::json!({"code": "const hits = kiln.grep('x = 42', kiln.env.artifacts); kiln.edit('$KILN_ARTIFACTS/app.ts', 'y = 2', 'y = 99'); return {count: hits.length, files: kiln.files()};"}),
                &sb,
                &work,
                1,
            )
            .await;
            assert_eq!(j.exit_code, 0, "js_eval failed: {}", j.output);
            assert!(j.output.contains("\"count\": 1"));
            assert!(fs::read_to_string(arts.join("app.ts")).unwrap().contains("y = 99"));
        }

        sb.close().await;
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn test_three_way_merge_disjoint_and_git_merge_file() {
        use crate::tools::three_way_merge;
        let td = std::env::temp_dir().join(format!("kiln-v06-merge-{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        let base = td.join("base");
        let ours = td.join("ours");
        let theirs = td.join("theirs");
        let dst = td.join("dst");
        for d in [&base, &ours, &theirs] {
            fs::create_dir_all(d).unwrap();
        }
        // Common base
        fs::write(base.join("shared.ts"), "fn a() { return 1; }\n\n\n\nfn b() { return 2; }\n").unwrap();
        fs::write(base.join("audio.ts"), "export const vol = 0.5;\n").unwrap();
        // Ours edits top of shared.ts
        fs::write(ours.join("shared.ts"), "fn a() { return 10; }\n\n\n\nfn b() { return 2; }\n").unwrap();
        fs::write(ours.join("audio.ts"), "export const vol = 0.5;\n").unwrap();
        // Theirs edits bottom of shared.ts + edits disjoint audio.ts + adds new particles.ts
        fs::write(theirs.join("shared.ts"), "fn a() { return 1; }\n\n\n\nfn b() { return 20; }\n").unwrap();
        fs::write(theirs.join("audio.ts"), "export const vol = 0.9;\n").unwrap();
        fs::write(theirs.join("particles.ts"), "export const emit = true;\n").unwrap();

        let rep = three_way_merge(Some(&base), &ours, &theirs, &dst).unwrap();
        assert!(rep.copied_disjoint.contains(&"audio.ts".to_string()));
        assert!(rep.copied_disjoint.contains(&"particles.ts".to_string()));
        assert!(rep.clean_merged.contains(&"shared.ts".to_string()));
        assert!(rep.conflicts.is_empty());
        let merged = fs::read_to_string(dst.join("shared.ts")).unwrap();
        assert!(merged.contains("return 10;") && merged.contains("return 20;"));
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn test_species_nursery_pareto_simplicity_and_paradigms() {
        use crate::evolve::{
            pareto_frontier, parse_paradigms_json, select_active_species, ArchiveEntry, Species,
        };
        use std::collections::HashSet;

        let mk = |id: &str, score: f64, bytes: u64| ArchiveEntry {
            niche: format!("opt:{}", id),
            lineage: "opt".into(),
            size_bucket: "compact".into(),
            ant_id: id.into(),
            generation: 1,
            checks_passed: 1,
            checks_total: 1,
            score: Some(score),
            check_time_s: 1.0,
            artifact_bytes: bytes,
            artifacts_dir: format!("/tmp/{}", id),
            parent_a: None,
            parent_b: None,
        };

        let a_fast_big = mk("ant-1", 1200.0, 12_000);
        let b_simple_mid = mk("ant-2", 600.0, 1_500); // Pareto-undominated (much simpler!)
        let c_dominated = mk("ant-3", 500.0, 8_000);  // Dominated by b_simple_mid (slower & larger!)
        let front = pareto_frontier(&[a_fast_big.clone(), b_simple_mid.clone(), c_dominated.clone()]);
        let ids: HashSet<String> = front.iter().map(|e| e.ant_id.clone()).collect();
        assert!(ids.contains("ant-1"));
        assert!(ids.contains("ant-2"));
        assert!(!ids.contains("ant-3"), "slower+larger entry must be dominated");

        let mut sp = vec![
            Species {
                id: "sp-01".into(),
                name: "incumbent".into(),
                paradigm_brief: "big C".into(),
                thesis: "big C".into(),
                champion: Some(a_fast_big),
                subtasks: Vec::new(),
                profile_md: String::new(),
                last_profiled_ant_id: None,
                last_profiled_score: None,
                composed_pairs: HashSet::new(),
                nursery_waves_left: 0,
                ants_spent: 6,
                waves_without_gain: 1, // plateaued!
                prev_wave_score: Some(1200.0),
                velocity: 0.01,
                distilled_ant_id: None,
                retired: false,
            },
            Species {
                id: "sp-02".into(),
                name: "clean-room".into(),
                paradigm_brief: "simple math".into(),
                thesis: "simple math".into(),
                champion: Some(b_simple_mid),
                subtasks: Vec::new(),
                profile_md: String::new(),
                last_profiled_ant_id: None,
                last_profiled_score: None,
                composed_pairs: HashSet::new(),
                nursery_waves_left: 1, // protected nursery!
                ants_spent: 1,
                waves_without_gain: 0,
                prev_wave_score: Some(600.0),
                velocity: 0.0,
                distilled_ant_id: None,
                retired: false,
            },
        ];
        // Protected nursery MUST win over mature incumbent!
        assert_eq!(select_active_species(&sp, &ids), Some(1));
        // Even after nursery finishes, Pareto-simpler non-stalled sp-02 beats plateaued sp-01!
        sp[1].nursery_waves_left = 0;
        assert_eq!(select_active_species(&sp, &ids), Some(1));

        let parsed = parse_paradigms_json(
            r#"```json
            {"paradigms": [{"name": "spectral-fft", "brief": "Use Cole-Hopf FFT"}, {"name": "minimal", "brief": "20-line closed form"}]}
            ```"#,
            3,
        );
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].0, "spectral-fft");
    }

    #[test]
    fn test_openrouter_reasoning_and_default_model() {
        use crate::llm::{parse_response, resolve_model, OPENROUTER_BASE_URL, OPENROUTER_DEFAULT_MODEL};
        assert_eq!(
            resolve_model(None, OPENROUTER_BASE_URL),
            OPENROUTER_DEFAULT_MODEL
        );
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "reasoning": "step 1 -> step 2",
                    "reasoning_details": [{"type": "reasoning.text", "text": "step 1"}]
                }
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        });
        let resp = parse_response(&raw, &[]).unwrap();
        assert_eq!(resp.raw_message["reasoning"], "step 1 -> step 2");
        assert!(resp.raw_message["reasoning_details"].is_array());
    }

    #[test]
    fn test_structural_diffusion_and_spec_audit_v08() {
        use crate::evolve::parse_spec_audit_verdict;
        use crate::tools::apply_structural_diffusion;

        let (ok1, _) = parse_spec_audit_verdict("VERDICT: PASS\nREASON: Legit C SIMD kernel.");
        assert!(ok1);
        let (ok2, reason2) = parse_spec_audit_verdict(
            "VERDICT: CHEAT\nREASON: Returns np.zeros((nv, 2)) instead of Voronoi vertices.",
        );
        assert!(!ok2);
        assert!(reason2.contains("np.zeros"));

        let td = std::env::temp_dir().join(format!("kiln-v08-diff-{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        let src = td.join("src");
        let dst = td.join("dst");
        fs::create_dir_all(&src).unwrap();
        fs::write(
            src.join("engine.py"),
            "import math\n\ndef alpha(x):\n    a = x + 1\n    b = a * 2\n    c = b - 3\n    d = c * c\n    return d\n\ndef beta(y):\n    u = y + 2\n    v = u * 3\n    w = v - 4\n    z = w * w\n    return z\n",
        )
        .unwrap();
        fs::write(src.join("stale.so"), b"ELF").unwrap();

        let rep = apply_structural_diffusion(&src, &dst, 0.50, 42).unwrap();
        assert_eq!(rep.total_blocks, 2);
        assert_eq!(rep.masked_blocks.len(), 1);
        assert!(!dst.join("stale.so").exists(), "stale binary must be purged");
        let out = fs::read_to_string(dst.join("engine.py")).unwrap();
        assert!(out.contains("import math"));
        assert!(out.contains("def alpha(x):") && out.contains("def beta(y):"));
        assert!(out.contains("[DIFFUSION MASK t=0.50:"));
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn test_atomic_promote_and_strict_host_credential_binding() {
        use crate::sandbox::promote_tree_atomic;
        let td = std::env::temp_dir().join(format!("kiln-v081-prom-{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        let old_dir = td.join("artifacts");
        let new_dir = td.join("winner");
        fs::create_dir_all(&old_dir).unwrap();
        fs::create_dir_all(&new_dir).unwrap();
        fs::write(old_dir.join("v.txt"), "old").unwrap();
        fs::write(new_dir.join("v.txt"), "new").unwrap();
        promote_tree_atomic(&new_dir, &old_dir).unwrap();
        assert_eq!(fs::read_to_string(old_dir.join("v.txt")).unwrap(), "new");
        let _ = fs::remove_dir_all(&td);

        use crate::llm::worker_tool_schemas;
        let default_tools = worker_tool_schemas(false);
        let names: Vec<&str> = default_tools
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert_eq!(names, vec!["bash", "read_file", "edit_file"]);
        let cm_tools = worker_tool_schemas(true);
        assert_eq!(cm_tools.as_array().unwrap().len(), 4);
    }

    #[test]
    fn test_cli_search_subcommand_parsing() {
        let cli = Cli::try_parse_from([
            "kiln",
            "search",
            ".",
            "--budget",
            "45",
            "-j",
            "8",
            "--roots",
            "6",
            "--sandbox",
            "local",
            "--promote-best",
            "--json",
        ])
        .expect("kiln search CLI flags should parse");
        match cli.command {
            Commands::Search {
                budget,
                concurrency,
                roots,
                sandbox,
                promote_best,
                json,
                ..
            } => {
                assert_eq!(budget, 45);
                assert_eq!(concurrency, 8);
                assert_eq!(roots, 6);
                assert_eq!(sandbox, "local");
                assert!(promote_best);
                assert!(json);
            }
            _ => panic!("expected Commands::Search"),
        }
    }
}
