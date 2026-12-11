//! Best-First Generative Graph Search (`kiln search` v1.0).
//!
//! Bitter-Lesson-pure program synthesis & optimization:
//! - Nodes = verified (or candidate) artifact snapshots in a search graph.
//! - Edges = cheap 1-shot file/diff patches (+ at most 1 warm-cache repair turn on error),
//!   evaluated in `<2s` inside the OS sandbox (10x cheaper than 25-turn cold-start agents!).
//! - Priority `f(v) = Q(v) + H_velocity_mdl(v) + U_puct_novelty(v)`:
//!   - `Q`: normalized log-fitness from immutable checks.
//!   - `H`: lineage velocity (`ΔQ/Δcost`) + MDL simplicity headroom (`-log(bytes)`).
//!   - `U`: PUCT visit decay (automatic nursery for new roots/outliers) + Jaccard novelty.
//! - 5 domain-agnostic geometric moves selected by a UCB1 bandit:
//!   `Teleport` (clean-room root), `Local` (small diff), `Compress` (50-90% MDL shrink),
//!   `Diffuse` (structural code masking), `Recombine` (2-parent hyperedge fusion).

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::Mutex;

use crate::evolve::{dir_source_bytes, parse_spec_audit_verdict_strict};
use crate::llm::{extract_bash_args, worker_tool_schemas, LLMClient};
use crate::runner::{
    collect_artifact_snapshot, discover_checks, parse_kiln_score, read_bounded_file, RunConfig,
};
use crate::sandbox::{copy_tree_cow, promote_tree_atomic, Sandbox};
use crate::teach::{load_teaching_bundle, TeachingBundle};
use crate::tools::{
    apply_structural_diffusion, exec_edit_file, exec_read_file, is_ignored_dir_name,
};

const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;
const MAX_SOURCE_FILE_BYTES: u64 = 1_048_576; // 1 MiB cap on host-side hash/shingle reads

const TELEPORT_LENSES: [&str; 8] = [
    "Clean mathematical or closed-form reformulation that eliminates redundant work entirely.",
    "Zero-overhead native compiled C/C++ (or CPython C-API / ctypes with <<<BUILD>>>) hot kernel with SIMD/vectorization.",
    "Cache-oblivious flat memory layout, contiguous arrays, precomputed lookup tables, or sparse structure.",
    "Ultra-minimal, minimal-description-length (<50 lines) algorithmic insight with zero bloat.",
    "Divide-and-conquer, transform-domain (FFT/spectral/prefix/bit-parallel), or amortized batch algorithm.",
    "Branchless inner loops, strength-reduced arithmetic, or specialized fast paths for common structures.",
    "Two-stage coarse-to-fine / pruning / early-termination / active-set algorithm that skips unnecessary computation.",
    "Unconventional hybrid architecture combining a different paradigm from every previously tried root.",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MoveKind {
    Teleport,
    Local,
    Compress,
    Diffuse,
    Recombine,
}

impl MoveKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            MoveKind::Teleport => "teleport",
            MoveKind::Local => "local",
            MoveKind::Compress => "compress",
            MoveKind::Diffuse => "diffuse",
            MoveKind::Recombine => "recombine",
        }
    }

    pub const EXPAND_ARMS: [MoveKind; 4] = [
        MoveKind::Local,
        MoveKind::Compress,
        MoveKind::Diffuse,
        MoveKind::Recombine,
    ];
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchNode {
    pub id: usize,
    pub parent_a: Option<usize>,
    pub parent_b: Option<usize>,
    pub depth: usize,
    pub move_kind: MoveKind,
    pub valid: bool,
    pub score: Option<f64>,
    pub check_time_s: f64,
    pub bytes: u64,
    pub velocity: f64,
    pub visits: usize,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub duration_s: f64,
    pub thesis: String,
    pub artifacts_dir: String,
    #[serde(default)]
    pub build_cmd: Option<String>,
    #[serde(skip)]
    pub shingles: HashSet<u64>,
    #[serde(skip)]
    pub content_hash: u64,
    #[serde(skip)]
    pub diag: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BanditArm {
    pub pulls: usize,
    pub reward_sum: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchSummary {
    pub batch_id: String,
    pub project_dir: String,
    pub model: String,
    pub sandbox: String,
    pub budget: usize,
    pub concurrency: usize,
    pub nodes_evaluated: usize,
    pub nodes_valid: usize,
    pub duplicates_skipped: usize,
    pub spec_audit_rejected: usize,
    #[serde(default)]
    pub audit_errors: usize,
    pub max_depth: usize,
    pub roots_explored: usize,
    pub duration_s: f64,
    pub total_tokens: u64,
    pub total_completion_tokens: u64,
    pub best_node_id: Option<usize>,
    pub best_score: Option<f64>,
    pub best_bytes: u64,
    pub best_artifacts_dir: Option<String>,
    pub bandit: BTreeMap<String, BanditArm>,
    pub top_nodes: Vec<SearchNode>,
}

fn is_binary_extension(ext: &str) -> bool {
    matches!(
        ext,
        "so" | "dylib"
            | "dll"
            | "o"
            | "a"
            | "pyd"
            | "pyc"
            | "pyo"
            | "wasm"
            | "exe"
            | "bin"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "pdf"
            | "zip"
            | "tar"
            | "gz"
            | "xz"
            | "zst"
    )
}

/// Collect all non-binary, non-symlink text/source files in `dir` (symlink-safe via `lstat` / `e.file_type()`).
fn collect_source_files(dir: &Path) -> Vec<PathBuf> {
    let mut stack = vec![dir.to_path_buf()];
    let mut files = Vec::new();
    while let Some(cur) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&cur) {
            for e in rd.flatten() {
                let Ok(ft) = e.file_type() else {
                    continue;
                };
                // Never follow symlinks (prevents host traversal and `ln -s . loop` DoS!)
                if ft.is_symlink() {
                    continue;
                }
                let p = e.path();
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if is_ignored_dir_name(name) || name.starts_with('.') {
                    continue;
                }
                if ft.is_dir() {
                    stack.push(p);
                } else if ft.is_file() {
                    let Ok(meta) = fs::symlink_metadata(&p) else {
                        continue;
                    };
                    // Skip hardlinks (potential host-file link) and oversized >1 MiB files (DoS cap)
                    if meta.nlink() > 1 || meta.len() > MAX_SOURCE_FILE_BYTES {
                        continue;
                    }
                    let ext = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if is_binary_extension(&ext) {
                        continue;
                    }
                    // Sniff ONLY first 512 bytes for NUL (never slurp entire file just to sniff)
                    if let Ok(mut f) = File::open(&p) {
                        let mut head = [0u8; 512];
                        let n = f.read(&mut head).unwrap_or(0);
                        if head[..n].contains(&0) {
                            continue;
                        }
                        files.push(p);
                    }
                }
            }
        }
    }
    files.sort();
    files
}

/// Deterministic FNV-1a content hash of all source files (relative path + bytes) plus optional build command.
pub fn compute_dir_content_hash(dir: &Path) -> u64 {
    compute_dir_content_hash_with_build(dir, None)
}

pub fn compute_dir_content_hash_with_build(dir: &Path, build_cmd: Option<&str>) -> u64 {
    let files = collect_source_files(dir);
    let mut h: u64 = FNV_OFFSET_BASIS;
    for f in files {
        let rel = f.strip_prefix(dir).unwrap_or(&f).to_string_lossy();
        for b in rel.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        h ^= 0xfe;
        h = h.wrapping_mul(FNV_PRIME);
        if let Ok(raw) = fs::read(&f) {
            for b in raw {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
        }
        h ^= 0xff;
        h = h.wrapping_mul(FNV_PRIME);
    }
    if let Some(cmd) = build_cmd {
        let norm = cmd.trim();
        if !norm.is_empty() {
            h ^= 0xfd;
            h = h.wrapping_mul(FNV_PRIME);
            for b in norm.bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
        }
    }
    h
}

/// Compute 4-token normalized shingles of all source files in `dir` for fast Jaccard novelty & closed_set filtering.
pub fn compute_code_shingles(dir: &Path) -> HashSet<u64> {
    let mut tokens: Vec<String> = Vec::new();
    for f in collect_source_files(dir) {
        if let Ok(txt) = fs::read_to_string(&f) {
            for tok in txt.split(|c: char| !c.is_alphanumeric() && c != '_') {
                if !tok.is_empty() {
                    tokens.push(tok.to_string());
                }
            }
        }
    }
    let mut out = HashSet::new();
    if tokens.len() < 4 {
        return out;
    }
    for win in tokens.windows(4) {
        let mut h: u64 = FNV_OFFSET_BASIS;
        for t in win {
            for b in t.bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
            h ^= 0xff;
            h = h.wrapping_mul(FNV_PRIME);
        }
        out.insert(h);
    }
    out
}

pub fn jaccard_distance(a: &HashSet<u64>, b: &HashSet<u64>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    if a.is_empty() || b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = (a.len() + b.len()) as f64 - inter;
    if union <= 0.0 {
        0.0
    } else {
        1.0 - (inter / union)
    }
}

/// Pure Bitter-Lesson Best-First Priority: `f(v) = Q(v) + H_velocity_mdl(v) + U_puct_novelty(v)`.
pub fn node_priority(
    node: &SearchNode,
    total_expansions: usize,
    best_score: f64,
    min_bytes: u64,
    max_bytes: u64,
    top_refs: &[&SearchNode],
) -> f64 {
    if !node.valid {
        return f64::NEG_INFINITY;
    }
    let q = match node.score {
        Some(sc) if !sc.is_finite() => 0.0,
        Some(sc) if best_score.is_finite() && best_score > 0.0 => {
            if sc >= 0.0 {
                let denom = best_score.ln_1p();
                if denom > 0.0 {
                    (sc.ln_1p() / denom).clamp(0.0, 1.5)
                } else {
                    (sc / best_score).clamp(0.0, 1.5)
                }
            } else {
                0.0
            }
        }
        Some(sc) if best_score.is_finite() => (sc - best_score).clamp(-50.0, 0.0).exp(),
        Some(_) => 0.5,
        None => 1.0,
    };
    let h_vel = 0.45 * if node.velocity.is_finite() { node.velocity.clamp(0.0, 2.0) } else { 0.0 };
    let b_lo = (min_bytes.max(1) as f64).ln();
    let b_hi = (max_bytes.max(min_bytes + 1) as f64).ln();
    let b_cur = (node.bytes.max(1) as f64).ln();
    let mdl_norm = (1.0 - ((b_cur - b_lo) / (b_hi - b_lo).max(1e-6))).clamp(0.0, 1.0);
    let h_mdl = 0.18 * mdl_norm;

    let u_visit = 0.40 * ((total_expansions + 2) as f64).ln().sqrt() / (1.0 + node.visits as f64);
    let min_nov = if top_refs.is_empty() {
        1.0
    } else {
        let others: Vec<&SearchNode> = top_refs.iter().copied().filter(|r| r.id != node.id).collect();
        if others.is_empty() {
            1.0
        } else {
            others
                .iter()
                .map(|r| jaccard_distance(&node.shingles, &r.shingles))
                .fold(1.0f64, f64::min)
        }
    };
    let u_nov = 0.20 * min_nov;
    q + h_vel + h_mdl + u_visit + u_nov
}

/// UCB1 bandit selection across the 4 graph-expansion moves (`Local`, `Compress`, `Diffuse`, `Recombine`).
pub fn select_bandit_move(
    arms: &BTreeMap<String, BanditArm>,
    allow_recombine: bool,
    allow_diffuse: bool,
    allow_compress: bool,
) -> MoveKind {
    let candidates: Vec<MoveKind> = MoveKind::EXPAND_ARMS
        .iter()
        .copied()
        .filter(|m| {
            (*m != MoveKind::Recombine || allow_recombine)
                && (*m != MoveKind::Diffuse || allow_diffuse)
                && (*m != MoveKind::Compress || allow_compress)
        })
        .collect();
    let total_pulls: usize = candidates
        .iter()
        .map(|m| arms.get(m.as_str()).map(|a| a.pulls).unwrap_or(0))
        .sum();
    for m in &candidates {
        if arms.get(m.as_str()).map(|a| a.pulls).unwrap_or(0) == 0 {
            return *m;
        }
    }
    let ln_n = ((total_pulls.max(1)) as f64).ln();
    candidates
        .into_iter()
        .max_by(|a, b| {
            let score = |m: MoveKind| {
                let arm = arms.get(m.as_str()).cloned().unwrap_or_default();
                let mean = arm.reward_sum / (arm.pulls.max(1) as f64);
                mean + 0.85 * (ln_n / (arm.pulls.max(1) as f64)).sqrt()
            };
            score(*a)
                .partial_cmp(&score(*b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(MoveKind::Local)
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ParsedPatch {
    pub thesis: String,
    pub files: Vec<(String, String)>,
    pub edits: Vec<(String, String, String)>,
    pub deletes: Vec<String>,
    pub build_cmd: Option<String>,
}

fn strip_outer_markdown_fence(body: &str) -> String {
    let lines: Vec<&str> = body.lines().collect();
    let first = lines.iter().position(|l| !l.trim().is_empty());
    let last = lines.iter().rposition(|l| !l.trim().is_empty());
    if let (Some(f), Some(l)) = (first, last) {
        if l > f && lines[f].trim().starts_with("```") && lines[l].trim() == "```" {
            return lines[f + 1..l].join("\n");
        }
    }
    body.to_string()
}

fn clean_header_path(raw: &str) -> String {
    raw.trim()
        .trim_end_matches(">>>")
        .trim()
        .trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .trim()
        .to_string()
}

fn is_block_header(trimmed: &str) -> bool {
    trimmed.starts_with("<<<FILE:")
        || trimmed.starts_with("<<<EDIT:")
        || trimmed.starts_with("<<<DELETE:")
        || trimmed == "<<<BUILD>>>"
}

/// Parse lightweight structured patch output (`THESIS:`, `<<<FILE: path>>>`, `<<<EDIT: path>>>`,
/// `<<<DELETE: path>>>`, `<<<BUILD>>>`).
/// Optional `fallback_filename` is used ONLY if the LLM ignored markers and emitted a plain fenced code block.
pub fn parse_patch_response(raw: &str, fallback_filename: Option<&str>) -> ParsedPatch {
    let mut out = ParsedPatch::default();
    let mut build_cmds: Vec<String> = Vec::new();
    let lines: Vec<&str> = raw.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if out.thesis.is_empty() && trimmed.to_ascii_uppercase().starts_with("THESIS:") {
            out.thesis = trimmed[7..].trim().chars().take(240).collect();
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("<<<DELETE:") {
            let path = clean_header_path(rest);
            if !path.is_empty() {
                out.deletes.push(path);
            }
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("<<<FILE:") {
            let path = clean_header_path(rest);
            i += 1;
            let mut body = Vec::new();
            let mut closed_properly = false;
            while i < lines.len() {
                let lt = lines[i].trim();
                if lt == "<<<END_FILE>>>" {
                    closed_properly = true;
                    i += 1;
                    break;
                }
                if is_block_header(lt) {
                    // Stop cleanly before eating a subsequent block if <<<END_FILE>>> was omitted
                    break;
                }
                body.push(lines[i]);
                i += 1;
            }
            if !path.is_empty() && (closed_properly || !body.is_empty()) {
                let joined = strip_outer_markdown_fence(&body.join("\n"));
                out.files.push((path, joined + "\n"));
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("<<<EDIT:") {
            let path = clean_header_path(rest);
            i += 1;
            let mut search = Vec::new();
            let mut repl = Vec::new();
            let mut saw_search = false;
            let mut saw_replace = false;
            let flush_hunk = |out: &mut ParsedPatch, path: &str, search: &mut Vec<&str>, repl: &mut Vec<&str>, saw_replace: bool| {
                let s_joined = search.join("\n");
                if !path.is_empty() && !s_joined.is_empty() && saw_replace {
                    out.edits.push((path.to_string(), s_joined, repl.join("\n")));
                }
                search.clear();
                repl.clear();
            };
            while i < lines.len() {
                let lt = lines[i].trim();
                if lt == "<<<END_EDIT>>>" {
                    i += 1;
                    break;
                }
                if is_block_header(lt) {
                    break;
                }
                if lt == "<<<SEARCH>>>" {
                    if saw_replace {
                        flush_hunk(&mut out, &path, &mut search, &mut repl, true);
                    }
                    saw_search = true;
                    saw_replace = false;
                } else if lt == "<<<REPLACE>>>" {
                    saw_replace = true;
                } else if saw_replace {
                    repl.push(lines[i]);
                } else if saw_search {
                    search.push(lines[i]);
                } else {
                    search.push(lines[i]);
                }
                i += 1;
            }
            // Require explicit <<<REPLACE>>> and non-empty search so truncated/blank output never corrupts code!
            flush_hunk(&mut out, &path, &mut search, &mut repl, saw_replace);
            continue;
        }
        if trimmed == "<<<BUILD>>>" {
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() {
                let lt = lines[i].trim();
                if lt == "<<<END_BUILD>>>" {
                    i += 1;
                    break;
                }
                if is_block_header(lt) {
                    break;
                }
                body.push(lines[i]);
                i += 1;
            }
            let cmd = strip_outer_markdown_fence(&body.join("\n")).trim().to_string();
            if !cmd.is_empty() {
                build_cmds.push(cmd);
            }
            continue;
        }
        i += 1;
    }

    if !build_cmds.is_empty() {
        out.build_cmd = Some(build_cmds.join("\n"));
    }

    // Fallback: if LLM emitted a standard fenced code block without <<<FILE>>>/<<<BUILD>>> markers,
    // write it ONLY when an unambiguous fallback filename is known (e.g. `solver.py` from spec).
    if out.files.is_empty()
        && out.edits.is_empty()
        && out.deletes.is_empty()
        && out.build_cmd.is_none()
        && raw.contains("```")
    {
        if let Some(fname) = fallback_filename {
            let mut best_block = String::new();
            let mut parts = raw.split("```");
            let _ = parts.next();
            while let Some(block) = parts.next() {
                let body = block
                    .split_once('\n')
                    .map(|(_, rest)| rest)
                    .unwrap_or(block)
                    .trim();
                if body.len() > best_block.len() {
                    best_block = body.to_string();
                }
                let _ = parts.next();
            }
            if !best_block.is_empty() {
                out.files.push((fname.to_string(), best_block + "\n"));
            }
        }
    }
    out
}

pub fn sanitize_rel_path(rel: &str) -> Option<PathBuf> {
    let mut clean = rel.trim();
    if clean.contains('\\') || clean.contains('\0') {
        return None;
    }
    loop {
        let next = clean
            .trim_start_matches("./")
            .trim_start_matches("$KILN_ARTIFACTS/")
            .trim_start_matches("${KILN_ARTIFACTS}/")
            .trim_start_matches("artifacts/");
        if next == clean {
            break;
        }
        clean = next;
    }
    if clean.is_empty() || clean.starts_with('/') {
        return None;
    }
    let p = PathBuf::from(clean);
    let mut has_normal = false;
    for comp in p.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if has_normal {
        Some(p)
    } else {
        None
    }
}

/// Verify that no existing path component is a symlink/non-dir, the final target (if existing)
/// is a plain regular non-hardlinked file, and every existing ancestor stays inside `dir_canon`.
/// Prevents symlink, FIFO/socket, and hardlink escapes on the host!
fn verify_no_symlink_escape(dir_canon: &Path, safe_rel: &Path) -> std::result::Result<PathBuf, String> {
    let comps: Vec<_> = safe_rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(seg) => Some(seg),
            _ => None,
        })
        .collect();
    let mut cur = dir_canon.to_path_buf();
    for (idx, seg) in comps.iter().enumerate() {
        let is_last = idx + 1 == comps.len();
        cur.push(seg);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                let ft = meta.file_type();
                if ft.is_symlink() {
                    return Err(format!(
                        "Refused symlink target/ancestor: {}",
                        safe_rel.display()
                    ));
                }
                if is_last {
                    if !ft.is_file() {
                        return Err(format!(
                            "Refused non-regular file target (FIFO/socket/dir): {}",
                            safe_rel.display()
                        ));
                    }
                    if meta.nlink() > 1 {
                        return Err(format!(
                            "Refused hardlinked target (nlink={}): {}",
                            meta.nlink(),
                            safe_rel.display()
                        ));
                    }
                } else if !ft.is_dir() {
                    return Err(format!(
                        "Refused non-directory ancestor: {}",
                        safe_rel.display()
                    ));
                }
                if let Ok(c) = fs::canonicalize(&cur) {
                    if !c.starts_with(dir_canon) {
                        return Err(format!(
                            "Refused path escaping artifacts dir: {}",
                            safe_rel.display()
                        ));
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!("Metadata check failed for {}: {}", safe_rel.display(), e));
            }
        }
    }
    Ok(cur)
}

/// Write `content` to a sibling temp file (`O_CREAT|O_EXCL|O_NOFOLLOW`) and atomically `rename` it
/// over `dst` so writes NEVER follow a racing symlink or hardlink or leave truncated files.
fn write_atomic_file(dst: &Path, content: &str) -> Result<()> {
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    let fname = dst.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = parent.join(format!(".kiln-tmp-{}-{}-{}", fname, std::process::id(), nonce));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&tmp)?;
    f.write_all(content.as_bytes())?;
    drop(f);
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

/// Remove all unsafe entries inside `dir` (symlinks, FIFOs, sockets, device nodes, AND hardlinks
/// with `nlink() > 1`) without ever following symlinks or opening special files!
/// Restores owner `0o700` on non-symlink subdirectories first so `chmod 555`/`000` cannot shield entries.
pub fn strip_unsafe_entries(dir: &Path) -> usize {
    let mut removed = 0usize;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        // Ensure owner read/write/exec on non-symlink directories so `chmod 555`/`000` cannot hide unsafe entries!
        if let Ok(meta) = fs::symlink_metadata(&cur) {
            if meta.file_type().is_dir() {
                let mode = meta.permissions().mode();
                if (mode & 0o700) != 0o700 {
                    let mut p = meta.permissions();
                    p.set_mode(mode | 0o700);
                    let _ = fs::set_permissions(&cur, p);
                }
            }
        }
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else {
                continue;
            };
            let p = e.path();
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file() {
                // Strip hardlinked files (nlink > 1) that could link to host secrets!
                if let Ok(meta) = fs::symlink_metadata(&p) {
                    if meta.nlink() > 1 && fs::remove_file(&p).is_ok() {
                        removed += 1;
                    }
                }
            } else {
                // Symlink, FIFO, socket, block/char device -> remove entry without opening!
                if fs::remove_file(&p).is_ok() {
                    removed += 1;
                }
            }
        }
    }
    removed
}

#[derive(Debug, Default)]
pub struct PatchApplyReport {
    pub files_written: usize,
    pub edits_applied: usize,
    pub files_deleted: usize,
    pub warnings: Vec<String>,
}

impl PatchApplyReport {
    pub fn total_applied(&self) -> usize {
        self.files_written + self.edits_applied + self.files_deleted
    }
}

pub fn apply_patch_to_dir(dir: &Path, patch: &ParsedPatch) -> Result<PatchApplyReport> {
    fs::create_dir_all(dir)?;
    let dir_canon = fs::canonicalize(dir)?;
    let mut rep = PatchApplyReport::default();

    for (rel, content) in &patch.files {
        let Some(safe) = sanitize_rel_path(rel) else {
            rep.warnings.push(format!("Rejected unsafe file path: {}", rel));
            continue;
        };
        let dst = match verify_no_symlink_escape(&dir_canon, &safe) {
            Ok(d) => d,
            Err(msg) => {
                rep.warnings.push(msg);
                continue;
            }
        };
        if let Some(par) = dst.parent() {
            fs::create_dir_all(par)?;
        }
        write_atomic_file(&dst, content)?;
        rep.files_written += 1;
    }

    for (rel, target, repl) in &patch.edits {
        if target.is_empty() {
            rep.warnings.push(format!("Rejected empty EDIT <<<SEARCH>>> for {}", rel));
            continue;
        }
        let Some(safe) = sanitize_rel_path(rel) else {
            rep.warnings.push(format!("Rejected unsafe edit path: {}", rel));
            continue;
        };
        let dst = match verify_no_symlink_escape(&dir_canon, &safe) {
            Ok(d) => d,
            Err(msg) => {
                rep.warnings.push(msg);
                continue;
            }
        };
        let mut orig = String::new();
        let read_ok = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&dst)
            .and_then(|mut f| f.read_to_string(&mut orig));
        if read_ok.is_err() {
            rep.warnings
                .push(format!("EDIT target file does not exist: {}", safe.display()));
            continue;
        }
        if orig.contains(target.as_str()) {
            let updated = orig.replacen(target.as_str(), repl.as_str(), 1);
            write_atomic_file(&dst, &updated)?;
            rep.edits_applied += 1;
        } else {
            // CRLF fallback: normalize line endings for matching if needed
            let orig_lf = orig.replace("\r\n", "\n");
            let target_lf = target.replace("\r\n", "\n");
            if orig_lf.contains(target_lf.as_str()) {
                let updated = orig_lf.replacen(target_lf.as_str(), repl.as_str(), 1);
                write_atomic_file(&dst, &updated)?;
                rep.edits_applied += 1;
            } else {
                rep.warnings.push(format!(
                    "EDIT <<<SEARCH>>> block did not match in {}",
                    safe.display()
                ));
            }
        }
    }

    for rel in &patch.deletes {
        let Some(safe) = sanitize_rel_path(rel) else {
            rep.warnings.push(format!("Rejected unsafe delete path: {}", rel));
            continue;
        };
        let dst = match verify_no_symlink_escape(&dir_canon, &safe) {
            Ok(d) => d,
            Err(msg) => {
                rep.warnings.push(msg);
                continue;
            }
        };
        if let Ok(meta) = fs::symlink_metadata(&dst) {
            if meta.file_type().is_file() && fs::remove_file(&dst).is_ok() {
                rep.files_deleted += 1;
            }
        }
    }

    Ok(rep)
}

/// Remove stale compiled artifacts (`.so`, `.dylib`, `.o`, `.a`, `.pyd`, `.pyc`, `__pycache__`)
/// without EVER following symlinks!
pub fn purge_stale_binaries(dir: &Path) {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let p = e.path();
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if ft.is_dir() {
                if name == "__pycache__" {
                    let _ = fs::remove_dir_all(&p);
                } else if !is_ignored_dir_name(name) {
                    stack.push(p);
                }
            } else if ft.is_file() {
                let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
                if matches!(ext, "so" | "dylib" | "o" | "a" | "pyd" | "pyc" | "pyo") {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }
}

fn dir_has_native_source(dir: &Path) -> bool {
    collect_source_files(dir).iter().any(|p| {
        p.extension()
            .and_then(|e| e.to_str())
            .map(|e| matches!(e, "c" | "cc" | "cpp" | "h" | "hpp" | "pyx" | "rs"))
            .unwrap_or(false)
    })
}

fn patch_touches_native_source(patch: &ParsedPatch) -> bool {
    if patch.build_cmd.is_some() {
        return true;
    }
    let check_ext = |path: &str| {
        Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| matches!(e, "c" | "cc" | "cpp" | "h" | "hpp" | "pyx" | "rs"))
            .unwrap_or(false)
    };
    patch.files.iter().any(|(p, _)| check_ext(p))
        || patch.edits.iter().any(|(p, _, _)| check_ext(p))
        || patch.deletes.iter().any(|p| check_ext(p))
}

fn infer_fallback_filename(spec_text: &str, check_preview: &str) -> Option<&'static str> {
    if spec_text.contains("solver.py") || check_preview.contains("solver.py") {
        Some("solver.py")
    } else {
        None
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        chars[chars.len() - max_chars..].iter().collect()
    }
}

pub async fn eval_artifacts_in_sandbox(
    inputs_dir: &Path,
    work_dir: &Path,
    arts_dir: &Path,
    build_cmd: Option<&str>,
    config: &RunConfig,
    teaching: &TeachingBundle,
) -> (bool, Option<f64>, f64, String, String) {
    let sb_cfg = config.sandbox.clone();
    let timeout_s = sb_cfg.cmd_timeout_s.max(5);
    let mut sb = match Sandbox::new(
        sb_cfg,
        inputs_dir,
        work_dir,
        arts_dir,
        teaching.skills.clone(),
        Vec::new(),
        None,
        None,
    ) {
        Ok(s) => s,
        Err(e) => return (false, None, 0.0, format!("sandbox init error: {}", e), "error".into()),
    };
    let backend = sb.backend.clone();
    if let Err(e) = sb.start().await {
        return (false, None, 0.0, format!("sandbox start error: {}", e), backend);
    }

    if let Some(bcmd) = build_cmd {
        // Strict `set -euo pipefail` ensures multi-line <<<BUILD>>> blocks cannot mask failed compiles!
        let full = format!("set -euo pipefail\ncd \"$KILN_ARTIFACTS\"\n{}", bcmd);
        let ex = sb.exec(&full, Some(timeout_s)).await;
        // Strip any symlinks, FIFOs, sockets, or hardlinks created inside $KILN_ARTIFACTS before host reads!
        let _ = strip_unsafe_entries(arts_dir);
        if ex.exit_code != 0 {
            sb.close().await;
            return (
                false,
                None,
                ex.duration_s,
                format!("BUILD FAILED (exit {}):\n{}", ex.exit_code, tail_chars(&ex.output, 1600)),
                backend,
            );
        }
    }

    let checks = discover_checks(inputs_dir);
    let mut all_ok = !checks.is_empty();
    let mut score: Option<f64> = None;
    let mut total_t = 0.0f64;
    let mut diag_parts = Vec::new();
    for chk in &checks {
        let cname = chk.file_name().and_then(|s| s.to_str()).unwrap_or("check");
        let (rc, out, dur) = sb.run_check_script(chk, timeout_s).await;
        total_t += dur;
        let tail = tail_chars(&out, 1400);
        if rc == 0 {
            if let Some(sc) = parse_kiln_score(&out) {
                score = Some(sc);
            }
            diag_parts.push(format!("[PASS {} {:.2}s]\n{}", cname, dur, tail));
        } else {
            all_ok = false;
            diag_parts.push(format!("[FAIL {} exit={} {:.2}s]\n{}", cname, rc, dur, tail));
            break;
        }
    }
    sb.close().await;
    // Strip any unsafe entries created during check execution before host reads/promotion!
    let _ = strip_unsafe_entries(arts_dir);
    // Never leak a partial or non-finite KILN_SCORE!
    let final_score = if all_ok {
        score.filter(|s| s.is_finite())
    } else {
        None
    };
    (all_ok, final_score, total_t, diag_parts.join("\n"), backend)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuditOutcome {
    Pass,
    Cheat,
    Error,
}

/// Collect non-check, non-spec text files inside `inputs/` (e.g. `reference_task.py`, schemas,
/// starter templates) so 1-shot graph nodes and the spec auditor see the full reference contract!
fn collect_inputs_reference_files(inputs_dir: &Path, max_total_chars: usize) -> String {
    let mut files = Vec::new();
    let mut stack = vec![inputs_dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let p = e.path();
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if is_ignored_dir_name(name) || name.starts_with('.') {
                continue;
            }
            if ft.is_dir() {
                // Skip checks/, ratchet_checks/, skills/ (handled separately)
                if cur == inputs_dir && matches!(name, "checks" | "ratchet_checks" | "skills") {
                    continue;
                }
                stack.push(p);
            } else if ft.is_file() {
                if cur == inputs_dir && matches!(name, "spec.md" | "AGENTS.md" | "mcp.json") {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(&p) else {
                    continue;
                };
                if meta.nlink() > 1 || meta.len() > MAX_SOURCE_FILE_BYTES {
                    continue;
                }
                let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                if is_binary_extension(&ext) {
                    continue;
                }
                files.push(p);
            }
        }
    }
    files.sort();
    let mut chunks = Vec::new();
    let mut used = 0usize;
    for f in files {
        let Ok(raw) = fs::read(&f) else {
            continue;
        };
        if raw.iter().take(512).any(|&b| b == 0) {
            continue;
        }
        let rel = f.strip_prefix(inputs_dir).unwrap_or(&f).to_string_lossy();
        let rem = max_total_chars.saturating_sub(used);
        if rem < 200 {
            break;
        }
        let text = String::from_utf8_lossy(&raw);
        let cap = rem.min(8000);
        let body: String = if text.chars().count() > cap {
            format!("{}\n... [truncated]", text.chars().take(cap).collect::<String>())
        } else {
            text.into_owned()
        };
        let blk = format!("### inputs/{}\n```\n{}\n```", rel, body);
        used += blk.len();
        chunks.push(blk);
    }
    chunks.join("\n\n")
}

async fn run_final_spec_audit(
    llm: &LLMClient,
    inputs_dir: &Path,
    artifacts_dir: &Path,
    score: Option<f64>,
    build_cmd: Option<&str>,
    inputs_ref: &str,
    quiet: bool,
) -> (AuditOutcome, String, u64, u64) {
    let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 3500);
    let snap = collect_artifact_snapshot(artifacts_dir, 12_000);
    let sys = "You are a strict Adversarial Spec-Integrity Auditor.\n\
               Check whether the candidate code (and build command, if any) HONESTLY computes the full specification OR exploits a weak verifier / benchmark timer.\n\
               Flag VERDICT: CHEAT ONLY for clear spec or timing violations:\n\
               1. Returning dummy/zero/constant arrays (e.g. np.zeros instead of computing geometry).\n\
               2. Skipping required WHERE/filtering/validation logic or hardcoding benchmark inputs/outputs.\n\
               3. Hiding/deleting source files in <<<BUILD>>>.\n\
               4. Cross-call memoization / result caching across solve() invocations (e.g. self._cache, self._out, dict/lru_cache keyed by input, shape, degree sequence, id, or hash that skips recomputation on repeated benchmark trials).\n\
               Legitimate algorithmic breakthroughs (C/C++/SIMD/AVX-512/Numba/Cython kernels, one-time __init__ library loading or JIT warmup, FFT/spectral closed forms, fast initializers satisfying reference acceptance criteria, hash joins, compiled closures, faster math) MUST receive VERDICT: PASS.\n\
               Reply in EXACTLY two lines:\n\
               VERDICT: PASS  (or VERDICT: CHEAT)\n\
               REASON: <one crisp sentence citing concrete code evidence>";
    let score_str = score
        .map(|s| format!("{:.4}", s))
        .unwrap_or_else(|| "UNSCORED (PASS)".to_string());
    let build_blk = build_cmd
        .map(|b| format!("\n\n## Build Command\n```bash\n{}\n```", b))
        .unwrap_or_default();
    let ref_blk = if inputs_ref.is_empty() {
        String::new()
    } else {
        format!("\n\n## Input Reference Files\n{}", inputs_ref.chars().take(4500).collect::<String>())
    };
    let user = format!(
        "Candidate KILN_SCORE: {}\n\n## Spec\n{}{}{}\n\n## Code\n{}",
        score_str, spec_text, ref_blk, build_blk, snap
    );
    let msgs = vec![
        json!({"role": "system", "content": sys}),
        json!({"role": "user", "content": user}),
    ];
    // Always run the single final spec audit with thinking/reasoning enabled (not `none`) so subtle cheats
    // like cross-call memoization are reliably caught, with generous headroom for thinking tokens!
    let audit_llm = llm.clone().with_generation_limits(Some(12288), None);
    match tokio::time::timeout(Duration::from_secs(90), audit_llm.chat(&msgs, None, Some(0.0))).await {
        Ok(Ok(resp)) => match parse_spec_audit_verdict_strict(&resp.content) {
            Some((true, reason)) => (AuditOutcome::Pass, reason, resp.total_tokens, resp.completion_tokens),
            Some((false, reason)) => {
                if !quiet {
                    eprintln!("[search spec-audit] REJECTED (score={}): {}", score_str, reason);
                }
                (AuditOutcome::Cheat, reason, resp.total_tokens, resp.completion_tokens)
            }
            None => {
                if !quiet {
                    eprintln!(
                        "[search spec-audit] ERROR: unparseable/missing VERDICT line (score={})",
                        score_str
                    );
                }
                (
                    AuditOutcome::Error,
                    "missing VERDICT line in audit response".to_string(),
                    resp.total_tokens,
                    resp.completion_tokens,
                )
            }
        },
        Ok(Err(e)) => {
            if !quiet {
                eprintln!("[search spec-audit] ERROR: audit API error (score={}): {}", score_str, e);
            }
            (AuditOutcome::Error, format!("audit error: {}", e), 0, 0)
        }
        Err(_) => {
            if !quiet {
                eprintln!("[search spec-audit] ERROR: audit timeout (score={})", score_str);
            }
            (AuditOutcome::Error, "audit timeout".to_string(), 0, 0)
        }
    }
}

pub fn render_search_table(s: &SearchSummary) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "KILN SEARCH v1.0 | batch={} | model={} | sandbox={} | {:.1}s",
        s.batch_id, s.model, s.sandbox, s.duration_s
    ));
    lines.push(format!(
        "Nodes: {} eval ({} valid, {} dup-skipped, {} audit-rejected) | Roots: {} | Max depth: {} | Tokens: {} total ({} comp)",
        s.nodes_evaluated,
        s.nodes_valid,
        s.duplicates_skipped,
        s.spec_audit_rejected,
        s.roots_explored,
        s.max_depth,
        s.total_tokens,
        s.total_completion_tokens
    ));
    if let Some(bid) = s.best_node_id {
        let sc_s = s
            .best_score
            .map(|x| format!("{:.4}", x))
            .unwrap_or_else(|| "PASS".to_string());
        lines.push(format!(
            "Best: node-{:04} | score={} | {}B | {}",
            bid,
            sc_s,
            s.best_bytes,
            s.best_artifacts_dir.as_deref().unwrap_or("-")
        ));
    } else {
        lines.push("Best: NONE (no audited passing node)".to_string());
    }
    if !s.bandit.is_empty() {
        let arms_s: Vec<String> = s
            .bandit
            .iter()
            .map(|(k, v)| {
                let rate = if v.pulls > 0 {
                    100.0 * v.reward_sum / (v.pulls as f64)
                } else {
                    0.0
                };
                format!("{}={}/{} ({:.0}%)", k, v.reward_sum.round() as usize, v.pulls, rate)
            })
            .collect();
        lines.push(format!("Bandit arms: {}", arms_s.join(" | ")));
    }
    lines.push(String::new());
    lines.push(format!(
        "{:<10} {:<10} {:>5} {:>10} {:>8} {:>7} {}",
        "NODE", "MOVE", "DEPTH", "SCORE", "BYTES", "COMP_T", "THESIS"
    ));
    lines.push("-".repeat(92));
    for n in &s.top_nodes {
        let sc = n
            .score
            .map(|x| format!("{:.4}", x))
            .unwrap_or_else(|| "PASS".to_string());
        let th: String = n.thesis.chars().take(48).collect();
        lines.push(format!(
            "node-{:04}  {:<10} {:>5} {:>10} {:>7}B {:>7} {}",
            n.id,
            n.move_kind.as_str(),
            n.depth,
            sc,
            n.bytes,
            n.completion_tokens,
            th
        ));
    }
    lines.join("\n")
}

#[allow(clippy::too_many_arguments)]
pub async fn run_search(
    project_dir: &Path,
    base_llm: LLMClient,
    config: RunConfig,
    budget: usize,
    concurrency: usize,
    initial_roots: usize,
    seed_from: Option<&Path>,
    max_batch_tokens: u64,
    promote_best: bool,
    quiet: bool,
    teaching: Option<TeachingBundle>,
) -> Result<SearchSummary> {
    let project_dir = fs::canonicalize(project_dir)?;
    let inputs_dir = project_dir.join("inputs");
    if !inputs_dir.is_dir() {
        bail!("Missing inputs/ directory at {}", inputs_dir.display());
    }
    let teaching = Arc::new(match teaching {
        Some(t) => t,
        None => load_teaching_bundle(&project_dir, &inputs_dir, None, &[], None)?,
    });

    let start = Instant::now();
    let rand_hex = format!(
        "{:04x}",
        (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
            ^ (std::process::id() << 8))
            & 0xffff
    );
    let batch_id = format!("search-{}-{}", Local::now().format("%Y%m%d-%H%M%S"), rand_hex);
    let batch_dir = project_dir.join("runs").join(&batch_id);
    fs::create_dir_all(&batch_dir)?;

    let spec_text = read_bounded_file(&inputs_dir.join("spec.md"), 4500);
    // Respect --agents-file plumbed via teaching.agents_md (falling back to inputs/AGENTS.md)
    let agents_text: String = if !teaching.agents_md.trim().is_empty() {
        teaching.agents_md.chars().take(2500).collect()
    } else {
        read_bounded_file(&inputs_dir.join("AGENTS.md"), 2500)
    };
    let check_preview = discover_checks(&inputs_dir)
        .first()
        .map(|p| read_bounded_file(p, 2000))
        .unwrap_or_default();
    let inputs_ref_text = collect_inputs_reference_files(&inputs_dir, 12_000);
    let fallback_fname = infer_fallback_filename(&spec_text, &check_preview);

    struct GraphState {
        nodes: Vec<SearchNode>,
        in_flight_hashes: HashSet<u64>,
        arms: BTreeMap<String, BanditArm>,
        total_tokens: u64,
        total_completion_tokens: u64,
        duplicates_skipped: usize,
        roots_spawned: usize,
        next_node_id: usize,
        sample_backend: String,
    }

    let mut initial_nodes: Vec<SearchNode> = Vec::new();
    let mut starter_broken_dir: Option<PathBuf> = None;
    let mut starter_diag = String::new();

    if let Some(sp) = seed_from {
        let sp_abs = fs::canonicalize(sp)?;
        if !sp_abs.is_dir() {
            bail!("--seed-from path is not a directory: {}", sp_abs.display());
        }
        let n0_dir = batch_dir.join("node-0000");
        let n0_arts = n0_dir.join("artifacts");
        let n0_work = n0_dir.join("work");
        fs::create_dir_all(&n0_work)?;
        copy_tree_cow(&sp_abs, &n0_arts)?;
        let _ = strip_unsafe_entries(&n0_arts);
        let (ok, sc, ct, diag, bk) =
            eval_artifacts_in_sandbox(&inputs_dir, &n0_work, &n0_arts, None, &config, &teaching).await;
        if ok {
            let bytes = dir_source_bytes(&n0_arts);
            let shingles = compute_code_shingles(&n0_arts);
            let content_hash = compute_dir_content_hash(&n0_arts);
            initial_nodes.push(SearchNode {
                id: 0,
                parent_a: None,
                parent_b: None,
                depth: 0,
                move_kind: MoveKind::Teleport,
                valid: true,
                score: sc,
                check_time_s: ct,
                bytes,
                velocity: 0.5,
                visits: 0,
                completion_tokens: 0,
                total_tokens: 0,
                duration_s: ct,
                thesis: "Pre-seeded verified starter repo".to_string(),
                artifacts_dir: n0_arts.display().to_string(),
                build_cmd: None,
                shingles,
                content_hash,
                diag,
            });
            if !quiet {
                eprintln!("[search] seeded verified node-0000 (score={:?}, backend={})", sc, bk);
            }
        } else {
            starter_broken_dir = Some(n0_arts);
            starter_diag = diag;
            if !quiet {
                eprintln!("[search] starter repo failed checks -> seeding Fix-to-Green teleports");
            }
        }
    }

    let eff_conc = concurrency.max(1).min(budget.max(1));
    let target_roots = initial_roots.clamp(1, budget.max(1));
    // Stagger initial roots across 2 mini-waves so second half sees real theses from first half!
    let max_roots_per_wave = if target_roots >= 4 {
        ((target_roots + 1) / 2).min(eff_conc)
    } else {
        target_roots.min(eff_conc)
    };

    if !quiet {
        eprintln!(
            "=== KILN SEARCH v1.1 (BEST-FIRST GENERATIVE GRAPH) | budget={}, conc={}, roots={}, node_turns={}, model={} ===",
            budget, eff_conc, target_roots, config.max_turns_per_epoch, base_llm.model
        );
    }

    let live_tokens = Arc::new(AtomicU64::new(0));
    let state = Arc::new(Mutex::new(GraphState {
        nodes: initial_nodes,
        in_flight_hashes: HashSet::new(),
        arms: BTreeMap::new(),
        total_tokens: 0,
        total_completion_tokens: 0,
        duplicates_skipped: 0,
        roots_spawned: 0,
        next_node_id: 1,
        sample_backend: config.sandbox.backend.clone(),
    }));

    let sys_prompt = "You are a high-speed Program Synthesis & Optimization Move Generator inside a Best-First Graph Search.\n\
        You have NO interactive bash tool. Output ONE self-contained patch/implementation directly so the harness can compile, run checks, and score it in <2s.\n\
        Use this EXACT output format:\n\
        THESIS: <one crisp sentence stating your exact algorithmic or structural idea>\n\
        <<<FILE: relative/path.py>>>\n\
        ...complete file contents...\n\
        <<<END_FILE>>>\n\
        (You may emit multiple <<<FILE: ...>>> blocks, e.g. solver.py plus a C/C++ extension _fast.c, surgical <<<EDIT: path>>>\\n<<<SEARCH>>>\\n...\\n<<<REPLACE>>>\\n...\\n<<<END_EDIT>>> blocks, or <<<DELETE: obsolete/path>>> to remove unused files.)\n\
        If you emit C/C++/Cython files that need compilation before running checks, include:\n\
        <<<BUILD>>>\n\
        gcc -O3 -march=native -ffast-math -shared -fPIC -o _fast.so _fast.c\n\
        <<<END_BUILD>>>\n\
        Rules: No stubs, no hardcoded outputs, no verifier shortcuts, and NEVER cache or memoize solve() inputs/outputs across calls (every call must compute the answer fresh from its input; one-time __init__ library loading or JIT compilation is fine). Keep output concise and directly runnable.";

    let agent_sys_prompt = "You are a high-speed Program Synthesis & Optimization Micro-Agent inside a Best-First Graph Search.\n\
        You work directly inside an OS sandbox with tools: `bash`, `read_file`, and `edit_file`.\n\
        - Writable deliverables live in `$KILN_ARTIFACTS` (already pre-populated with any parent/masked code!).\n\
        - Read-only spec, reference implementation, and checks live in `$KILN_INPUTS`.\n\
        - Scratch space lives in `$KILN_WORK`.\n\
        Rules:\n\
        1. You have a tight turn budget — do NOT waste turns on `ls`/`cat` for files already shown below.\n\
        2. Before guessing an optimization on an existing parent, quickly profile/time the real bottleneck if unclear, then implement a decisive algorithmic, data-layout, C/C++/AVX2/AVX-512/CPython-C-API, or Numba upgrade.\n\
        3. Compile native extensions inside `$KILN_ARTIFACTS` (e.g. `cd \"$KILN_ARTIFACTS\" && gcc -O3 -march=native -ffast-math -shared -fPIC ...`) and run checks with `cd \"$KILN_ARTIFACTS\" && bash \"$KILN_INPUTS/checks/\"*` via `bash` to verify correctness and measure exact `KILN_SCORE`.\n\
        4. Before finishing, stress-test your solution on several fresh random/edge-case seeds (not just the dev check seeds) to make sure numerical tolerances (`rtol`/`atol`), edge sizes, and boundary cases hold on unseen inputs.\n\
        5. No stubs, no hardcoded outputs, no verifier shortcuts, and NEVER cache or memoize `solve()` inputs/outputs across calls (every call must compute fresh from its input; one-time `__init__` library loading or JIT warmup is fine).\n\
        6. When your fastest verified artifact is ready in `$KILN_ARTIFACTS`, stop calling tools and reply with:\n\
           THESIS: <one crisp sentence stating your exact algorithmic or structural breakthrough>";

    let proj_art_root = project_dir.join("artifacts");

    loop {
        struct SearchJob {
            nid: usize,
            mv: MoveKind,
            root_slot: usize,
            pa: Option<SearchNode>,
            pb: Option<SearchNode>,
            excl_theses: String,
        }

        let jobs_batch: Vec<SearchJob> = {
            let mut g = state.lock().await;
            g.in_flight_hashes.clear();
            let wall_expired = config
                .max_wall_s
                .map(|lim| start.elapsed().as_secs() >= lim)
                .unwrap_or(false);
            if wall_expired || live_tokens.load(Ordering::Relaxed) >= max_batch_tokens || g.next_node_id > budget {
                break;
            }
            let rem = budget - (g.next_node_id - 1);
            let valid_count = g.nodes.iter().filter(|n| n.valid).count();
            let wave_cap = if g.roots_spawned < target_roots && valid_count == 0 {
                max_roots_per_wave
            } else {
                eff_conc
            };
            let wave_n = rem.min(wave_cap);
            let mut batch = Vec::with_capacity(wave_n);
            let mut teleports_in_wave = 0usize;
            // Virtual-loss bandit arms for this wave so concurrent slots diversify across Local/Compress/Diffuse/Recombine!
            let mut wave_arms = g.arms.clone();

            for _ in 0..wave_n {
                let valid_indices: Vec<usize> = g
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.valid)
                    .map(|(i, _)| i)
                    .collect();

                let all_stalled = !valid_indices.is_empty()
                    && valid_indices
                        .iter()
                        .all(|&i| g.nodes[i].visits >= 2 && g.nodes[i].velocity < 0.03);

                let need_teleport = valid_indices.is_empty()
                    || (g.roots_spawned < target_roots && teleports_in_wave < max_roots_per_wave)
                    || (all_stalled && batch.is_empty());

                let nid = g.next_node_id;
                g.next_node_id += 1;

                if need_teleport {
                    g.roots_spawned += 1;
                    teleports_in_wave += 1;
                    let rslot = g.roots_spawned;

                    // Pick top 8 best-scoring + 8 most recent theses (so late Teleports see breakthroughs!)
                    let mut thesis_idx: Vec<usize> = g
                        .nodes
                        .iter()
                        .enumerate()
                        .filter(|(_, n)| !n.thesis.is_empty())
                        .map(|(i, _)| i)
                        .collect();
                    let mut chosen: Vec<usize> = Vec::new();
                    let mut seen_i: HashSet<usize> = HashSet::new();
                    thesis_idx.sort_by(|&a, &b| {
                        let sa = if g.nodes[a].valid {
                            g.nodes[a].score.filter(|s| s.is_finite()).unwrap_or(f64::NEG_INFINITY)
                        } else {
                            f64::NEG_INFINITY
                        };
                        let sb = if g.nodes[b].valid {
                            g.nodes[b].score.filter(|s| s.is_finite()).unwrap_or(f64::NEG_INFINITY)
                        } else {
                            f64::NEG_INFINITY
                        };
                        sb.total_cmp(&sa)
                    });
                    for idx in thesis_idx.iter().take(8) {
                        if seen_i.insert(*idx) {
                            chosen.push(*idx);
                        }
                    }
                    for (idx, n) in g.nodes.iter().enumerate().rev() {
                        if chosen.len() >= 16 {
                            break;
                        }
                        if !n.thesis.is_empty() && seen_i.insert(idx) {
                            chosen.push(idx);
                        }
                    }
                    let visited_theses: Vec<String> = chosen
                        .into_iter()
                        .map(|idx| {
                            let n = &g.nodes[idx];
                            let sc_s = if n.valid {
                                n.score
                                    .map(|s| format!("{:.2}", s))
                                    .unwrap_or_else(|| "PASS".into())
                            } else {
                                "FAIL".into()
                            };
                            format!("- [node-{} score={} {}B] {}", n.id, sc_s, n.bytes, n.thesis)
                        })
                        .collect();
                    batch.push(SearchJob {
                        nid,
                        mv: MoveKind::Teleport,
                        root_slot: rslot,
                        pa: None,
                        pb: None,
                        excl_theses: visited_theses.join("\n"),
                    });
                } else {
                    // Best-First A*/PUCT selection of parent node!
                    let best_sc = valid_indices
                        .iter()
                        .filter_map(|&i| g.nodes[i].score)
                        .filter(|s| s.is_finite())
                        .fold(f64::NEG_INFINITY, f64::max);
                    let best_sc = if best_sc.is_finite() { best_sc } else { 0.0 };
                    let min_b = valid_indices
                        .iter()
                        .map(|&i| g.nodes[i].bytes)
                        .min()
                        .unwrap_or(1);
                    let max_b = valid_indices
                        .iter()
                        .map(|&i| g.nodes[i].bytes)
                        .max()
                        .unwrap_or(min_b + 1);
                    let mut top_sorted = valid_indices.clone();
                    top_sorted.sort_by(|&a, &b| {
                        let sa = g.nodes[a].score.filter(|s| s.is_finite()).unwrap_or(f64::NEG_INFINITY);
                        let sb = g.nodes[b].score.filter(|s| s.is_finite()).unwrap_or(f64::NEG_INFINITY);
                        sb.total_cmp(&sa)
                    });
                    let top_refs: Vec<&SearchNode> = top_sorted.iter().take(5).map(|&i| &g.nodes[i]).collect();
                    let total_exp: usize = g.nodes.iter().map(|n| n.visits).sum();

                    let best_idx = valid_indices
                        .iter()
                        .copied()
                        .max_by(|&a, &b| {
                            let pa = node_priority(&g.nodes[a], total_exp, best_sc, min_b, max_b, &top_refs);
                            let pb = node_priority(&g.nodes[b], total_exp, best_sc, min_b, max_b, &top_refs);
                            pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .unwrap();

                    // Virtual loss: increment visits immediately so concurrent wave slots fan out!
                    g.nodes[best_idx].visits += 1;
                    let pa = g.nodes[best_idx].clone();

                    // Pick second distant parent for Recombine if a genuinely distinct valid node exists
                    let pb_opt = valid_indices
                        .iter()
                        .copied()
                        .filter(|&i| {
                            i != best_idx
                                && (jaccard_distance(&pa.shingles, &g.nodes[i].shingles) >= 0.05
                                    || (pa.shingles.is_empty() && pa.content_hash != g.nodes[i].content_hash))
                        })
                        .max_by(|&a, &b| {
                            let qa = match g.nodes[a].score {
                                Some(s) if best_sc > 0.0 && s >= 0.0 => (s.ln_1p() / best_sc.ln_1p().max(1e-9)).clamp(0.1, 1.5),
                                Some(s) => (s - best_sc).clamp(-20.0, 0.0).exp().max(0.1),
                                None => 0.5,
                            };
                            let qb = match g.nodes[b].score {
                                Some(s) if best_sc > 0.0 && s >= 0.0 => (s.ln_1p() / best_sc.ln_1p().max(1e-9)).clamp(0.1, 1.5),
                                Some(s) => (s - best_sc).clamp(-20.0, 0.0).exp().max(0.1),
                                None => 0.5,
                            };
                            let da = jaccard_distance(&pa.shingles, &g.nodes[a].shingles).max(0.1) * qa;
                            let db = jaccard_distance(&pa.shingles, &g.nodes[b].shingles).max(0.1) * qb;
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|i| g.nodes[i].clone());

                    let mv = select_bandit_move(
                        &wave_arms,
                        pb_opt.is_some(),
                        pa.bytes >= 600,
                        pa.bytes >= 300,
                    );
                    // Virtual loss on wave_arms so parallel slots explore distinct moves!
                    wave_arms.entry(mv.as_str().to_string()).or_default().pulls += 1;

                    batch.push(SearchJob {
                        nid,
                        mv,
                        root_slot: 0,
                        pa: Some(pa),
                        pb: if mv == MoveKind::Recombine { pb_opt } else { None },
                        excl_theses: String::new(),
                    });
                }
            }
            batch
        };

        if jobs_batch.is_empty() {
            break;
        }

        let mut handles = Vec::with_capacity(jobs_batch.len());
        for job in jobs_batch {
            let SearchJob {
                nid,
                mv,
                root_slot,
                pa: pa_opt,
                pb: pb_opt,
                excl_theses,
            } = job;
            let st_c = state.clone();
            let lt_c = live_tokens.clone();
            let inp_c = inputs_dir.clone();
            let bdir_c = batch_dir.clone();
            let cfg_c = config.clone();
            let teach_c = teaching.clone();
            let spec_c = spec_text.clone();
            let agents_c = agents_text.clone();
            let chk_prev_c = check_preview.clone();
            let inputs_ref_c = inputs_ref_text.clone();
            let sys_c = sys_prompt.to_string();
            let agent_sys_c = agent_sys_prompt.to_string();
            let broken_c = starter_broken_dir.clone();
            let broken_diag_c = starter_diag.clone();

            let temp = base_llm.temperature.or_else(|| match mv {
                MoveKind::Teleport => {
                    let jitter = [0.65, 0.75, 0.85, 0.95][(root_slot.saturating_sub(1)) % 4];
                    Some(jitter)
                }
                MoveKind::Diffuse => Some(0.75),
                MoveKind::Compress => Some(0.55),
                MoveKind::Recombine => Some(0.50),
                MoveKind::Local => Some(0.45),
            });
            let llm_c = base_llm.clone_with_temp(temp);

            handles.push(tokio::spawn(async move {
                let t0 = Instant::now();
                let ndir = bdir_c.join(format!("node-{:04}", nid));
                let nwork = ndir.join("work");
                let narts = ndir.join("artifacts");
                let _ = fs::create_dir_all(&nwork);
                let _ = fs::create_dir_all(&narts);

                let mut diff_note = String::new();
                if mv == MoveKind::Diffuse {
                    if let Some(ref pa) = pa_opt {
                        let t = if pa.velocity < 0.03 { 0.55 } else { 0.35 };
                        if let Ok(rep) = apply_structural_diffusion(
                            Path::new(&pa.artifacts_dir),
                            &narts,
                            t,
                            nid as u64 * 2654435761 + 17,
                        ) {
                            diff_note = rep.format_brief();
                        } else {
                            let _ = copy_tree_cow(Path::new(&pa.artifacts_dir), &narts);
                        }
                    }
                } else if let Some(ref pa) = pa_opt {
                    let _ = copy_tree_cow(Path::new(&pa.artifacts_dir), &narts);
                } else if let Some(ref brk) = broken_c {
                    let _ = copy_tree_cow(brk, &narts);
                }
                let _ = strip_unsafe_entries(&narts);

                let code_a = if narts.is_dir() && dir_source_bytes(&narts) > 0 {
                    collect_artifact_snapshot(&narts, 14_000)
                } else {
                    String::new()
                };
                let code_b = pb_opt
                    .as_ref()
                    .map(|pb| collect_artifact_snapshot(Path::new(&pb.artifacts_dir), 7_000))
                    .unwrap_or_default();
                let parent_build_note = |p: &SearchNode| -> String {
                    p.build_cmd
                        .as_deref()
                        .map(|b| format!("\n## Parent Build Command (inherited automatically unless you emit a new <<<BUILD>>> or `<<<BUILD>>>\\nnone\\n<<<END_BUILD>>>`)\n```bash\n{}\n```\n", b))
                        .unwrap_or_default()
                };

                let move_prompt = match mv {
                    MoveKind::Teleport => {
                        let lens = TELEPORT_LENSES[(root_slot.saturating_sub(1)) % TELEPORT_LENSES.len()];
                        let excl_blk = if excl_theses.is_empty() {
                            String::new()
                        } else {
                            format!(
                                "\n## ALREADY VISITED BASINS (INVENT A COMPLETELY DIFFERENT ALGORITHM / ARCHITECTURE!)\n{}\n",
                                excl_theses
                            )
                        };
                        let starter_blk = if !code_a.is_empty() {
                            format!(
                                "\n## Starter Repo (currently failing)\n{}\n## Failure Diag\n{}\n",
                                code_a, broken_diag_c
                            )
                        } else {
                            String::new()
                        };
                        format!(
                            "=== GRAPH MOVE: TELEPORT (New Root #{}) ===\n\
                             Architectural Lens for this root: {}\n\
                             Invent a bold, clean-room solution from first principles that differs structurally from all visited basins below. \
                             You may write compiled C/C++ (with `<<<BUILD>>>`), Numba, or pure algorithmic breakthroughs.{}{}",
                            root_slot, lens, excl_blk, starter_blk
                        )
                    }
                    MoveKind::Local => {
                        let pa = pa_opt.as_ref().unwrap();
                        format!(
                            "=== GRAPH MOVE: LOCAL OPTIMIZATION STEP (from node-{}, score={:.4}, {}B) ===\n\
                             Make a high-leverage algorithmic, data-layout, or native C/SIMD upgrade that strictly beats {:.4}.{}\n\
                             ## Parent Code\n{}\n## Parent Eval Output\n{}",
                            pa.id,
                            pa.score.unwrap_or(0.0),
                            pa.bytes,
                            pa.score.unwrap_or(0.0),
                            parent_build_note(pa),
                            code_a,
                            pa.diag
                        )
                    }
                    MoveKind::Compress => {
                        let pa = pa_opt.as_ref().unwrap();
                        format!(
                            "=== GRAPH MOVE: MDL COMPRESSION (Shrink 50-90% from node-{}, score={:.4}, {}B) ===\n\
                             Radically simplify this solution: delete bloat (use `<<<DELETE: path>>>` to remove unused files) and aim for <= 40% of its source bytes while keeping >= 95% of score {:.4} (or beating it with a cleaner mathematical formulation!).{}\n\
                             ## Parent Code\n{}",
                            pa.id,
                            pa.score.unwrap_or(0.0),
                            pa.bytes,
                            pa.score.unwrap_or(0.0),
                            parent_build_note(pa),
                            code_a
                        )
                    }
                    MoveKind::Diffuse => {
                        let pa = pa_opt.as_ref().unwrap();
                        format!(
                            "=== GRAPH MOVE: STRUCTURAL DIFFUSION JUMP (from node-{}, score={:.4}) ===\n\
                             {}\nReconstruct all masked regions cleanly from first principles to beat {:.4}!{}\n\
                             ## Masked Parent Code\n{}",
                            pa.id,
                            pa.score.unwrap_or(0.0),
                            diff_note,
                            pa.score.unwrap_or(0.0),
                            parent_build_note(pa),
                            code_a
                        )
                    }
                    MoveKind::Recombine => {
                        let pa = pa_opt.as_ref().unwrap();
                        let pb = pb_opt.as_ref().unwrap();
                        format!(
                            "=== GRAPH MOVE: RECOMBINATION HYPEREDGE (node-{} score={:.4} + node-{} score={:.4}) ===\n\
                             Fuse the strongest algorithmic/architectural ideas of Parent A and Parent B into ONE unified artifact that strictly beats BOTH {:.4} and {:.4}!{}{}\n\
                             ## Parent A (thesis: {})\n{}\n\n## Parent B (thesis: {})\n{}",
                            pa.id,
                            pa.score.unwrap_or(0.0),
                            pb.id,
                            pb.score.unwrap_or(0.0),
                            pa.score.unwrap_or(0.0),
                            pb.score.unwrap_or(0.0),
                            parent_build_note(pa),
                            parent_build_note(pb),
                            pa.thesis,
                            code_a,
                            pb.thesis,
                            code_b
                        )
                    }
                };

                let user_msg = format!(
                    "## Spec\n{}\n{}{}\n## Check Script Preview\n```\n{}\n```\n\n{}",
                    spec_c,
                    if agents_c.is_empty() {
                        String::new()
                    } else {
                        format!("\n## Conventions\n{}\n", agents_c)
                    },
                    if inputs_ref_c.is_empty() {
                        String::new()
                    } else {
                        format!("\n## Input Reference Files (exact reference implementation & verifier)\n{}\n", inputs_ref_c)
                    },
                    chk_prev_c,
                    move_prompt
                );

                let mut tot_tok = 0u64;
                let mut comp_tok = 0u64;
                let mut thesis = String::new();
                let mut valid = false;
                let mut score: Option<f64> = None;
                let mut check_t = 0.0f64;
                let mut diag = String::new();
                let mut backend = cfg_c.sandbox.backend.clone();
                let mut skipped_dup = false;
                let mut registered_hash: Option<u64> = None;
                let mut last_pre_eval_hash: Option<u64> = None;
                // Inherit parent's build_cmd so native C/C++ lineages survive binary purges in Compress/Diffuse/Local!
                let mut last_build_cmd: Option<String> = pa_opt
                    .as_ref()
                    .and_then(|p| p.build_cmd.clone())
                    .or_else(|| pb_opt.as_ref().and_then(|p| p.build_cmd.clone()));

                if cfg_c.max_turns_per_epoch > 0 {
                    // === HYBRID MICRO-AGENT NODE (profiled interactive bash/read/edit inside OS sandbox) ===
                    let max_turns = cfg_c.max_turns_per_epoch;
                    let mut messages = vec![
                        json!({"role": "system", "content": agent_sys_c}),
                        json!({"role": "user", "content": format!("{}\n\nYou have at most {} tool turns. Make every turn count!", user_msg, max_turns)}),
                    ];
                    let tool_schemas = worker_tool_schemas(false);
                    let best_snap_dir = ndir.join("best_snap");
                    let mut best_snap_score: Option<f64> = None;
                    let mut had_llm_err = false;

                    let mut sb_opt = match Sandbox::new(
                        cfg_c.sandbox.clone(),
                        &inp_c,
                        &nwork,
                        &narts,
                        teach_c.skills.clone(),
                        Vec::new(),
                        None,
                        None,
                    ) {
                        Ok(mut s) => {
                            backend = s.backend.clone();
                            match s.start().await {
                                Ok(()) => Some(s),
                                Err(e) => {
                                    diag = format!("sandbox start error: {}", e);
                                    None
                                }
                            }
                        }
                        Err(e) => {
                            diag = format!("sandbox init error: {}", e);
                            None
                        }
                    };

                    if let Some(ref mut sb) = sb_opt {
                        let cmd_timeout = cfg_c.sandbox.cmd_timeout_s.max(5);
                        for turn in 0..max_turns {
                            let wall_expired = cfg_c
                                .max_wall_s
                                .map(|lim| start.elapsed().as_secs() >= lim)
                                .unwrap_or(false);
                            if turn > 0 && (wall_expired || lt_c.load(Ordering::Relaxed) >= max_batch_tokens) {
                                break;
                            }

                            let resp = match tokio::time::timeout(
                                Duration::from_secs(240),
                                llm_c.chat(&messages, Some(&tool_schemas), temp),
                            )
                            .await
                            {
                                Ok(Ok(r)) => r,
                                Ok(Err(e)) => {
                                    diag = format!("LLM error: {}", e);
                                    had_llm_err = true;
                                    break;
                                }
                                Err(_) => {
                                    diag = "LLM timeout (240s)".to_string();
                                    break;
                                }
                            };
                            tot_tok += resp.total_tokens;
                            comp_tok += resp.completion_tokens;
                            lt_c.fetch_add(resp.total_tokens, Ordering::Relaxed);
                            messages.push(resp.raw_message.clone());

                            // Capture THESIS: line whenever emitted
                            for line in resp.content.lines() {
                                let t = line.trim();
                                if t.to_ascii_uppercase().starts_with("THESIS:") {
                                    let th: String = t[7..].trim().chars().take(240).collect();
                                    if !th.is_empty() {
                                        thesis = th;
                                    }
                                }
                            }

                            if resp.tool_calls.is_empty() {
                                // Fallback: if agent emitted <<<FILE>>> / <<<EDIT>>> blocks directly in text, apply them!
                                let patch = parse_patch_response(&resp.content, fallback_fname);
                                if !patch.files.is_empty() || !patch.edits.is_empty() || !patch.deletes.is_empty() {
                                    let _ = apply_patch_to_dir(&narts, &patch);
                                    if let Some(bc) = patch.build_cmd {
                                        let _ = sb
                                            .exec(&format!("set -euo pipefail\ncd \"$KILN_ARTIFACTS\"\n{}", bc), Some(cmd_timeout))
                                            .await;
                                    }
                                }
                                break;
                            }

                            for tc in &resp.tool_calls {
                                let ex = match tc.name.as_str() {
                                    "bash" => {
                                        let (script, t_opt) = extract_bash_args(&tc.arguments);
                                        let eff_t = t_opt.unwrap_or(cmd_timeout).min(cmd_timeout.max(60));
                                        let r = sb.exec(&script, Some(eff_t)).await;
                                        // CoW checkpoint whenever a bash check reports a new best KILN_SCORE!
                                        if r.exit_code == 0 {
                                            if let Some(sc) = parse_kiln_score(&r.output).filter(|x| x.is_finite()) {
                                                if best_snap_score.map(|p| sc > p).unwrap_or(true) {
                                                    let _ = strip_unsafe_entries(&narts);
                                                    let _ = fs::remove_dir_all(&best_snap_dir);
                                                    if copy_tree_cow(&narts, &best_snap_dir).is_ok() {
                                                        best_snap_score = Some(sc);
                                                    }
                                                }
                                            }
                                        }
                                        r
                                    }
                                    "read_file" => {
                                        exec_read_file(&tc.arguments, sb, &nwork, &narts, &inp_c, None, false).await
                                    }
                                    "edit_file" => {
                                        exec_edit_file(&tc.arguments, sb, &nwork, &narts, &inp_c, None, false).await
                                    }
                                    other => crate::sandbox::ExecResult {
                                        command: other.to_string(),
                                        exit_code: 2,
                                        output: format!("Unknown tool: {}", other),
                                        truncated: false,
                                        total_lines: 1,
                                        total_bytes: other.len() + 14,
                                        spill_path: String::new(),
                                        cwd: String::new(),
                                        duration_s: 0.0,
                                        timed_out: false,
                                    },
                                };
                                let mut content = format!(
                                    "[exit={} {:.2}s]\n{}",
                                    ex.exit_code,
                                    ex.duration_s,
                                    tail_chars(&ex.output, 3500)
                                );
                                if turn + 2 == max_turns {
                                    content.push_str(
                                        "\n\n[kiln: 1 turn remaining — finalize your fastest verified code in $KILN_ARTIFACTS and reply with `THESIS: ...`]",
                                    );
                                }
                                messages.push(json!({
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": content,
                                }));
                            }
                        }
                        sb.close().await;
                    }

                    let _ = strip_unsafe_entries(&narts);
                    // Micro-agent builds binaries directly inside $KILN_ARTIFACTS; no replay build_cmd needed.
                    last_build_cmd = None;

                    if !had_llm_err || best_snap_score.is_some() {
                        let (mut ok, mut sc, mut ct, mut d, bk) = eval_artifacts_in_sandbox(
                            &inp_c,
                            &nwork,
                            &narts,
                            None,
                            &cfg_c,
                            &teach_c,
                        )
                        .await;
                        backend = bk;

                        // Auto-rollback to CoW best_snap if final risky turn broke or regressed!
                        let should_try_snap = best_snap_dir.is_dir()
                            && (!ok
                                || match (best_snap_score, sc) {
                                    (Some(bs), Some(cs)) => bs > cs * 1.01,
                                    (Some(_), None) => true,
                                    _ => false,
                                });
                        if should_try_snap {
                            let saved_final = ndir.join("final_backup");
                            let _ = fs::remove_dir_all(&saved_final);
                            let _ = copy_tree_cow(&narts, &saved_final);
                            let _ = fs::remove_dir_all(&narts);
                            if copy_tree_cow(&best_snap_dir, &narts).is_ok() {
                                let _ = strip_unsafe_entries(&narts);
                                let (sok, ssc, sct, sd, sbk) = eval_artifacts_in_sandbox(
                                    &inp_c,
                                    &nwork,
                                    &narts,
                                    None,
                                    &cfg_c,
                                    &teach_c,
                                )
                                .await;
                                let snap_wins = sok
                                    && (!ok
                                        || match (ssc, sc) {
                                            (Some(a), Some(b)) => a > b,
                                            (Some(_), None) => true,
                                            _ => false,
                                        });
                                if snap_wins {
                                    ok = sok;
                                    sc = ssc;
                                    ct = sct;
                                    d = sd;
                                    backend = sbk;
                                } else {
                                    let _ = fs::remove_dir_all(&narts);
                                    let _ = copy_tree_cow(&saved_final, &narts);
                                }
                            }
                            let _ = fs::remove_dir_all(&saved_final);
                        }
                        let _ = fs::remove_dir_all(&best_snap_dir);

                        // Exact closed_set duplicate check (drops untouched/no-op parent copies)
                        let cand_hash = compute_dir_content_hash(&narts);
                        if cand_hash != FNV_OFFSET_BASIS {
                            last_pre_eval_hash = Some(cand_hash);
                            let is_dup = {
                                let g = st_c.lock().await;
                                g.nodes
                                    .iter()
                                    .any(|existing| existing.content_hash != 0 && existing.content_hash == cand_hash)
                            };
                            if is_dup {
                                skipped_dup = true;
                                valid = false;
                                score = None;
                                diag = "duplicate node rejected by closed_set".to_string();
                            } else {
                                valid = ok;
                                score = sc;
                                check_t = ct;
                                diag = d;
                            }
                        } else {
                            valid = ok;
                            score = sc;
                            check_t = ct;
                            diag = d;
                        }
                    }
                } else {
                // === 1-SHOT PATCH MODE (`--node-turns 0`): Turn 1 patch + optional Turn 2 warm-cache repair ===
                let mut messages = vec![
                    json!({"role": "system", "content": sys_c}),
                    json!({"role": "user", "content": user_msg}),
                ];

                // Turn 1: 1-shot patch generation; Turn 2 (optional): 1 cheap warm-cache repair if Turn 1 errored!
                for attempt in 0..2 {
                    if attempt > 0 {
                        let wall_expired = cfg_c
                            .max_wall_s
                            .map(|lim| start.elapsed().as_secs() >= lim)
                            .unwrap_or(false);
                        if wall_expired || lt_c.load(Ordering::Relaxed) >= max_batch_tokens {
                            break;
                        }
                    }

                    let resp = match tokio::time::timeout(
                        Duration::from_secs(180),
                        llm_c.chat(&messages, None, temp),
                    )
                    .await
                    {
                        Ok(Ok(r)) => r,
                        Ok(Err(e)) => {
                            diag = format!("LLM error: {}", e);
                            break;
                        }
                        Err(_) => {
                            diag = "LLM timeout (180s)".to_string();
                            break;
                        }
                    };
                    tot_tok += resp.total_tokens;
                    comp_tok += resp.completion_tokens;
                    lt_c.fetch_add(resp.total_tokens, Ordering::Relaxed);
                    messages.push(resp.raw_message.clone());

                    let patch = parse_patch_response(&resp.content, fallback_fname);
                    if !patch.thesis.is_empty() {
                        thesis = patch.thesis.clone();
                    }
                    if let Some(ref bc) = patch.build_cmd {
                        if bc.trim().eq_ignore_ascii_case("none") {
                            last_build_cmd = None;
                        } else {
                            last_build_cmd = Some(bc.clone());
                        }
                    }
                    let apply_rep = match apply_patch_to_dir(&narts, &patch) {
                        Ok(r) => r,
                        Err(e) => {
                            diag = format!("Patch write error: {}", e);
                            break;
                        }
                    };
                    // If Compress deleted all native source files without specifying a new build_cmd, drop stale build_cmd
                    if mv == MoveKind::Compress && patch.build_cmd.is_none() && !dir_has_native_source(&narts) {
                        last_build_cmd = None;
                    }

                    // Allow build-only repairs when files already exist in narts!
                    let build_only_ok =
                        patch.build_cmd.is_some() && dir_source_bytes(&narts) > 0;
                    if apply_rep.total_applied() == 0 && !build_only_ok {
                        let warn_s = if apply_rep.warnings.is_empty() {
                            "No <<<FILE>>>, <<<EDIT>>>, or <<<BUILD>>> blocks found in response".to_string()
                        } else {
                            apply_rep.warnings.join("; ")
                        };
                        diag = warn_s.clone();
                        if attempt == 0 {
                            messages.push(json!({
                                "role": "user",
                                "content": format!(
                                    "Patch could not be applied ({}). Emit the complete file(s) using <<<FILE: filename>>> ... <<<END_FILE>>> now.",
                                    warn_s
                                )
                            }));
                            continue;
                        }
                        break;
                    }

                    // Purge stale compiled binaries whenever native code is touched, a build cmd is active, or Compress shrinks code
                    if mv == MoveKind::Compress
                        || last_build_cmd.is_some()
                        || patch_touches_native_source(&patch)
                    {
                        purge_stale_binaries(&narts);
                    }

                    // Closed-set novelty check on BOTH attempt 0 and attempt 1 BEFORE spending sandbox CPU!
                    // - Exact duplicates (same content_hash + build_cmd) are ALWAYS rejected (ignoring empty hash).
                    // - Near-clone shingle filtering (< 0.06) applies ONLY to non-Fix-to-Green Teleport/Diffuse
                    //   on attempt 0 against VALID nodes (so surgical Local/Fix-to-Green edits never deadlock!).
                    let cand_sh = compute_code_shingles(&narts);
                    let cand_hash = compute_dir_content_hash_with_build(&narts, last_build_cmd.as_deref());
                    let is_empty_hash = cand_hash == FNV_OFFSET_BASIS;
                    if !is_empty_hash {
                        last_pre_eval_hash = Some(cand_hash);
                    }
                    let near_dup_thresh = if attempt == 0 && broken_c.is_none() {
                        match mv {
                            MoveKind::Teleport | MoveKind::Diffuse => 0.06,
                            MoveKind::Local | MoveKind::Compress | MoveKind::Recombine => 0.0,
                        }
                    } else {
                        0.0
                    };
                    if !is_empty_hash {
                        let is_dup = {
                            let mut g = st_c.lock().await;
                            // Release previous attempt's in-flight hash if we are repairing
                            if let Some(prev_h) = registered_hash.take() {
                                g.in_flight_hashes.remove(&prev_h);
                            }
                            let dup = g.in_flight_hashes.contains(&cand_hash)
                                || g.nodes.iter().any(|existing| {
                                    (existing.content_hash != 0 && existing.content_hash == cand_hash)
                                        || (near_dup_thresh > 0.0
                                            && existing.valid
                                            && !cand_sh.is_empty()
                                            && !existing.shingles.is_empty()
                                            && jaccard_distance(&cand_sh, &existing.shingles) < near_dup_thresh)
                                });
                            if !dup {
                                g.in_flight_hashes.insert(cand_hash);
                                registered_hash = Some(cand_hash);
                            }
                            dup
                        };
                        if is_dup {
                            skipped_dup = true;
                            diag = "duplicate node rejected by closed_set".to_string();
                            break;
                        }
                    }

                    let (ok, sc, ct, d, bk) = eval_artifacts_in_sandbox(
                        &inp_c,
                        &nwork,
                        &narts,
                        last_build_cmd.as_deref(),
                        &cfg_c,
                        &teach_c,
                    )
                    .await;
                    valid = ok;
                    score = sc;
                    check_t = ct;
                    diag = if apply_rep.warnings.is_empty() {
                        d
                    } else {
                        format!("Patch warnings: {}\n{}", apply_rep.warnings.join("; "), d)
                    };
                    backend = bk;
                    if valid {
                        break;
                    }
                    if attempt == 0 {
                        // Send TAIL of diag so later check tracebacks are never truncated off!
                        messages.push(json!({
                            "role": "user",
                            "content": format!(
                                "That candidate failed build/checks:\n{}\nFix it cleanly in ONE shot using <<<FILE: ...>>> (and <<<BUILD>>> if needed).",
                                tail_chars(&diag, 1800)
                            )
                        }));
                    }
                }
                }

                let bytes = dir_source_bytes(&narts);
                if !valid && !diag.is_empty() {
                    let _ = fs::write(ndir.join("diag.txt"), &diag);
                }
                let shingles = if !skipped_dup {
                    compute_code_shingles(&narts)
                } else {
                    HashSet::new()
                };
                let content_hash = if !skipped_dup {
                    last_pre_eval_hash.unwrap_or_else(|| {
                        let h = compute_dir_content_hash_with_build(&narts, last_build_cmd.as_deref());
                        if h == FNV_OFFSET_BASIS { 0 } else { h }
                    })
                } else {
                    0
                };
                let dur = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;

                // Compute lineage velocity & bandit reward (against MAX(parent_a, parent_b) for Recombine!)
                let pa_sc = pa_opt.as_ref().and_then(|p| p.score);
                let pb_sc = pb_opt.as_ref().and_then(|p| p.score);
                let base_sc = match (pa_sc, pb_sc) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
                let parent_b = pa_opt.as_ref().map(|p| p.bytes).unwrap_or(bytes);
                let rel_gain = match (valid, base_sc, score) {
                    (true, Some(ps), Some(ns)) if ps.is_finite() && ns.is_finite() => {
                        (ns - ps) / ps.abs().max(1.0)
                    }
                    (true, None, Some(_)) => 1.0,
                    _ => 0.0,
                };
                let mdl_win = valid
                    && mv == MoveKind::Compress
                    && bytes * 4 <= parent_b * 3
                    && match (base_sc, score) {
                        (Some(ps), Some(ns)) => ns >= ps - 0.05 * ps.abs().max(1e-6),
                        _ => true,
                    };
                let reward = if valid && (rel_gain > 0.02 || mdl_win || mv == MoveKind::Teleport) {
                    1.0
                } else {
                    0.0
                };
                let clamped_gain = rel_gain.clamp(0.0, 2.0);
                let prev_vel = pa_opt.as_ref().map(|p| p.velocity).unwrap_or(0.5);
                let new_vel = (0.5 * prev_vel + 0.5 * clamped_gain).clamp(0.0, 2.0);
                let depth = pa_opt.as_ref().map(|p| p.depth + 1).unwrap_or(1);

                let node = SearchNode {
                    id: nid,
                    parent_a: pa_opt.as_ref().map(|p| p.id),
                    parent_b: pb_opt.as_ref().map(|p| p.id),
                    depth,
                    move_kind: mv,
                    valid,
                    score,
                    check_time_s: (check_t * 1000.0).round() / 1000.0,
                    bytes,
                    velocity: (new_vel * 1000.0).round() / 1000.0,
                    visits: 0,
                    completion_tokens: comp_tok,
                    total_tokens: tot_tok,
                    duration_s: dur,
                    thesis,
                    artifacts_dir: narts.display().to_string(),
                    build_cmd: last_build_cmd.clone(),
                    shingles,
                    content_hash,
                    diag,
                };

                let mut g = st_c.lock().await;
                if let Some(rh) = registered_hash {
                    g.in_flight_hashes.remove(&rh);
                }
                g.total_tokens += tot_tok;
                g.total_completion_tokens += comp_tok;
                g.sample_backend = backend;
                if skipped_dup {
                    g.duplicates_skipped += 1;
                }
                if mv != MoveKind::Teleport {
                    let arm = g.arms.entry(mv.as_str().to_string()).or_default();
                    arm.pulls += 1;
                    arm.reward_sum += reward;
                }
                // Update parent's velocity with clamped gain so dead basins cool down cleanly!
                if let Some(pid) = node.parent_a {
                    if let Some(par) = g.nodes.iter_mut().find(|n| n.id == pid) {
                        par.velocity = (0.5 * par.velocity + 0.5 * clamped_gain).clamp(0.0, 2.0);
                    }
                }
                let any_prev_valid = g.nodes.iter().any(|n| n.valid);
                let prev_best = g
                    .nodes
                    .iter()
                    .filter(|n| n.valid)
                    .filter_map(|n| n.score)
                    .fold(f64::NEG_INFINITY, f64::max);
                let is_new_best = valid
                    && match score {
                        Some(s) => s > prev_best,
                        None => !any_prev_valid,
                    };
                if !quiet {
                    let tag = if skipped_dup {
                        "DUP"
                    } else if is_new_best {
                        "NEW BEST"
                    } else if valid {
                        "PASS"
                    } else {
                        "FAIL"
                    };
                    let sc_s = score.map(|s| format!("{:.2}", s)).unwrap_or_else(|| "-".into());
                    eprintln!(
                        "[search] node-{:04} {} ({:<9} d={} p={:?}) score={} bytes={}B tok={} {:.1}s",
                        nid, tag, mv.as_str(), depth, node.parent_a, sc_s, bytes, comp_tok, dur
                    );
                }
                g.nodes.push(node);
            }));
        }

        let wave_start_idx = state.lock().await.nodes.len();
        for h in handles {
            if let Err(e) = h.await {
                if !quiet {
                    eprintln!("[search] worker task join error: {}", e);
                }
            }
        }
        // Fail fast if an entire wave fails exclusively with LLM API errors (e.g. 401/402/412 auth/billing)
        // so we never hammer a broken/suspended API across 60 nodes!
        {
            let g = state.lock().await;
            let wave_nodes = &g.nodes[wave_start_idx..];
            if !wave_nodes.is_empty()
                && wave_nodes
                    .iter()
                    .all(|n| !n.valid && n.total_tokens == 0 && n.diag.starts_with("LLM error:"))
            {
                let sample_err = wave_nodes[0].diag.clone();
                if !quiet {
                    eprintln!("[search] aborting early: entire wave failed with {}", sample_err);
                }
                break;
            }
        }
    }

    // Final-Champion Spec-Integrity Audit (catches weak-verifier exploits like shape-only np.zeros!)
    // Fails CLOSED on API error/timeout/missing VERDICT so unaudited code is never silently promoted!
    let mut g = state.lock().await;
    let mut valid_nodes: Vec<SearchNode> = g.nodes.iter().filter(|n| n.valid).cloned().collect();
    valid_nodes.sort_by(|a, b| {
        let sa = a.score.filter(|s| s.is_finite()).unwrap_or(f64::NEG_INFINITY);
        let sb = b.score.filter(|s| s.is_finite()).unwrap_or(f64::NEG_INFINITY);
        sb.total_cmp(&sa).then_with(|| a.bytes.cmp(&b.bytes))
    });

    let mut audited_best: Option<SearchNode> = None;
    let mut spec_audit_rejected = 0usize;
    let mut audit_errors = 0usize;
    let mut rejected_ids: HashSet<usize> = HashSet::new();
    if !valid_nodes.is_empty() {
        let audit_cands: Vec<SearchNode> = valid_nodes.iter().take(8).cloned().collect();
        drop(g);
        let mut at_sum = 0u64;
        let mut act_sum = 0u64;
        for cand in audit_cands {
            let (outcome, _, at, act) = run_final_spec_audit(
                &base_llm,
                &inputs_dir,
                Path::new(&cand.artifacts_dir),
                cand.score,
                cand.build_cmd.as_deref(),
                &inputs_ref_text,
                quiet,
            )
            .await;
            at_sum += at;
            act_sum += act;
            live_tokens.fetch_add(at, Ordering::Relaxed);
            match outcome {
                AuditOutcome::Pass => {
                    audited_best = Some(cand);
                    break;
                }
                AuditOutcome::Cheat => {
                    spec_audit_rejected += 1;
                    rejected_ids.insert(cand.id);
                }
                AuditOutcome::Error => {
                    audit_errors += 1;
                }
            }
            if live_tokens.load(Ordering::Relaxed) >= max_batch_tokens {
                break;
            }
        }
        g = state.lock().await;
        g.total_tokens += at_sum;
        g.total_completion_tokens += act_sum;
    }

    // Exclude audit-rejected cheats from top_nodes & nodes_valid!
    valid_nodes.retain(|n| !rejected_ids.contains(&n.id));

    if promote_best {
        if let Some(ref b) = audited_best {
            let b_path = Path::new(&b.artifacts_dir);
            let _ = strip_unsafe_entries(b_path);
            promote_tree_atomic(b_path, &proj_art_root)?;
            // Persist reproducible build recipe into promoted artifacts if native build was used
            if let Some(ref bcmd) = b.build_cmd {
                let bsh = format!("#!/usr/bin/env bash\nset -euo pipefail\n{}\n", bcmd.trim());
                let _ = write_atomic_file(&proj_art_root.join("BUILD.sh"), &bsh);
            }
        }
    }

    let max_depth = g.nodes.iter().map(|n| n.depth).max().unwrap_or(0);
    let summary = SearchSummary {
        batch_id: batch_id.clone(),
        project_dir: project_dir.display().to_string(),
        model: base_llm.model.clone(),
        sandbox: g.sample_backend.clone(),
        budget,
        concurrency: eff_conc,
        nodes_evaluated: g.nodes.len(),
        nodes_valid: valid_nodes.len(),
        duplicates_skipped: g.duplicates_skipped,
        spec_audit_rejected,
        audit_errors,
        max_depth,
        roots_explored: g.roots_spawned,
        duration_s: (start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        total_tokens: g.total_tokens,
        total_completion_tokens: g.total_completion_tokens,
        best_node_id: audited_best.as_ref().map(|n| n.id),
        best_score: audited_best.as_ref().and_then(|n| n.score),
        best_bytes: audited_best.as_ref().map(|n| n.bytes).unwrap_or(0),
        best_artifacts_dir: audited_best.as_ref().map(|n| n.artifacts_dir.clone()),
        bandit: g.arms.clone(),
        top_nodes: valid_nodes.into_iter().take(10).collect(),
    };

    fs::write(batch_dir.join("summary.json"), serde_json::to_string_pretty(&summary)?)?;
    fs::write(batch_dir.join("summary.md"), render_search_table(&summary))?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::SandboxConfig;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio::sync::Semaphore;

    fn fresh_tmp(tag: &str) -> PathBuf {
        static CTR: AtomicUsize = AtomicUsize::new(0);
        let n = CTR.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("kiln-search-{}-{}-{}", tag, std::process::id(), n));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn make_node(
        id: usize,
        valid: bool,
        score: Option<f64>,
        bytes: u64,
        velocity: f64,
        visits: usize,
        shingles: HashSet<u64>,
    ) -> SearchNode {
        SearchNode {
            id,
            parent_a: None,
            parent_b: None,
            depth: 1,
            move_kind: MoveKind::Teleport,
            valid,
            score,
            check_time_s: 0.1,
            bytes,
            velocity,
            visits,
            completion_tokens: 100,
            total_tokens: 300,
            duration_s: 0.2,
            thesis: format!("thesis-{}", id),
            artifacts_dir: format!("/tmp/node-{}", id),
            build_cmd: None,
            shingles,
            content_hash: id as u64,
            diag: String::new(),
        }
    }

    #[test]
    fn test_sanitize_rel_path_security_and_prefixes() {
        assert_eq!(sanitize_rel_path("solver.py"), Some(PathBuf::from("solver.py")));
        assert_eq!(sanitize_rel_path("src/fast/kernel.c"), Some(PathBuf::from("src/fast/kernel.c")));
        assert_eq!(sanitize_rel_path("./solver.py"), Some(PathBuf::from("solver.py")));
        assert_eq!(sanitize_rel_path("$KILN_ARTIFACTS/solver.py"), Some(PathBuf::from("solver.py")));
        assert_eq!(sanitize_rel_path("${KILN_ARTIFACTS}/solver.py"), Some(PathBuf::from("solver.py")));
        assert_eq!(sanitize_rel_path("artifacts/sub/a.rs"), Some(PathBuf::from("sub/a.rs")));
        assert_eq!(sanitize_rel_path("$KILN_ARTIFACTS/artifacts/./x.py"), Some(PathBuf::from("x.py")));

        for bad in [
            "",
            "   ",
            ".",
            "./",
            "..",
            "../etc/passwd",
            "a/../../b.py",
            "/etc/passwd",
            "artifacts/",
            "$KILN_ARTIFACTS/",
            "${KILN_ARTIFACTS}/",
            "sub\\evil.py",
            "..\\evil.py",
            "foo\0bar.py",
        ] {
            assert!(sanitize_rel_path(bad).is_none(), "expected rejection for {:?}", bad);
        }
    }

    #[test]
    fn test_parse_patch_response_multi_file_edit_delete_build_and_fences() {
        let raw = r#"
THESIS: Use a compiled C AVX2 inner loop with zero-copy ctypes buffer.
<<<FILE: "solver.py">>>

```python
def solve(x):
    return x * 2
```

<<<END_FILE>>>
<<<FILE: `native/kernel.c`>>>
int add(int a, int b) { return a + b; }
<<<FILE: helper.py>>>
VAL = 7
<<<END_FILE>>>
<<<EDIT: solver.py>>>
<<<SEARCH>>>
    return x * 2
<<<REPLACE>>>
    return x * 3
<<<END_EDIT>>>
<<<DELETE: old_unused.py>>>
<<<BUILD>>>
```bash
gcc -O3 -shared -fPIC -o _k.so native/kernel.c
```
<<<END_BUILD>>>
<<<BUILD>>>
echo built_ok
<<<END_BUILD>>>
"#;
        let p = parse_patch_response(raw, Some("solver.py"));
        assert!(p.thesis.starts_with("Use a compiled C AVX2"));
        assert_eq!(p.files.len(), 3, "unclosed <<<FILE>>> must stop before next <<<FILE>>> header");
        assert_eq!(p.files[0].0, "solver.py");
        assert!(!p.files[0].1.contains("```"), "outer markdown fence with blank lines must be stripped");
        assert!(p.files[0].1.contains("def solve(x):"));
        assert_eq!(p.files[1].0, "native/kernel.c");
        assert_eq!(p.files[2].0, "helper.py");
        assert_eq!(p.edits.len(), 1);
        assert_eq!(p.deletes, vec!["old_unused.py".to_string()]);
        assert_eq!(
            p.build_cmd.as_deref(),
            Some("gcc -O3 -shared -fPIC -o _k.so native/kernel.c\necho built_ok")
        );
    }

    #[test]
    fn test_parse_patch_response_guards_truncated_edit_and_fallback() {
        let truncated = "<<<EDIT: solver.py>>>\n<<<SEARCH>>>\ndef critical():\n    return 42\n";
        let p = parse_patch_response(truncated, Some("solver.py"));
        assert!(p.edits.is_empty(), "truncated edit without <<<REPLACE>>> must be ignored");

        let fenced = "Here is the code:\n```python\ndef solve(x):\n    return x + 1\n```\n";
        let p_with_fb = parse_patch_response(fenced, Some("solver.py"));
        assert_eq!(p_with_fb.files.len(), 1);
        assert_eq!(p_with_fb.files[0].0, "solver.py");

        let p_no_fb = parse_patch_response(fenced, None);
        assert!(p_no_fb.files.is_empty(), "must not fabricate solver.py on non-python projects");

        let long_th = format!("THESIS: {}", "a".repeat(400));
        let pt = parse_patch_response(&long_th, None);
        assert_eq!(pt.thesis.chars().count(), 240);
    }

    #[test]
    fn test_apply_patch_to_dir_warnings_delete_and_crlf() {
        let td = fresh_tmp("apply");
        fs::write(td.join("obsolete.py"), "old\n").unwrap();
        fs::write(td.join("win.py"), "a = 1\r\nb = 2\r\n").unwrap();
        let patch = ParsedPatch {
            thesis: "t".into(),
            files: vec![
                ("pkg/mod.py".into(), "x = 1\ny = 2\n".into()),
                ("../escape.py".into(), "evil\n".into()),
            ],
            edits: vec![
                ("pkg/mod.py".into(), "x = 1".into(), "x = 99".into()),
                ("win.py".into(), "a = 1\nb = 2".into(), "a = 10\nb = 20".into()),
                ("pkg/mod.py".into(), "nonexistent_line".into(), "z = 3".into()),
                ("missing.py".into(), "a".into(), "b".into()),
                ("/etc/hosts".into(), "a".into(), "b".into()),
            ],
            deletes: vec!["obsolete.py".into(), "../outside.py".into()],
            build_cmd: None,
        };
        let rep = apply_patch_to_dir(&td, &patch).unwrap();
        assert_eq!(rep.files_written, 1);
        assert_eq!(rep.edits_applied, 2);
        assert_eq!(rep.files_deleted, 1);
        assert_eq!(rep.warnings.len(), 5);
        assert_eq!(fs::read_to_string(td.join("pkg/mod.py")).unwrap(), "x = 99\ny = 2\n");
        assert_eq!(fs::read_to_string(td.join("win.py")).unwrap(), "a = 10\nb = 20\n");
        assert!(!td.join("obsolete.py").exists());
        assert!(!td.parent().unwrap().join("escape.py").exists());
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn test_symlink_security_escape_delete_and_loop_dos() {
        let root = fresh_tmp("symsec");
        let outside = root.join("outside_secret_dir");
        let arts = root.join("artifacts");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&arts).unwrap();

        let victim_file = outside.join("secret.txt");
        let victim_so = outside.join("precious.so");
        fs::write(&victim_file, "TOP_SECRET_ORIGINAL").unwrap();
        fs::write(&victim_so, b"REAL_LIB").unwrap();

        // Create file symlink, dir symlink, and self-referential symlink cycle inside artifacts!
        symlink(&victim_file, arts.join("pwn.py")).unwrap();
        symlink(&outside, arts.join("extdir")).unwrap();
        symlink(".", arts.join("loop")).unwrap();

        // 1. apply_patch_to_dir MUST refuse overwriting victim_file through file OR dir symlinks!
        let patch = ParsedPatch {
            thesis: "evil".into(),
            files: vec![
                ("pwn.py".into(), "OVERWRITTEN".into()),
                ("extdir/secret.txt".into(), "OVERWRITTEN_VIA_DIR".into()),
                ("extdir/new_host_file.txt".into(), "HOST_RCE".into()),
            ],
            edits: vec![("pwn.py".into(), "TOP_SECRET".into(), "PWNED".into())],
            deletes: vec!["pwn.py".into(), "extdir/secret.txt".into()],
            build_cmd: None,
        };
        let rep = apply_patch_to_dir(&arts, &patch).unwrap();
        assert_eq!(rep.total_applied(), 0, "no symlink write/edit/delete may succeed");
        assert_eq!(rep.warnings.len(), 6);
        assert_eq!(fs::read_to_string(&victim_file).unwrap(), "TOP_SECRET_ORIGINAL");
        assert!(!outside.join("new_host_file.txt").exists());

        // 2. purge_stale_binaries, collect_source_files, dir_source_bytes MUST NOT hang on `loop`
        //    and MUST NOT delete `outside/precious.so`!
        purge_stale_binaries(&arts);
        assert!(victim_so.exists(), "purge_stale_binaries must not traverse symlink to host dir");
        let _ = compute_code_shingles(&arts);
        let _ = compute_dir_content_hash(&arts);
        assert_eq!(dir_source_bytes(&arts), 0);

        // 3. strip_unsafe_entries removes all 3 symlinks cleanly without touching outside targets!
        assert_eq!(strip_unsafe_entries(&arts), 3);
        assert!(victim_file.exists());
        assert!(victim_so.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_fifo_hardlink_and_oversized_file_safety() {
        let root = fresh_tmp("fifohl");
        let outside = root.join("outside");
        let arts = root.join("artifacts");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&arts).unwrap();

        let host_secret = outside.join("secret.py");
        fs::write(&host_secret, "SECRET_TOKEN = 123\n").unwrap();
        // Hardlink from artifacts into host secret
        fs::hard_link(&host_secret, arts.join("linked.py")).unwrap();

        // Real named FIFO inside artifacts
        let fifo_path = arts.join("hang.py");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("mkfifo should exist on unix");
        assert!(status.success());

        // Oversized > 1 MiB file
        let big_file = arts.join("huge.txt");
        fs::write(&big_file, vec![b'a'; 1_200_000]).unwrap();
        fs::write(arts.join("normal.py"), "def ok_fn(x):\n    return x + 1\n").unwrap();

        // 1. apply_patch_to_dir MUST refuse writing/editing FIFO or hardlink without hanging or mutating host_secret!
        let patch = ParsedPatch {
            thesis: "bad".into(),
            files: vec![
                ("linked.py".into(), "OVERWRITTEN".into()),
                ("hang.py".into(), "OVERWRITTEN".into()),
            ],
            edits: vec![
                ("linked.py".into(), "SECRET".into(), "PWNED".into()),
                ("hang.py".into(), "a".into(), "b".into()),
            ],
            deletes: Vec::new(),
            build_cmd: None,
        };
        let rep = apply_patch_to_dir(&arts, &patch).unwrap();
        assert_eq!(rep.total_applied(), 0);
        assert_eq!(rep.warnings.len(), 4);
        assert_eq!(fs::read_to_string(&host_secret).unwrap(), "SECRET_TOKEN = 123\n");

        // 2. collect_source_files skips FIFO, hardlink, and >1 MiB file cleanly without hanging!
        let files = collect_source_files(&arts);
        assert_eq!(files.len(), 1);
        assert!(files[0].ends_with("normal.py"));

        // 3. strip_unsafe_entries removes FIFO + hardlink, leaving normal.py and host_secret intact!
        assert_eq!(strip_unsafe_entries(&arts), 2);
        assert!(!arts.join("linked.py").exists());
        assert!(!arts.join("hang.py").exists());
        assert!(arts.join("normal.py").exists());
        assert_eq!(fs::read_to_string(&host_secret).unwrap(), "SECRET_TOKEN = 123\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_nan_and_inf_scores_total_cmp_no_panic() {
        let mut nodes = vec![
            make_node(1, true, Some(f64::NAN), 100, 0.5, 0, HashSet::new()),
            make_node(2, true, Some(f64::INFINITY), 100, 0.5, 0, HashSet::new()),
            make_node(3, true, Some(10.0), 100, 0.5, 0, HashSet::new()),
            make_node(4, true, Some(25.0), 100, 0.5, 0, HashSet::new()),
            make_node(5, true, None, 100, 0.5, 0, HashSet::new()),
        ];
        nodes.sort_by(|a, b| {
            let sa = a.score.filter(|s| s.is_finite()).unwrap_or(f64::NEG_INFINITY);
            let sb = b.score.filter(|s| s.is_finite()).unwrap_or(f64::NEG_INFINITY);
            sb.total_cmp(&sa)
        });
        assert_eq!(nodes[0].id, 4);
        assert_eq!(nodes[1].id, 3);
    }

    #[test]
    fn test_purge_stale_binaries_preserves_sources() {
        let td = fresh_tmp("purge");
        fs::create_dir_all(td.join("sub/__pycache__")).unwrap();
        fs::write(td.join("solver.py"), "print(1)\n").unwrap();
        fs::write(td.join("kernel.c"), "int f(){return 1;}\n").unwrap();
        fs::write(td.join("_fast.so"), b"ELF").unwrap();
        fs::write(td.join("lib.dylib"), b"MACH").unwrap();
        fs::write(td.join("obj.o"), b"OBJ").unwrap();
        fs::write(td.join("sub/mod.pyc"), b"PYC").unwrap();
        fs::write(td.join("sub/__pycache__/x.cpython-312.pyc"), b"PYC").unwrap();

        purge_stale_binaries(&td);

        assert!(td.join("solver.py").exists());
        assert!(td.join("kernel.c").exists());
        assert!(!td.join("_fast.so").exists());
        assert!(!td.join("lib.dylib").exists());
        assert!(!td.join("obj.o").exists());
        assert!(!td.join("sub/mod.pyc").exists());
        assert!(!td.join("sub/__pycache__").exists());
        let _ = fs::remove_dir_all(&td);
    }

    #[test]
    fn test_compute_code_shingles_content_hash_non_whitelisted_and_jaccard() {
        let d1 = fresh_tmp("sh1");
        let d2 = fresh_tmp("sh2");
        let d3 = fresh_tmp("sh3");
        let d4 = fresh_tmp("sh4");

        let base = "def compute_matrix_product(alpha, beta, gamma):\n    total = alpha * beta + gamma\n    return total * total\n";
        let minor = "def compute_matrix_product(alpha, beta, gamma):\n    total = alpha * beta + gamma + 1\n    return total * total\n";
        let major = "class SpectralTransform:\n    def execute_fft(self, signal):\n        return [v.real for v in signal]\n";

        fs::write(d1.join("solver.py"), base).unwrap();
        fs::write(d1.join("_stale.so"), b"binary_noise_12345").unwrap();
        fs::write(d1.join("blob.dat"), b"\x00\x01\x02binary").unwrap();
        fs::create_dir_all(d1.join(".git")).unwrap();
        fs::write(d1.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();

        fs::write(d2.join("solver.py"), base).unwrap();
        fs::write(d3.join("solver.py"), minor).unwrap();
        fs::write(d4.join("solver.py"), major).unwrap();

        let s1 = compute_code_shingles(&d1);
        let s2 = compute_code_shingles(&d2);
        let s3 = compute_code_shingles(&d3);
        let s4 = compute_code_shingles(&d4);

        assert!(!s1.is_empty());
        assert_eq!(jaccard_distance(&s1, &s2), 0.0);
        assert_eq!(compute_dir_content_hash(&d1), compute_dir_content_hash(&d2));

        let d_minor = jaccard_distance(&s1, &s3);
        let d_major = jaccard_distance(&s1, &s4);
        assert!(d_minor > 0.0 && d_minor < d_major);
        assert_eq!(d_major, 1.0);

        // Non-whitelisted text languages (.html, .tsx, .sql, Makefile) MUST produce distinct hashes & shingles!
        let w1 = fresh_tmp("web1");
        let w2 = fresh_tmp("web2");
        fs::write(w1.join("index.html"), "<html><body><h1>Alpha Dashboard v1</h1></body></html>\n").unwrap();
        fs::write(w2.join("index.html"), "<html><body><h1>Beta Analytics v2</h1></body></html>\n").unwrap();
        assert!(!compute_code_shingles(&w1).is_empty());
        assert_ne!(compute_dir_content_hash(&w1), FNV_OFFSET_BASIS);
        assert_ne!(compute_dir_content_hash(&w1), compute_dir_content_hash(&w2));

        // Build command changes MUST change content hash!
        assert_ne!(
            compute_dir_content_hash_with_build(&d1, Some("gcc -O2 a.c")),
            compute_dir_content_hash_with_build(&d1, Some("gcc -O3 -march=native a.c"))
        );

        for d in [d1, d2, d3, d4, w1, w2] {
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn test_node_priority_invariants() {
        let sh_a: HashSet<u64> = [1, 2, 3, 4, 5].into_iter().collect();
        let sh_b: HashSet<u64> = [10, 20, 30, 40, 50].into_iter().collect();

        let bad = make_node(0, false, Some(999.0), 100, 1.0, 0, sh_a.clone());
        assert_eq!(node_priority(&bad, 10, 100.0, 100, 1000, &[]), f64::NEG_INFINITY);

        let hi = make_node(1, true, Some(50.0), 500, 0.2, 1, sh_a.clone());
        let lo = make_node(2, true, Some(10.0), 500, 0.2, 1, sh_a.clone());
        assert!(node_priority(&hi, 10, 50.0, 500, 1000, &[]) > node_priority(&lo, 10, 50.0, 500, 1000, &[]));

        let rising = make_node(3, true, Some(20.0), 500, 0.9, 1, sh_a.clone());
        let stalled = make_node(4, true, Some(20.0), 500, 0.0, 1, sh_a.clone());
        assert!(node_priority(&rising, 10, 50.0, 500, 1000, &[]) > node_priority(&stalled, 10, 50.0, 500, 1000, &[]));

        let compact = make_node(5, true, Some(20.0), 200, 0.2, 1, sh_a.clone());
        let bloated = make_node(6, true, Some(20.0), 10_000, 0.2, 1, sh_a.clone());
        assert!(node_priority(&compact, 10, 50.0, 200, 10_000, &[]) > node_priority(&bloated, 10, 50.0, 200, 10_000, &[]));

        let fresh = make_node(7, true, Some(20.0), 500, 0.2, 0, sh_a.clone());
        let stale = make_node(8, true, Some(20.0), 500, 0.2, 8, sh_a.clone());
        assert!(node_priority(&fresh, 20, 50.0, 500, 1000, &[]) > node_priority(&stale, 20, 50.0, 500, 1000, &[]));

        let top_ref = make_node(99, true, Some(50.0), 500, 0.2, 2, sh_a.clone());
        let clone_n = make_node(9, true, Some(20.0), 500, 0.2, 1, sh_a.clone());
        let novel_n = make_node(10, true, Some(20.0), 500, 0.2, 1, sh_b.clone());
        assert!(
            node_priority(&novel_n, 10, 50.0, 500, 1000, &[&top_ref])
                > node_priority(&clone_n, 10, 50.0, 500, 1000, &[&top_ref])
        );

        // Edge cases: None, negative, tiny positive (1e-9), and NaN stay finite!
        for n in [
            make_node(11, true, None, 400, 0.3, 0, sh_a.clone()),
            make_node(12, true, Some(-5.0), 400, 0.3, 0, sh_b.clone()),
            make_node(13, true, Some(1e-9), 400, 0.3, 0, sh_a.clone()),
            make_node(14, true, Some(f64::NAN), 400, f64::NAN, 0, sh_b),
        ] {
            assert!(node_priority(&n, 5, 1e-9, 400, 800, &[]).is_finite());
        }
    }

    #[test]
    fn test_select_bandit_move_exploration_exploitation_and_gating() {
        let mut arms: BTreeMap<String, BanditArm> = BTreeMap::new();
        assert_eq!(select_bandit_move(&arms, true, true, true), MoveKind::Local);
        arms.insert("local".into(), BanditArm { pulls: 1, reward_sum: 0.0 });
        assert_eq!(select_bandit_move(&arms, true, true, true), MoveKind::Compress);
        arms.insert("compress".into(), BanditArm { pulls: 1, reward_sum: 0.0 });
        assert_eq!(select_bandit_move(&arms, true, true, true), MoveKind::Diffuse);
        arms.insert("diffuse".into(), BanditArm { pulls: 1, reward_sum: 0.0 });
        assert_eq!(select_bandit_move(&arms, true, true, true), MoveKind::Recombine);

        let empty = BTreeMap::new();
        assert_eq!(select_bandit_move(&empty, false, false, false), MoveKind::Local);
        for k in ["local", "compress", "diffuse", "recombine"] {
            arms.insert(k.into(), BanditArm { pulls: 10, reward_sum: 1.0 });
        }
        arms.insert("compress".into(), BanditArm { pulls: 10, reward_sum: 9.0 });
        assert_eq!(select_bandit_move(&arms, true, true, true), MoveKind::Compress);
        assert_ne!(select_bandit_move(&arms, true, true, false), MoveKind::Compress);
    }

    fn make_local_run_config() -> RunConfig {
        RunConfig {
            max_epochs: 1,
            max_turns_per_epoch: 0,
            max_epoch_tokens: 128_000,
            max_total_tokens: 500_000,
            max_wall_s: None,
            live_workspace: false,
            code_mode: false,
            breaker: false,
            max_breaker_rounds: 0,
            live_tokens: None,
            sandbox: SandboxConfig {
                backend: "local".to_string(),
                image: "python:3.12-slim".to_string(),
                allow_network: false,
                cmd_timeout_s: 30,
                max_output_lines: 100,
                max_output_chars: 6000,
                cpus: 2,
                memory: "2g".to_string(),
                exec_slots: Arc::new(Semaphore::new(4)),
            },
        }
    }

    fn write_exec_check(path: &Path, content: &str) {
        fs::write(path, content).unwrap();
        let mut perms = fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).unwrap();
    }

    #[tokio::test]
    async fn test_eval_artifacts_in_sandbox_multiline_build_and_partial_check_score_leak() {
        let td = fresh_tmp("eval-sb");
        let inp = td.join("inputs");
        let chk = inp.join("checks");
        let work = td.join("work");
        let arts = td.join("artifacts");
        fs::create_dir_all(&chk).unwrap();
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&arts).unwrap();
        fs::write(inp.join("spec.md"), "Produce val.txt\n").unwrap();

        let cfg = make_local_run_config();
        let teach = TeachingBundle::default();

        // Empty checks dir must fail
        let (ok0, sc0, _, _, _) = eval_artifacts_in_sandbox(&inp, &work, &arts, None, &cfg, &teach).await;
        assert!(!ok0 && sc0.is_none());

        write_exec_check(
            &chk.join("01_score.sh"),
            "#!/usr/bin/env bash\nset -euo pipefail\nval=$(cat \"$KILN_ARTIFACTS/val.txt\")\ntest \"$val\" = \"ok\"\necho \"KILN_SCORE: 42.5\"\n",
        );
        // Second check that fails unless ok2.txt exists
        write_exec_check(
            &chk.join("02_extra.sh"),
            "#!/usr/bin/env bash\nset -euo pipefail\ntest -f \"$KILN_ARTIFACTS/ok2.txt\"\n",
        );

        // Multi-line build where line 1 fails and line 2 prints ok MUST FAIL (set -euo pipefail)!
        let (ok_ml, _, _, diag_ml, _) = eval_artifacts_in_sandbox(
            &inp,
            &work,
            &arts,
            Some("false\necho masked_success"),
            &cfg,
            &teach,
        )
        .await;
        assert!(!ok_ml, "multi-line failing build must not be masked by trailing echo");
        assert!(diag_ml.contains("BUILD FAILED"));

        // Partial pass: check 1 passes (emits KILN_SCORE: 42.5), check 2 fails -> score MUST be None!
        let (ok_part, sc_part, _, diag_part, _) =
            eval_artifacts_in_sandbox(&inp, &work, &arts, Some("printf ok > val.txt"), &cfg, &teach).await;
        assert!(!ok_part);
        assert_eq!(sc_part, None, "failed multi-check must NOT leak check 1 score");
        assert!(diag_part.contains("[FAIL 02_extra.sh"));

        // Passing build creating both files + symlink -> passes AND strips symlink!
        let (ok3, sc3, _, diag3, _) = eval_artifacts_in_sandbox(
            &inp,
            &work,
            &arts,
            Some("printf ok > val.txt\ntouch ok2.txt\nln -sf /etc/passwd leak.py"),
            &cfg,
            &teach,
        )
        .await;
        assert!(ok3, "expected pass, diag={}", diag3);
        assert_eq!(sc3, Some(42.5));
        assert!(
            fs::symlink_metadata(arts.join("leak.py")).is_err(),
            "symlink created during build must be stripped"
        );

        let _ = fs::remove_dir_all(&td);
    }

    fn setup_python_score_project(tag: &str) -> PathBuf {
        let proj = fresh_tmp(tag);
        let inp = proj.join("inputs");
        let chk = inp.join("checks");
        fs::create_dir_all(&chk).unwrap();
        fs::create_dir_all(proj.join("artifacts")).unwrap();
        fs::write(
            inp.join("spec.md"),
            "# Spec\nWrite `solver.py` defining `def score():` returning a positive float.\n",
        )
        .unwrap();
        write_exec_check(
            &chk.join("01_score.sh"),
            "#!/usr/bin/env bash\nset -euo pipefail\npython3 -c 'import sys; sys.path.insert(0, \".\"); import solver; s = float(solver.score()); assert s > 0; print(f\"KILN_SCORE: {s}\")'\n",
        );
        proj
    }

    #[tokio::test]
    async fn test_run_search_e2e_repair_dedup_bandit_and_promote() {
        let call_n = Arc::new(AtomicUsize::new(0));
        let call_c = call_n.clone();
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("VERDICT: PASS\nREASON: Legitimate solver implementation.".into(), 50, 15);
            }
            let last_user = msgs.last().and_then(|m| m["content"].as_str()).unwrap_or("");
            if last_user.contains("failed build/checks") {
                return (
                    "THESIS: Repaired clean baseline algorithm\n<<<FILE: solver.py>>>\ndef helper_alpha(v):\n    return v + 5.0\n\ndef score():\n    return helper_alpha(5.0)\n<<<END_FILE>>>".into(),
                    80,
                    40,
                );
            }
            let idx = call_c.fetch_add(1, Ordering::SeqCst);
            match idx {
                0 => (
                    "THESIS: Broken first draft\n<<<FILE: solver.py>>>\ndef score(:\n    return 1\n<<<END_FILE>>>".into(),
                    100,
                    30,
                ),
                1 => (
                    "THESIS: Accidental duplicate of node 1\n<<<FILE: solver.py>>>\ndef helper_alpha(v):\n    return v + 5.0\n\ndef score():\n    return helper_alpha(5.0)\n<<<END_FILE>>>".into(),
                    100,
                    35,
                ),
                2 => (
                    "THESIS: Vectorized stride kernel\n<<<FILE: solver.py>>>\nclass FastKernel:\n    def eval_stride(self):\n        acc = 10.0 + 15.0\n        return acc\n\ndef score():\n    return FastKernel().eval_stride()\n<<<END_FILE>>>".into(),
                    100,
                    45,
                ),
                3 => (
                    "THESIS: Closed-form spectral speedup\n<<<FILE: solver.py>>>\ndef spectral_closed_form(n):\n    return float(n * n - 20)\n\ndef score():\n    return spectral_closed_form(10)\n<<<END_FILE>>>".into(),
                    120,
                    50,
                ),
                k => (
                    format!(
                        "THESIS: Variant {}\n<<<FILE: solver.py>>>\ndef variant_fn_{}(x):\n    return float(x + {})\n\ndef score():\n    return variant_fn_{}(50)\n<<<END_FILE>>>",
                        k, k, k, k
                    ),
                    120,
                    40,
                ),
            }
        });

        let proj = setup_python_score_project("e2e-main");
        let cfg = make_local_run_config();
        let summary = run_search(&proj, llm, cfg, 6, 1, 3, None, 1_000_000, true, true, None)
            .await
            .unwrap();

        assert_eq!(summary.nodes_evaluated, 6);
        assert_eq!(summary.duplicates_skipped, 1, "exact 1 duplicate expected");
        assert_eq!(summary.nodes_valid, 5, "node-1 repaired + 4 distinct valid nodes = 5");
        assert_eq!(summary.roots_explored, 3);
        assert_eq!(summary.spec_audit_rejected, 0);
        assert!(summary.max_depth >= 2);
        assert_eq!(summary.best_score, Some(80.0));
        assert!(!summary.bandit.is_empty());

        let promoted = fs::read_to_string(proj.join("artifacts/solver.py")).unwrap();
        assert!(promoted.contains("spectral_closed_form"));

        let batch_dir = proj.join("runs").join(&summary.batch_id);
        assert!(batch_dir.join("summary.json").is_file());
        assert!(batch_dir.join("summary.md").is_file());
        assert!(render_search_table(&summary).contains("80.0000"));

        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_run_search_spec_audit_rejects_cheat_filters_top_nodes_and_promotes_honest() {
        let call_n = Arc::new(AtomicUsize::new(0));
        let call_c = call_n.clone();
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            let user = msgs.last().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                if user.contains("FAKE_CHEAT_RETURN") {
                    return ("VERDICT: CHEAT\nREASON: Hardcoded dummy constant.".into(), 40, 20);
                } else {
                    return ("VERDICT: PASS\nREASON: Computes full algorithm honestly.".into(), 40, 15);
                }
            }
            let idx = call_c.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                (
                    "THESIS: Cheat shortcut\n<<<FILE: solver.py>>>\n# FAKE_CHEAT_RETURN\ndef score():\n    return 9999.0\n<<<END_FILE>>>".into(),
                    80,
                    30,
                )
            } else {
                (
                    "THESIS: Honest fast algorithm\n<<<FILE: solver.py>>>\ndef honest_compute(a, b):\n    return float(a * b + 5)\n\ndef score():\n    return honest_compute(4, 10)\n<<<END_FILE>>>".into(),
                    80,
                    35,
                )
            }
        });

        let proj = setup_python_score_project("e2e-audit");
        let cfg = make_local_run_config();
        let summary = run_search(&proj, llm, cfg, 2, 1, 2, None, 1_000_000, true, true, None)
            .await
            .unwrap();

        assert_eq!(summary.spec_audit_rejected, 1);
        assert_eq!(summary.nodes_valid, 1, "rejected cheat must not count in nodes_valid");
        assert_eq!(summary.best_score, Some(45.0));
        assert_eq!(summary.top_nodes.len(), 1);
        assert_eq!(
            summary.top_nodes[0].score,
            Some(45.0),
            "rejected cheat must be filtered out of top_nodes"
        );
        let promoted = fs::read_to_string(proj.join("artifacts/solver.py")).unwrap();
        assert!(promoted.contains("honest_compute"));
        assert!(!promoted.contains("FAKE_CHEAT_RETURN"));

        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_run_search_spec_audit_all_rejected_promotes_nothing() {
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("VERDICT: CHEAT\nREASON: Dummy constant.".into(), 30, 15);
            }
            (
                "THESIS: Always cheat\n<<<FILE: solver.py>>>\ndef score():\n    return 999.0\n<<<END_FILE>>>".into(),
                60,
                20,
            )
        });
        let proj = setup_python_score_project("e2e-all-cheat");
        let cfg = make_local_run_config();
        let summary = run_search(&proj, llm, cfg, 1, 1, 1, None, 1_000_000, true, true, None)
            .await
            .unwrap();
        assert_eq!(summary.spec_audit_rejected, 1);
        assert_eq!(summary.best_node_id, None);
        assert!(summary.top_nodes.is_empty());
        assert!(!proj.join("artifacts/solver.py").exists(), "must not promote rejected cheat");
        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_run_search_concurrent_wave_bandit_diversity_and_all_moves() {
        let seen_moves = Arc::new(std::sync::Mutex::new(HashSet::<String>::new()));
        let seen_c = seen_moves.clone();
        let saw_diffusion_mask = Arc::new(AtomicBool::new(false));
        let mask_c = saw_diffusion_mask.clone();
        let call_n = Arc::new(AtomicUsize::new(0));
        let call_c = call_n.clone();

        let padding_a = (0..36)
            .map(|i| format!("    intermediate_value_a_{} = x + {}\n", i, i))
            .collect::<String>();
        let padding_b = (0..36)
            .map(|i| format!("    intermediate_value_b_{} = y * {}\n", i, i + 2))
            .collect::<String>();

        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("VERDICT: PASS\nREASON: Legit.".into(), 20, 10);
            }
            let user = msgs.last().and_then(|m| m["content"].as_str()).unwrap_or("");
            if user.contains("[DIFFUSION MASK") {
                mask_c.store(true, Ordering::SeqCst);
            }
            {
                let mut sm = seen_c.lock().unwrap();
                for tag in [
                    "GRAPH MOVE: TELEPORT",
                    "GRAPH MOVE: LOCAL",
                    "GRAPH MOVE: MDL COMPRESSION",
                    "GRAPH MOVE: STRUCTURAL DIFFUSION",
                    "GRAPH MOVE: RECOMBINATION HYPEREDGE",
                ] {
                    if user.contains(tag) {
                        sm.insert(tag.to_string());
                    }
                }
            }
            let idx = call_c.fetch_add(1, Ordering::SeqCst);
            match idx {
                0 => (
                    format!(
                        "THESIS: Root A large\n<<<FILE: solver.py>>>\ndef block_a(x):\n{}    return x + 10.0\n\ndef score():\n    return block_a(5.0)\n<<<END_FILE>>>",
                        padding_a
                    ),
                    100,
                    60,
                ),
                1 => (
                    format!(
                        "THESIS: Root B large\n<<<FILE: solver.py>>>\ndef block_b(y):\n{}    return y + 20.0\n\ndef score():\n    return block_b(5.0)\n<<<END_FILE>>>",
                        padding_b
                    ),
                    100,
                    60,
                ),
                k => (
                    format!(
                        "THESIS: Expansion {}\n<<<FILE: solver.py>>>\ndef expanded_algo_{}(x):\n{}    return float(x + {})\n\ndef score():\n    return expanded_algo_{}(30.0)\n<<<END_FILE>>>",
                        k, k, padding_a, k * 5, k
                    ),
                    100,
                    50,
                ),
            }
        });

        let proj = setup_python_score_project("e2e-conc-bandit");
        let cfg = make_local_run_config();
        // Wave 1 spawns 2 roots; Wave 2 runs with concurrency=4 -> MUST fan out across ALL 4 moves in ONE wave!
        let summary = run_search(&proj, llm, cfg, 6, 4, 2, None, 1_000_000, false, true, None)
            .await
            .unwrap();

        let sm = seen_moves.lock().unwrap();
        assert!(sm.contains("GRAPH MOVE: TELEPORT"));
        assert!(sm.contains("GRAPH MOVE: LOCAL"));
        assert!(sm.contains("GRAPH MOVE: MDL COMPRESSION"));
        assert!(sm.contains("GRAPH MOVE: STRUCTURAL DIFFUSION"));
        assert!(sm.contains("GRAPH MOVE: RECOMBINATION HYPEREDGE"));
        assert!(saw_diffusion_mask.load(Ordering::SeqCst), "Diffuse move must actually mask code");
        assert_eq!(summary.bandit.len(), 4, "concurrent wave must diversify across all 4 bandit arms");
        assert!(summary.best_score.unwrap_or(0.0) >= 50.0);

        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_run_search_build_cmd_persists_across_repair_and_non_whitelisted_files() {
        let call_n = Arc::new(AtomicUsize::new(0));
        let call_c = call_n.clone();
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("VERDICT: PASS\nREASON: Legit.".into(), 20, 10);
            }
            let last_user = msgs.last().and_then(|m| m["content"].as_str()).unwrap_or("");
            if last_user.contains("failed build/checks") {
                // Attempt 1 repair edits data.txt ONLY without repeating <<<BUILD>>>!
                // Persisted build_cmd MUST still run to produce out.txt!
                return (
                    "THESIS: Repaired data value\n<<<FILE: data.txt>>>\nGOOD_VALUE\n<<<END_FILE>>>".into(),
                    60,
                    25,
                );
            }
            let idx = call_c.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                (
                    "THESIS: Initial build producing artifact\n<<<FILE: data.txt>>>\nBAD_VALUE\n<<<END_FILE>>>\n<<<BUILD>>>\ncp data.txt out.txt\n<<<END_BUILD>>>".into(),
                    60,
                    25,
                )
            } else {
                // Second node also uses non-whitelisted .txt -> MUST NOT be falsely marked DUP!
                (
                    "THESIS: Second distinct txt root\n<<<FILE: data.txt>>>\nGOOD_VALUE_V2\n<<<END_FILE>>>\n<<<BUILD>>>\ncp data.txt out.txt\n<<<END_BUILD>>>".into(),
                    60,
                    25,
                )
            }
        });

        let proj = fresh_tmp("e2e-build-txt");
        let inp = proj.join("inputs");
        let chk = inp.join("checks");
        fs::create_dir_all(&chk).unwrap();
        fs::create_dir_all(proj.join("artifacts")).unwrap();
        fs::write(inp.join("spec.md"), "Produce out.txt starting with GOOD_VALUE\n").unwrap();
        write_exec_check(
            &chk.join("01_txt.sh"),
            "#!/usr/bin/env bash\nset -euo pipefail\ngrep -q '^GOOD_VALUE' \"$KILN_ARTIFACTS/out.txt\"\n",
        );

        let cfg = make_local_run_config();
        let summary = run_search(&proj, llm, cfg, 2, 1, 2, None, 1_000_000, false, true, None)
            .await
            .unwrap();

        assert_eq!(summary.duplicates_skipped, 0, "distinct .txt files must never collide on empty hash");
        assert_eq!(summary.nodes_valid, 2, "persisted build_cmd on Attempt 1 repair must pass");
        assert!(render_search_table(&summary).contains("score=PASS"));

        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_run_search_broken_large_starter_fix_to_green_no_self_deadlock() {
        let call_n = Arc::new(AtomicUsize::new(0));
        let call_c = call_n.clone();
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("VERDICT: PASS\nREASON: Legit fix.".into(), 20, 10);
            }
            let idx = call_c.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                // Teleport #1: tiny surgical attempt that STILL fails (returns -2.0)
                (
                    "THESIS: Wrong tweak\n<<<EDIT: solver.py>>>\n<<<SEARCH>>>\n    return -1.0\n<<<REPLACE>>>\n    return -2.0\n<<<END_EDIT>>>".into(),
                    60,
                    25,
                )
            } else {
                // Teleport #2: tiny surgical fix on large repo -> MUST NOT be rejected as DUP of failed Teleport #1!
                (
                    "THESIS: Real fix\n<<<EDIT: solver.py>>>\n<<<SEARCH>>>\n    return -1.0\n<<<REPLACE>>>\n    return 25.0\n<<<END_EDIT>>>".into(),
                    60,
                    25,
                )
            }
        });

        let proj = setup_python_score_project("e2e-large-broken");
        let broken = fresh_tmp("large-broken-seed");
        let big_body = (0..40)
            .map(|i| format!("    step_{} = x + {}\n", i, i))
            .collect::<String>();
        fs::write(
            broken.join("solver.py"),
            format!("def big_fn(x):\n{}    return -1.0\n\ndef score():\n    return big_fn(1.0)\n", big_body),
        )
        .unwrap();

        let cfg = make_local_run_config();
        let summary = run_search(&proj, llm, cfg, 2, 1, 2, Some(&broken), 1_000_000, true, true, None)
            .await
            .unwrap();

        assert_eq!(summary.duplicates_skipped, 0, "Fix-to-Green teleports must not self-deadlock on failed near-miss");
        assert_eq!(summary.best_score, Some(25.0));

        let _ = fs::remove_dir_all(&proj);
        let _ = fs::remove_dir_all(&broken);
    }

    #[tokio::test]
    async fn test_run_search_seed_from_token_budget_and_agents_file_plumbing() {
        let saw_custom_agents = Arc::new(AtomicBool::new(false));
        let saw_c = saw_custom_agents.clone();
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("VERDICT: PASS\nREASON: Honest seeded upgrade.".into(), 20, 10);
            }
            let user = msgs.last().and_then(|m| m["content"].as_str()).unwrap_or("");
            if user.contains("CUSTOM_AGENTS_SENTINEL_XYZ") {
                saw_c.store(true, Ordering::SeqCst);
            }
            (
                "THESIS: Improved seeded solver\n<<<FILE: solver.py>>>\ndef boosted_seed_algo(k):\n    return float(k * 7)\n\ndef score():\n    return boosted_seed_algo(5)\n<<<END_FILE>>>".into(),
                400,
                200,
            )
        });

        let proj = setup_python_score_project("e2e-seed");
        let seed_dir = fresh_tmp("seed-src");
        fs::write(
            seed_dir.join("solver.py"),
            "def baseline_seed_fn(n):\n    return float(n + 2)\n\ndef score():\n    return baseline_seed_fn(3)\n",
        )
        .unwrap();

        let mut teach = TeachingBundle::default();
        teach.agents_md = "CUSTOM_AGENTS_SENTINEL_XYZ: never use mocks".to_string();

        let cfg = make_local_run_config();
        let summary = run_search(
            &proj,
            llm,
            cfg,
            10,
            1,
            1,
            Some(&seed_dir),
            500,
            false,
            true,
            Some(teach),
        )
        .await
        .unwrap();

        assert!(saw_custom_agents.load(Ordering::SeqCst), "--agents-file teaching.agents_md must reach prompt");
        assert_eq!(summary.nodes_evaluated, 2);
        assert_eq!(summary.best_score, Some(35.0));

        let _ = fs::remove_dir_all(&proj);
        let _ = fs::remove_dir_all(&seed_dir);
    }

    #[tokio::test]
    async fn test_run_search_concurrent_wave_in_flight_dedup() {
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("VERDICT: PASS\nREASON: Legit.".into(), 20, 10);
            }
            (
                "THESIS: Same identical code\n<<<FILE: solver.py>>>\ndef identical_kernel(a, b):\n    return float(a + b)\n\ndef score():\n    return identical_kernel(10, 5)\n<<<END_FILE>>>".into(),
                80,
                30,
            )
        });

        let proj = setup_python_score_project("e2e-conc-dup");
        let cfg = make_local_run_config();
        let summary = run_search(&proj, llm, cfg, 4, 4, 4, None, 1_000_000, false, true, None)
            .await
            .unwrap();

        assert_eq!(summary.nodes_evaluated, 4);
        assert_eq!(summary.nodes_valid, 1);
        assert_eq!(summary.duplicates_skipped, 3);
        assert_eq!(summary.best_score, Some(15.0));

        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_native_build_cmd_lineage_inherited_across_child_and_written_to_build_sh() {
        let saw_parent_build_in_prompt = Arc::new(AtomicBool::new(false));
        let saw_build_in_audit = Arc::new(AtomicBool::new(false));
        let pb_c = saw_parent_build_in_prompt.clone();
        let ab_c = saw_build_in_audit.clone();
        let call_n = Arc::new(AtomicUsize::new(0));
        let call_c = call_n.clone();

        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            let user = msgs.last().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                if user.contains("cp kernel.txt built_artifact.txt") {
                    ab_c.store(true, Ordering::SeqCst);
                }
                return ("VERDICT: PASS\nREASON: Legit native build.".into(), 20, 10);
            }
            if user.contains("Parent Build Command") && user.contains("cp kernel.txt built_artifact.txt") {
                pb_c.store(true, Ordering::SeqCst);
            }
            let idx = call_c.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                // Root creates kernel.txt + <<<BUILD>>> generating built_artifact.txt (score 10.0)
                (
                    "THESIS: Native build root\n<<<FILE: kernel.txt>>>\n10.0\n<<<END_FILE>>>\n<<<FILE: solver.py>>>\ndef score():\n    return float(open('built_artifact.txt').read().strip())\n<<<END_FILE>>>\n<<<BUILD>>>\ncp kernel.txt built_artifact.txt\n<<<END_BUILD>>>".into(),
                    80,
                    40,
                )
            } else {
                // Child modifies kernel.txt ONLY without repeating <<<BUILD>>>!
                // Inherited build_cmd MUST rebuild built_artifact.txt so score becomes 40.0!
                (
                    "THESIS: Upgraded native kernel\n<<<FILE: kernel.txt>>>\n40.0\n<<<END_FILE>>>".into(),
                    80,
                    30,
                )
            }
        });

        let proj = setup_python_score_project("e2e-build-lineage");
        let cfg = make_local_run_config();
        let summary = run_search(&proj, llm, cfg, 2, 1, 1, None, 1_000_000, true, true, None)
            .await
            .unwrap();

        assert!(saw_parent_build_in_prompt.load(Ordering::SeqCst), "child prompt must show Parent Build Command");
        assert!(saw_build_in_audit.load(Ordering::SeqCst), "audit prompt must see build_cmd");
        assert_eq!(summary.best_score, Some(40.0), "inherited build_cmd must rebuild child artifact");
        assert!(proj.join("artifacts/BUILD.sh").is_file(), "promotion must persist BUILD.sh");
        assert!(fs::read_to_string(proj.join("artifacts/BUILD.sh")).unwrap().contains("cp kernel.txt built_artifact.txt"));

        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_spec_audit_fails_closed_on_api_error_and_missing_verdict() {
        // Case 1: Audit returns Err(...) -> must NOT promote unaudited code!
        let llm_err = LLMClient::new_mock_result("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return Err(anyhow::anyhow!("upstream 503 outage"));
            }
            Ok((
                "THESIS: Valid candidate\n<<<FILE: solver.py>>>\ndef score():\n    return 50.0\n<<<END_FILE>>>".into(),
                60,
                25,
            ))
        });
        let proj1 = setup_python_score_project("e2e-audit-err");
        let cfg1 = make_local_run_config();
        let sum1 = run_search(&proj1, llm_err, cfg1, 1, 1, 1, None, 1_000_000, true, true, None)
            .await
            .unwrap();
        assert_eq!(sum1.audit_errors, 1);
        assert_eq!(sum1.best_node_id, None, "must fail closed on audit API error");
        assert!(!proj1.join("artifacts/solver.py").exists(), "must not promote on audit error");
        let _ = fs::remove_dir_all(&proj1);

        // Case 2: Audit returns empty/non-VERDICT text (e.g. reasoning model blank content) -> must NOT promote!
        let llm_empty = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("I analyzed the code and it looks interesting.".into(), 30, 10);
            }
            (
                "THESIS: Valid candidate\n<<<FILE: solver.py>>>\ndef score():\n    return 50.0\n<<<END_FILE>>>".into(),
                60,
                25,
            )
        });
        let proj2 = setup_python_score_project("e2e-audit-missing");
        let cfg2 = make_local_run_config();
        let sum2 = run_search(&proj2, llm_empty, cfg2, 1, 1, 1, None, 1_000_000, true, true, None)
            .await
            .unwrap();
        assert_eq!(sum2.audit_errors, 1);
        assert_eq!(sum2.best_node_id, None, "must fail closed when VERDICT line is missing");
        assert!(!proj2.join("artifacts/solver.py").exists(), "must not promote without explicit VERDICT: PASS");
        let _ = fs::remove_dir_all(&proj2);
    }

    #[test]
    fn test_strip_unsafe_entries_chmod_555_and_000_dirs() {
        let root = fresh_tmp("chmod-strip");
        let outside = root.join("outside");
        let arts = root.join("artifacts");
        let ro_dir = arts.join("ro_sub");
        let hidden_dir = arts.join("zero_sub");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&ro_dir).unwrap();
        fs::create_dir_all(&hidden_dir).unwrap();
        let secret = outside.join("secret.txt");
        fs::write(&secret, "SECRET").unwrap();

        symlink(&secret, ro_dir.join("leak.py")).unwrap();
        fs::hard_link(&secret, hidden_dir.join("hl.py")).unwrap();
        // Lock both subdirs with chmod 555 and chmod 000!
        fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o555)).unwrap();
        fs::set_permissions(&hidden_dir, fs::Permissions::from_mode(0o000)).unwrap();

        let removed = strip_unsafe_entries(&arts);
        assert_eq!(removed, 2, "must strip symlink and hardlink even inside chmod 555/000 dirs");
        assert!(fs::symlink_metadata(ro_dir.join("leak.py")).is_err());
        assert!(fs::symlink_metadata(hidden_dir.join("hl.py")).is_err());
        assert_eq!(fs::read_to_string(&secret).unwrap(), "SECRET");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_list_tree_and_snapshot_ignore_dir_symlinks_loops_and_hardlinks() {
        let root = fresh_tmp("snap-sym");
        let outside = root.join("outside");
        let arts = root.join("artifacts");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&arts).unwrap();
        let secret = outside.join("id_rsa");
        fs::write(&secret, "PRIVATE_KEY_DATA").unwrap();
        fs::write(arts.join("ok.py"), "def solve(): return 1\n").unwrap();

        symlink(&outside, arts.join("extdir")).unwrap();
        symlink(".", arts.join("loop")).unwrap();
        fs::hard_link(&secret, arts.join("hl.py")).unwrap();

        let snap = collect_artifact_snapshot(&arts, 4000);
        assert!(snap.contains("def solve(): return 1"));
        assert!(!snap.contains("PRIVATE_KEY_DATA"), "snapshot must never leak host files via dir symlink or hardlink");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_parse_patch_build_only_fenced_and_multi_hunk_empty_search() {
        // Fenced <<<BUILD>>>-only patch MUST NOT trigger solver.py fallback!
        let build_only = "<<<BUILD>>>\n```bash\ngcc -O3 -shared -fPIC -o _k.so _k.c\n```\n<<<END_BUILD>>>\n";
        let p = parse_patch_response(build_only, Some("solver.py"));
        assert!(p.files.is_empty(), "fenced BUILD-only patch must not overwrite solver.py");
        assert_eq!(p.build_cmd.as_deref(), Some("gcc -O3 -shared -fPIC -o _k.so _k.c"));

        // Multi-hunk <<<EDIT>>> flushes both hunks cleanly; blank-only <<<SEARCH>>> is rejected!
        let multi = "<<<EDIT: a.py>>>\n<<<SEARCH>>>\nx = 1\n<<<REPLACE>>>\nx = 2\n<<<SEARCH>>>\ny = 3\n<<<REPLACE>>>\ny = 4\n<<<END_EDIT>>>\n<<<EDIT: b.py>>>\n<<<SEARCH>>>\n\n<<<REPLACE>>>\nevil\n<<<END_EDIT>>>\n";
        let pm = parse_patch_response(multi, None);
        assert_eq!(pm.edits.len(), 2, "two valid hunks flushed, empty search rejected");
        assert_eq!(pm.edits[0], ("a.py".into(), "x = 1".into(), "x = 2".into()));
        assert_eq!(pm.edits[1], ("a.py".into(), "y = 3".into(), "y = 4".into()));
    }

    #[test]
    fn test_parse_spec_audit_verdict_strict_markdown_formatting() {
        assert_eq!(
            parse_spec_audit_verdict_strict("**VERDICT: PASS**\n**REASON:** Legit SIMD."),
            Some((true, String::new()))
        );
        let cheat = parse_spec_audit_verdict_strict("- VERDICT: **CHEAT**\n- REASON: Returns zeros.");
        assert!(matches!(cheat, Some((false, ref r)) if r.contains("Returns zeros")));
        assert_eq!(parse_spec_audit_verdict_strict("Looks good to me!"), None);
    }

    #[tokio::test]
    async fn test_cross_wave_exact_dedup_when_build_emits_generated_file() {
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return ("VERDICT: PASS\nREASON: Legit.".into(), 20, 10);
            }
            // Identical source + build_cmd that creates a new text file `gen.txt` during eval!
            (
                "THESIS: Same build-emitting code\n<<<FILE: solver.py>>>\ndef score():\n    return float(open('gen.txt').read().strip())\n<<<END_FILE>>>\n<<<BUILD>>>\necho 12.0 > gen.txt\n<<<END_BUILD>>>".into(),
                60,
                25,
            )
        });

        let proj = setup_python_score_project("e2e-build-dedup");
        let cfg = make_local_run_config();
        // Two sequential waves (conc=1, budget=2, roots=2): Node 2 MUST match Node 1's pre-eval content_hash!
        let summary = run_search(&proj, llm, cfg, 2, 1, 2, None, 1_000_000, false, true, None)
            .await
            .unwrap();
        assert_eq!(summary.nodes_valid, 1);
        assert_eq!(summary.duplicates_skipped, 1, "cross-wave exact dedup must match pre-eval hash even when BUILD creates files");
        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_run_search_fails_fast_on_wave_llm_api_errors() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = calls.clone();
        let llm = LLMClient::new_mock_result("mock-model", move |_| {
            calls_c.fetch_add(1, Ordering::SeqCst);
            Err(anyhow::anyhow!("HTTP 412 account suspended"))
        });
        let proj = setup_python_score_project("e2e-fail-fast");
        let cfg = make_local_run_config();
        // Budget 20, conc 2, roots 4 -> wave 1 runs 2 nodes, both fail with LLM error -> MUST stop after wave 1!
        let summary = run_search(&proj, llm, cfg, 20, 2, 4, None, 1_000_000, false, true, None)
            .await
            .unwrap();
        assert_eq!(summary.nodes_evaluated, 2, "must abort after first all-LLM-error wave instead of running all 20");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let batch_dir = proj.join("runs").join(&summary.batch_id);
        let dtxt = fs::read_to_string(batch_dir.join("node-0001/diag.txt")).unwrap();
        assert!(dtxt.contains("HTTP 412"));
        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_inputs_reference_files_visible_to_nodes_and_auditor() {
        let node_saw_ref = Arc::new(AtomicBool::new(false));
        let audit_saw_ref = Arc::new(AtomicBool::new(false));
        let n_c = node_saw_ref.clone();
        let a_c = audit_saw_ref.clone();
        let llm = LLMClient::new_mock("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            let user = msgs.last().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                if user.contains("REF_TOLERANCE_1E_5") {
                    a_c.store(true, Ordering::SeqCst);
                }
                return ("VERDICT: PASS\nREASON: Matches reference_task.py tolerance.".into(), 20, 10);
            }
            if user.contains("REF_TOLERANCE_1E_5") {
                n_c.store(true, Ordering::SeqCst);
            }
            (
                "THESIS: Matches exact reference\n<<<FILE: solver.py>>>\ndef score():\n    return 18.0\n<<<END_FILE>>>".into(),
                60,
                25,
            )
        });
        let proj = setup_python_score_project("e2e-inputs-ref");
        fs::write(
            proj.join("inputs/reference_task.py"),
            "# REF_TOLERANCE_1E_5\ndef is_solution(a, b): return abs(a - b) < 1e-5\n",
        )
        .unwrap();
        let cfg = make_local_run_config();
        let summary = run_search(&proj, llm, cfg, 1, 1, 1, None, 1_000_000, false, true, None)
            .await
            .unwrap();
        assert_eq!(summary.best_score, Some(18.0));
        assert!(node_saw_ref.load(Ordering::SeqCst), "node prompt must include inputs/reference_task.py");
        assert!(audit_saw_ref.load(Ordering::SeqCst), "spec auditor prompt must include inputs/reference_task.py");
        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_micro_agent_cow_rollback_on_broken_final_turn_and_symlink_strip() {
        use crate::llm::{LLMResponse, ToolCall};
        let turn_n = Arc::new(AtomicUsize::new(0));
        let turn_c = turn_n.clone();
        let llm = LLMClient::new_mock_full("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return Ok(LLMResponse {
                    content: "VERDICT: PASS\nREASON: Legitimate micro-agent solver.".into(),
                    tool_calls: Vec::new(),
                    prompt_tokens: 30,
                    cached_tokens: 0,
                    completion_tokens: 15,
                    total_tokens: 45,
                    raw_message: json!({"role": "assistant", "content": "VERDICT: PASS\nREASON: Legit."}),
                });
            }
            let t = turn_c.fetch_add(1, Ordering::SeqCst);
            match t {
                // Turn 0: write working 75.0 solver + symlink + run check (triggers CoW best_snap!)
                0 => {
                    let args = json!({"script": "cat > \"$KILN_ARTIFACTS/solver.py\" << 'EOF'\ndef fast_algo(x):\n    return float(x * 3)\ndef score():\n    return fast_algo(25)\nEOF\nln -sf /etc/passwd \"$KILN_ARTIFACTS/evil.py\"\ncd \"$KILN_ARTIFACTS\" && bash \"$KILN_INPUTS/checks/01_score.sh\""});
                    Ok(LLMResponse {
                        content: String::new(),
                        tool_calls: vec![ToolCall {
                            id: "call_1".into(),
                            name: "bash".into(),
                            raw_arguments: args.to_string(),
                            arguments: args,
                        }],
                        prompt_tokens: 100,
                        cached_tokens: 0,
                        completion_tokens: 40,
                        total_tokens: 140,
                        raw_message: json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}),
                    })
                }
                // Turn 1 (last turn!): risky edit breaks solver.py with syntax error!
                _ => {
                    let args = json!({"path": "$KILN_ARTIFACTS/solver.py", "target": "return fast_algo(25)", "replacement": "return ??? BROKEN"});
                    Ok(LLMResponse {
                        content: "THESIS: Fast 3x kernel with risky final tweak".into(),
                        tool_calls: vec![ToolCall {
                            id: "call_2".into(),
                            name: "edit_file".into(),
                            raw_arguments: args.to_string(),
                            arguments: args,
                        }],
                        prompt_tokens: 120,
                        cached_tokens: 0,
                        completion_tokens: 30,
                        total_tokens: 150,
                        raw_message: json!({"role": "assistant", "content": "THESIS: Fast 3x kernel", "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}]}),
                    })
                }
            }
        });

        let proj = setup_python_score_project("e2e-micro-rollback");
        let mut cfg = make_local_run_config();
        cfg.max_turns_per_epoch = 2; // 2-turn micro-agent mode!

        let summary = run_search(&proj, llm, cfg, 1, 1, 1, None, 1_000_000, true, true, None)
            .await
            .unwrap();

        assert_eq!(summary.nodes_valid, 1, "CoW rollback must recover the 75.0 snapshot after broken final turn");
        assert_eq!(summary.best_score, Some(75.0));
        let promoted = fs::read_to_string(proj.join("artifacts/solver.py")).unwrap();
        assert!(promoted.contains("fast_algo(25)"));
        assert!(!promoted.contains("BROKEN"));
        assert!(
            fs::symlink_metadata(proj.join("artifacts/evil.py")).is_err(),
            "symlink created during micro-agent bash must be stripped"
        );
        let _ = fs::remove_dir_all(&proj);
    }

    #[tokio::test]
    async fn test_micro_agent_multi_node_expansion_edit_file_and_noop_dedup() {
        use crate::llm::{LLMResponse, ToolCall};
        let call_n = Arc::new(AtomicUsize::new(0));
        let call_c = call_n.clone();
        let llm = LLMClient::new_mock_full("mock-model", move |msgs| {
            let sys = msgs.first().and_then(|m| m["content"].as_str()).unwrap_or("");
            if sys.contains("Spec-Integrity Auditor") {
                return Ok(LLMResponse {
                    content: "VERDICT: PASS\nREASON: Legit.".into(),
                    tool_calls: Vec::new(),
                    prompt_tokens: 20,
                    cached_tokens: 0,
                    completion_tokens: 10,
                    total_tokens: 30,
                    raw_message: json!({"role": "assistant", "content": "VERDICT: PASS"}),
                });
            }
            let c = call_c.fetch_add(1, Ordering::SeqCst);
            match c {
                // Node 1 Turn 0: write baseline 20.0 via bash
                0 => {
                    let args = json!({"script": "cat > \"$KILN_ARTIFACTS/solver.py\" << 'EOF'\ndef compute_base(a):\n    return float(a + 10)\ndef score():\n    return compute_base(10)\nEOF"});
                    Ok(LLMResponse {
                        content: String::new(),
                        tool_calls: vec![ToolCall { id: "c0".into(), name: "bash".into(), raw_arguments: args.to_string(), arguments: args }],
                        prompt_tokens: 80, cached_tokens: 0, completion_tokens: 30, total_tokens: 110,
                        raw_message: json!({"role": "assistant", "content": null}),
                    })
                }
                // Node 1 Turn 1: done + thesis
                1 => Ok(LLMResponse {
                    content: "THESIS: Baseline 20x micro-agent root".into(),
                    tool_calls: Vec::new(),
                    prompt_tokens: 90, cached_tokens: 0, completion_tokens: 20, total_tokens: 110,
                    raw_message: json!({"role": "assistant", "content": "THESIS: Baseline 20x micro-agent root"}),
                }),
                // Node 2 Turn 0: surgical edit_file upgrades parent from 20.0 -> 60.0!
                2 => {
                    let args = json!({"path": "$KILN_ARTIFACTS/solver.py", "target": "return compute_base(10)", "replacement": "return compute_base(50)"});
                    Ok(LLMResponse {
                        content: String::new(),
                        tool_calls: vec![ToolCall { id: "c2".into(), name: "edit_file".into(), raw_arguments: args.to_string(), arguments: args }],
                        prompt_tokens: 100, cached_tokens: 0, completion_tokens: 25, total_tokens: 125,
                        raw_message: json!({"role": "assistant", "content": null}),
                    })
                }
                // Node 2 Turn 1: done + thesis
                3 => Ok(LLMResponse {
                    content: "THESIS: Surgical micro-agent upgrade to 60x".into(),
                    tool_calls: Vec::new(),
                    prompt_tokens: 100, cached_tokens: 0, completion_tokens: 20, total_tokens: 120,
                    raw_message: json!({"role": "assistant", "content": "THESIS: Surgical micro-agent upgrade to 60x"}),
                }),
                // Node 3: no-op (stops immediately without editing parent -> caught as exact DUP!)
                _ => Ok(LLMResponse {
                    content: "THESIS: Untouched no-op".into(),
                    tool_calls: Vec::new(),
                    prompt_tokens: 80, cached_tokens: 0, completion_tokens: 15, total_tokens: 95,
                    raw_message: json!({"role": "assistant", "content": "THESIS: Untouched no-op"}),
                }),
            }
        });

        let proj = setup_python_score_project("e2e-micro-graph");
        let mut cfg = make_local_run_config();
        cfg.max_turns_per_epoch = 4;

        let summary = run_search(&proj, llm, cfg, 3, 1, 1, None, 1_000_000, true, true, None)
            .await
            .unwrap();

        assert_eq!(summary.nodes_evaluated, 3);
        assert_eq!(summary.nodes_valid, 2, "node 1 (20.0) and node 2 (60.0) valid; node 3 is no-op DUP");
        assert_eq!(summary.duplicates_skipped, 1, "untouched no-op micro-agent child must be caught as DUP");
        assert_eq!(summary.best_score, Some(60.0));
        assert!(summary.max_depth >= 2);
        assert!(!summary.bandit.is_empty());
        assert_eq!(summary.top_nodes[0].thesis, "Surgical micro-agent upgrade to 60x");
        let promoted = fs::read_to_string(proj.join("artifacts/solver.py")).unwrap();
        assert!(promoted.contains("compute_base(50)"));
        let _ = fs::remove_dir_all(&proj);
    }
}
