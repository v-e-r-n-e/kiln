//! General-coding surgical tools (`read_file`, `edit_file`), Cloudflare-style
//! JS Code Mode (`js_eval` with prewired `kiln` SDK + MCP bridge), and
//! deterministic 3-way file merging (`three_way_merge`) for multi-file composition.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde_json::Value;

use crate::sandbox::{copy_tree_cow, sh_quote, ExecResult, Sandbox};

/// Directories skipped during multi-file tree walks, symbol maps, and 3-way merges.
pub const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".kiln",
    "node_modules",
    "target",
    ".next",
    "dist",
    "build",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".turbo",
];

pub fn is_ignored_dir_name(name: &str) -> bool {
    IGNORED_DIRS.contains(&name)
}

/// Embedded zero-dependency Node.js Code Mode SDK prelude (`globalThis.kiln`).
/// Executes strictly inside the OS sandbox (Seatbelt / Docker / Container / local),
/// enabling Cloudflare Code Mode + Anthropic Programmatic Tool Calling in 1 turn:
/// loop, grep, multi-file edit, shell exec, check runner, and MCP bridge!
pub const CODEMODE_PRELUDE_JS: &str = r#"'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');

const ENV = {
  inputs: process.env.KILN_INPUTS || '',
  work: process.env.KILN_WORK || process.cwd(),
  artifacts: process.env.KILN_ARTIFACTS || '',
  champion: process.env.KILN_CHAMPION || '',
};

const IGNORE = new Set([
  '.git', '.kiln', 'node_modules', 'target', '.next', 'dist',
  '.venv', 'venv', '__pycache__', '.pytest_cache', '.mypy_cache', '.turbo'
]);

function resolvePath(p) {
  if (!p || typeof p !== 'string') throw new Error('path must be a non-empty string');
  let s = p
    .replace(/\$KILN_ARTIFACTS\b|\$\{KILN_ARTIFACTS\}/g, ENV.artifacts)
    .replace(/\$KILN_INPUTS\b|\$\{KILN_INPUTS\}/g, ENV.inputs)
    .replace(/\$KILN_WORK\b|\$\{KILN_WORK\}/g, ENV.work)
    .replace(/\$KILN_CHAMPION\b|\$\{KILN_CHAMPION\}/g, ENV.champion);
  return path.isAbsolute(s) ? path.normalize(s) : path.resolve(process.cwd(), s);
}

function read(p, startLine = 1, endLine = null) {
  const full = resolvePath(p);
  const lines = fs.readFileSync(full, 'utf8').split(/\r?\n/);
  const s = Math.max(1, Number(startLine) || 1);
  const e = endLine ? Math.min(lines.length, Number(endLine)) : Math.min(lines.length, s + 400);
  const out = [];
  for (let i = s; i <= e; i++) out.push(`${i}: ${lines[i - 1]}`);
  if (e < lines.length) out.push(`... [${lines.length - e} more lines; total ${lines.length}]`);
  return out.join('\n');
}

function write(p, content) {
  const full = resolvePath(p);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, String(content), 'utf8');
  return { path: full, bytes: Buffer.byteLength(String(content), 'utf8') };
}

function edit(p, target, replacement) {
  const full = resolvePath(p);
  const src = fs.readFileSync(full, 'utf8');
  if (!target || typeof target !== 'string') throw new Error('edit target must be non-empty string');
  if (!src.includes(target)) {
    throw new Error(`edit target not found in ${full}`);
  }
  const parts = src.split(target);
  const count = parts.length - 1;
  const next = parts.join(String(replacement));
  fs.writeFileSync(full, next, 'utf8');
  return { path: full, replacements: count, bytes: Buffer.byteLength(next, 'utf8') };
}

function files(dir = ENV.artifacts || ENV.work, maxFiles = 200) {
  const root = resolvePath(dir);
  const out = [];
  function walk(cur) {
    if (out.length >= maxFiles) return;
    let ents;
    try { ents = fs.readdirSync(cur, { withFileTypes: true }); } catch { return; }
    ents.sort((a, b) => a.name.localeCompare(b.name));
    for (const ent of ents) {
      if (out.length >= maxFiles) return;
      if (IGNORE.has(ent.name)) continue;
      const fp = path.join(cur, ent.name);
      if (ent.isDirectory()) walk(fp);
      else if (ent.isFile()) out.push(path.relative(root, fp));
    }
  }
  walk(root);
  return out;
}

function grep(pattern, dir = ENV.artifacts || ENV.work, maxHits = 80) {
  const root = resolvePath(dir);
  let re;
  try { re = pattern instanceof RegExp ? pattern : new RegExp(String(pattern)); }
  catch (e) { throw new Error(`invalid grep regex: ${e.message}`); }
  const hits = [];
  for (const rel of files(root, 400)) {
    if (hits.length >= maxHits) break;
    const fp = path.join(root, rel);
    let st;
    try { st = fs.statSync(fp); } catch { continue; }
    if (st.size > 2 * 1024 * 1024) continue;
    let buf;
    try { buf = fs.readFileSync(fp); } catch { continue; }
    if (buf.subarray(0, 512).includes(0)) continue;
    const lines = buf.toString('utf8').split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      if (re.test(lines[i])) {
        hits.push({ file: rel, line: i + 1, text: lines[i].slice(0, 180) });
        if (hits.length >= maxHits) break;
      }
    }
  }
  return hits;
}

function sh(cmd, timeoutSec = 60, cwd = undefined) {
  const r = cp.spawnSync('/bin/bash', ['-c', String(cmd)], {
    cwd,
    encoding: 'utf8',
    timeout: Math.max(1, Math.min(600, Number(timeoutSec) || 60)) * 1000,
    maxBuffer: 4 * 1024 * 1024,
  });
  return {
    code: r.status === null ? 124 : r.status,
    stdout: r.stdout || '',
    stderr: r.stderr || '',
  };
}

function check(timeoutSec = 120) {
  const dirs = [path.join(ENV.inputs, 'checks'), path.join(ENV.inputs, 'ratchet_checks')];
  const results = [];
  let allOk = true;
  for (const cdir of dirs) {
    if (!fs.existsSync(cdir)) continue;
    const scripts = fs.readdirSync(cdir)
      .filter(f => !f.startsWith('.') && fs.statSync(path.join(cdir, f)).isFile())
      .sort();
    for (const name of scripts) {
      const full = path.join(cdir, name);
      const bin = name.endsWith('.py') ? 'python3' : '/bin/bash';
      const r = cp.spawnSync(bin, [full], {
        cwd: ENV.artifacts || ENV.work,
        encoding: 'utf8',
        timeout: Math.max(1, Math.min(600, Number(timeoutSec) || 120)) * 1000,
        maxBuffer: 4 * 1024 * 1024,
      });
      const code = r.status === null ? 124 : r.status;
      const combined = ((r.stdout || '') + '\n' + (r.stderr || '')).trim();
      let score = null;
      for (const line of combined.split(/\r?\n/)) {
        const m = line.trim().match(/^KILN_SCORE:\s*([+-]?\d+(?:\.\d+)?)/);
        if (m) score = Number(m[1]);
      }
      const ok = code === 0;
      if (!ok) allOk = false;
      results.push({ name, code, passed: ok, score, tail: combined.split(/\r?\n/).slice(-12).join('\n') });
    }
  }
  return { passed: allOk, checks: results };
}

function mcp(server, tool, args = {}) {
  const r = cp.spawnSync('mcp', ['call', String(server), String(tool), JSON.stringify(args)], {
    encoding: 'utf8',
    timeout: 45000,
    maxBuffer: 4 * 1024 * 1024,
  });
  if (r.status !== 0) {
    throw new Error(`mcp ${server}.${tool} failed (${r.status}): ${(r.stderr || r.stdout || '').slice(0, 400)}`);
  }
  try { return JSON.parse(r.stdout); } catch { return r.stdout; }
}

module.exports = { env: ENV, read, write, edit, files, grep, sh, check, mcp };
"#;

fn expand_kiln_vars(raw: &str, sb: &Sandbox) -> String {
    raw.replace("${KILN_ARTIFACTS}", &sb.artifacts_path)
        .replace("$KILN_ARTIFACTS", &sb.artifacts_path)
        .replace("${KILN_INPUTS}", &sb.inputs_path)
        .replace("$KILN_INPUTS", &sb.inputs_path)
        .replace("${KILN_WORK}", &sb.work_path)
        .replace("$KILN_WORK", &sb.work_path)
        .replace(
            "${KILN_CHAMPION}",
            sb.champion_path.as_deref().unwrap_or(""),
        )
        .replace("$KILN_CHAMPION", sb.champion_path.as_deref().unwrap_or(""))
}

fn normalize_lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn resolve_host_path(
    raw: &str,
    sb: &Sandbox,
    work_dir: &Path,
    artifacts_dir: &Path,
    inputs_dir: &Path,
    champion_dir: Option<&Path>,
    allow_readonly_roots: bool,
) -> Result<PathBuf, String> {
    let expanded = expand_kiln_vars(raw.trim(), sb);
    if expanded.is_empty() {
        return Err("empty path".to_string());
    }
    let p = PathBuf::from(&expanded);
    let base_cwd = fs::read_to_string(work_dir.join(".kiln/cwd"))
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|d| d.is_dir())
        .unwrap_or_else(|| work_dir.to_path_buf());
    let abs = if p.is_absolute() {
        normalize_lexical(&p)
    } else {
        normalize_lexical(&base_cwd.join(&p))
    };

    let mut allowed: Vec<PathBuf> = vec![
        fs::canonicalize(work_dir).unwrap_or_else(|_| work_dir.to_path_buf()),
        fs::canonicalize(artifacts_dir).unwrap_or_else(|_| artifacts_dir.to_path_buf()),
    ];
    if allow_readonly_roots {
        allowed.push(fs::canonicalize(inputs_dir).unwrap_or_else(|_| inputs_dir.to_path_buf()));
        if let Some(cd) = champion_dir {
            allowed.push(fs::canonicalize(cd).unwrap_or_else(|_| cd.to_path_buf()));
        }
    }

    let check_target = if abs.exists() {
        fs::canonicalize(&abs).unwrap_or_else(|_| abs.clone())
    } else {
        abs.clone()
    };

    if allowed.iter().any(|root| check_target.starts_with(root)) {
        Ok(abs)
    } else {
        Err(format!(
            "path '{}' escapes allowed sandbox roots (use $KILN_ARTIFACTS or $KILN_WORK)",
            raw
        ))
    }
}

/// Execute `read_file(path, start_line?, end_line?)` cleanly inside the sandbox.
pub async fn exec_read_file(
    args: &Value,
    sb: &Sandbox,
    work_dir: &Path,
    artifacts_dir: &Path,
    inputs_dir: &Path,
    champion_dir: Option<&Path>,
    live_workspace: bool,
) -> ExecResult {
    let path_str = args
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let start_line = args
        .get("start_line")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1) as usize;
    let end_line = args
        .get("end_line")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);

    if path_str.is_empty() {
        return quick_err(sb, "read_file", "[error: missing required 'path' argument]");
    }

    // Container / live-workspace mode delegates inside the sandbox so container paths work seamlessly.
    if live_workspace || matches!(sb.backend.as_str(), "docker" | "container") {
        let end_arg = end_line
            .map(|e| e.to_string())
            .unwrap_or_else(|| (start_line + 300).to_string());
        let cmd = format!(
            "python3 -c 'import os,sys; p=os.path.expandvars(sys.argv[1]); s=int(sys.argv[2]); e=int(sys.argv[3]); lines=open(p,encoding=\"utf-8\",errors=\"replace\").read().splitlines(); e=min(len(lines),e); print(\"\\n\".join(f\"{{i}}: {{lines[i-1]}}\" for i in range(s,e+1))); (print(f\"... [{{len(lines)-e}} more lines; total {{len(lines)}}]\") if e<len(lines) else None)' {} {} {}",
            sh_quote(path_str),
            start_line,
            end_arg
        );
        return sb.exec(&cmd, Some(15)).await;
    }

    let resolved = match resolve_host_path(
        path_str,
        sb,
        work_dir,
        artifacts_dir,
        inputs_dir,
        champion_dir,
        true,
    ) {
        Ok(p) => p,
        Err(e) => return quick_err(sb, &format!("read_file {}", path_str), &format!("[error: {}]", e)),
    };

    let raw = match fs::read(&resolved) {
        Ok(b) => b,
        Err(e) => {
            return quick_err(
                sb,
                &format!("read_file {}", path_str),
                &format!("[error reading {}: {}]", resolved.display(), e),
            )
        }
    };
    if raw.iter().take(512).any(|&b| b == 0) {
        return quick_ok(
            sb,
            &format!("read_file {}", path_str),
            format!("[binary file: {} ({} bytes)]", resolved.display(), raw.len()),
        );
    }

    let text = String::from_utf8_lossy(&raw);
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let s = start_line.min(total.max(1));
    let e = end_line
        .unwrap_or_else(|| (s + 300).min(total))
        .min(total);
    let mut out = String::new();
    if total > 0 && s <= e {
        for i in s..=e {
            out.push_str(&format!("{}: {}\n", i, lines[i - 1]));
        }
    }
    if e < total {
        out.push_str(&format!(
            "... [{} more lines; total {} lines in {}]\n",
            total - e,
            total,
            resolved.display()
        ));
    }
    // Cap at 18KB so one read_file never blows up context
    if out.len() > 18_000 {
        out = format!(
            "{}\n... [output clipped at 18KB; narrow start_line/end_line]",
            out.chars().take(18_000).collect::<String>()
        );
    }
    quick_ok(sb, &format!("read_file {}", path_str), out)
}

/// Execute `edit_file(path, target, replacement)` or multi-edit `edit_file(path, edits: [...])`.
pub async fn exec_edit_file(
    args: &Value,
    sb: &Sandbox,
    work_dir: &Path,
    artifacts_dir: &Path,
    inputs_dir: &Path,
    champion_dir: Option<&Path>,
    live_workspace: bool,
) -> ExecResult {
    let path_str = args
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if path_str.is_empty() {
        return quick_err(sb, "edit_file", "[error: missing required 'path' argument]");
    }

    let mut pairs: Vec<(String, String)> = Vec::new();
    if let Some(arr) = args.get("edits").and_then(|v| v.as_array()) {
        for item in arr {
            let t = item.get("target").and_then(|v| v.as_str()).unwrap_or("");
            let r = item
                .get("replacement")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !t.is_empty() {
                pairs.push((t.to_string(), r.to_string()));
            }
        }
    } else if let Some(t) = args.get("target").and_then(|v| v.as_str()) {
        let r = args
            .get("replacement")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !t.is_empty() {
            pairs.push((t.to_string(), r.to_string()));
        }
    }

    if pairs.is_empty() {
        return quick_err(
            sb,
            &format!("edit_file {}", path_str),
            "[error: provide non-empty 'target'+'replacement' or 'edits' array]",
        );
    }

    if live_workspace || matches!(sb.backend.as_str(), "docker" | "container") {
        let edits_json = serde_json::to_string(&pairs).unwrap_or_else(|_| "[]".to_string());
        let cmd = format!(
            "python3 -c 'import json,os,sys; p=os.path.expandvars(sys.argv[1]); edits=json.loads(sys.argv[2]); src=open(p,encoding=\"utf-8\").read();\nfor t,r in edits:\n if t not in src: sys.exit(f\"target not found in {{p}}: {{t[:80]!r}}\")\ntotal=0\nfor t,r in edits:\n total+=src.count(t); src=src.replace(t,r)\nopen(p,\"w\",encoding=\"utf-8\").write(src); print(f\"OK edited {{p}} ({{total}} replacement(s), {{len(src)}} bytes)\")' {} {}",
            sh_quote(path_str),
            sh_quote(&edits_json)
        );
        return sb.exec(&cmd, Some(15)).await;
    }

    let resolved = match resolve_host_path(
        path_str,
        sb,
        work_dir,
        artifacts_dir,
        inputs_dir,
        champion_dir,
        false, // write operations restricted to $KILN_WORK and $KILN_ARTIFACTS!
    ) {
        Ok(p) => p,
        Err(e) => return quick_err(sb, &format!("edit_file {}", path_str), &format!("[error: {}]", e)),
    };

    let orig = match fs::read_to_string(&resolved) {
        Ok(s) => s,
        Err(e) => {
            return quick_err(
                sb,
                &format!("edit_file {}", path_str),
                &format!("[error reading {}: {}]", resolved.display(), e),
            )
        }
    };

    let replace_all = args
        .get("replace_all")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // Atomic validation: verify every target exists (and is unique unless replace_all=true)
    for (i, (target, _)) in pairs.iter().enumerate() {
        let count = orig.matches(target.as_str()).count();
        if count == 0 {
            let preview: String = target.chars().take(90).collect();
            return quick_err(
                sb,
                &format!("edit_file {}", path_str),
                &format!(
                    "[error: edit #{} target not found verbatim in {} — target starts with {:?}. Use read_file to inspect exact lines.]",
                    i + 1,
                    resolved.display(),
                    preview
                ),
            );
        }
        if count > 1 && !replace_all {
            let preview: String = target.chars().take(90).collect();
            return quick_err(
                sb,
                &format!("edit_file {}", path_str),
                &format!(
                    "[error: edit #{} target matched {} times in {} (starts with {:?}). Include more surrounding lines to make it unique, or pass replace_all: true.]",
                    i + 1,
                    count,
                    resolved.display(),
                    preview
                ),
            );
        }
    }

    let mut updated = orig;
    let mut total_reps = 0usize;
    for (target, replacement) in &pairs {
        let count = updated.matches(target.as_str()).count();
        total_reps += count;
        updated = updated.replace(target.as_str(), replacement.as_str());
    }

    if let Err(e) = fs::write(&resolved, &updated) {
        return quick_err(
            sb,
            &format!("edit_file {}", path_str),
            &format!("[error writing {}: {}]", resolved.display(), e),
        );
    }

    quick_ok(
        sb,
        &format!("edit_file {}", path_str),
        format!(
            "OK edited {} ({} replacement(s), {} lines, {} bytes)",
            resolved.display(),
            total_reps,
            updated.lines().count(),
            updated.len()
        ),
    )
}

/// Execute `js_eval(code, timeout_sec?)` — Cloudflare Code Mode inside the OS sandbox.
/// Injects `globalThis.kiln` (`read`, `write`, `edit`, `files`, `grep`, `sh`, `check`, `mcp`).
pub async fn exec_js_eval(
    args: &Value,
    sb: &Sandbox,
    work_dir: &Path,
    seq: usize,
) -> ExecResult {
    let code = args
        .get("code")
        .or_else(|| args.get("script"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if code.is_empty() {
        return quick_err(sb, "js_eval", "[error: missing required 'code' argument]");
    }
    let timeout_sec = args
        .get("timeout_sec")
        .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.round() as u64)))
        .map(|t| t.clamp(1, 600));

    let kiln_dir = work_dir.join(".kiln");
    let _ = fs::create_dir_all(&kiln_dir);
    let prelude_host = kiln_dir.join("codemode_prelude.cjs");
    if !prelude_host.is_file() {
        let _ = fs::write(&prelude_host, CODEMODE_PRELUDE_JS);
    }

    let script_name = format!("cm_{:04}.cjs", seq);
    let script_host = kiln_dir.join(&script_name);
    let prelude_vis = format!("{}/.kiln/codemode_prelude.cjs", sb.work_path);
    let script_vis = format!("{}/.kiln/{}", sb.work_path, script_name);

    let wrapper = format!(
        "'use strict';\n\
         const kiln = require({});\n\
         globalThis.kiln = kiln;\n\
         (async () => {{\n\
           const __kiln_res = await (async () => {{\n\
         {}\n\
           }})();\n\
           if (__kiln_res !== undefined) {{\n\
             console.log(typeof __kiln_res === 'string' ? __kiln_res : JSON.stringify(__kiln_res, null, 2));\n\
           }}\n\
         }})().catch(err => {{\n\
           console.error(err && err.stack ? err.stack : String(err));\n\
           process.exit(1);\n\
         }});\n",
        serde_json::to_string(&prelude_vis).unwrap_or_else(|_| "\"./.kiln/codemode_prelude.cjs\"".to_string()),
        code
    );
    if let Err(e) = fs::write(&script_host, wrapper) {
        return quick_err(sb, "js_eval", &format!("[error writing js script: {}]", e));
    }

    let cmd = format!(
        "if ! command -v node >/dev/null 2>&1; then echo '[error: node not installed in sandbox; use bash]' >&2; exit 127; fi; node {}",
        sh_quote(&script_vis)
    );
    sb.exec(&cmd, timeout_sec).await
}

fn quick_ok(sb: &Sandbox, cmd: &str, output: String) -> ExecResult {
    let total_lines = output.lines().count();
    let total_bytes = output.len();
    ExecResult {
        command: cmd.to_string(),
        exit_code: 0,
        output,
        truncated: false,
        total_lines,
        total_bytes,
        spill_path: String::new(),
        cwd: sb.work_path.clone(),
        duration_s: 0.0,
        timed_out: false,
    }
}

fn quick_err(sb: &Sandbox, cmd: &str, msg: &str) -> ExecResult {
    ExecResult {
        command: cmd.to_string(),
        exit_code: 1,
        output: msg.to_string(),
        truncated: false,
        total_lines: 1,
        total_bytes: msg.len(),
        spill_path: String::new(),
        cwd: sb.work_path.clone(),
        duration_s: 0.0,
        timed_out: false,
    }
}

/// Summary of deterministic 3-way merge across two orthogonal component trees.
#[derive(Debug, Clone, Default)]
pub struct ThreeWayMergeReport {
    pub copied_disjoint: Vec<String>,
    pub clean_merged: Vec<String>,
    pub conflicts: Vec<String>,
}

impl ThreeWayMergeReport {
    pub fn format_brief(&self) -> String {
        if self.copied_disjoint.is_empty()
            && self.clean_merged.is_empty()
            && self.conflicts.is_empty()
        {
            return String::new();
        }
        let mut lines = vec!["## Automatic 3-Way Pre-Merge Summary (already applied in `$KILN_ARTIFACTS`)".to_string()];
        if !self.copied_disjoint.is_empty() {
            lines.push(format!(
                "- Disjoint files cleanly grafted from Component B: {}",
                self.copied_disjoint.join(", ")
            ));
        }
        if !self.clean_merged.is_empty() {
            lines.push(format!(
                "- Shared files cleanly 3-way merged via `git merge-file`: {}",
                self.clean_merged.join(", ")
            ));
        }
        if !self.conflicts.is_empty() {
            lines.push(format!(
                "- Files with overlapping edits (Component A kept; inspect `$KILN_CHAMPION` to graft Component B's changes manually): {}",
                self.conflicts.join(", ")
            ));
        }
        lines.join("\n") + "\n"
    }
}

fn collect_rel_files(root: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if !root.is_dir() {
        return out;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if is_ignored_dir_name(name) {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(p);
            } else if meta.is_file() {
                if let Ok(rel) = p.strip_prefix(root) {
                    out.insert(rel.to_string_lossy().to_string());
                }
            }
        }
    }
    out
}

/// Deterministic 3-way merge of `ours_dir` (Component A) + `theirs_dir` (Component B)
/// relative to common ancestor `base_dir` into `dst_dir`.
/// - Disjoint file additions/edits in `theirs` are copied straight into `dst_dir`.
/// - Non-overlapping hunks in shared text files are merged via `git merge-file -p`.
/// - True overlapping conflicts leave Component A intact and list the file in `conflicts`.
pub fn three_way_merge(
    base_dir: Option<&Path>,
    ours_dir: &Path,
    theirs_dir: &Path,
    dst_dir: &Path,
) -> anyhow::Result<ThreeWayMergeReport> {
    copy_tree_cow(ours_dir, dst_dir)?;
    // Purge stale compiled native artifacts so Composer always rebuilds fresh binaries!
    for rel in collect_rel_files(dst_dir) {
        let ext = Path::new(&rel)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "so" | "dylib" | "dll" | "o" | "a" | "pyc" | "pyo") {
            let _ = fs::remove_file(dst_dir.join(&rel));
        }
    }
    let mut report = ThreeWayMergeReport::default();

    let their_files = collect_rel_files(theirs_dir);
    let base_files = base_dir.map(collect_rel_files).unwrap_or_default();

    // Propagate clean deletions made ONLY by Component B (ours untouched vs base, theirs deleted)
    if let Some(bdir) = base_dir {
        for rel in &base_files {
            if !their_files.contains(rel) {
                let p_ours = ours_dir.join(rel);
                let p_base = bdir.join(rel);
                if let (Ok(bo), Ok(bb)) = (fs::read(&p_ours), fs::read(&p_base)) {
                    if bo == bb {
                        let _ = fs::remove_file(dst_dir.join(rel));
                        report.copied_disjoint.push(format!("(deleted) {}", rel));
                    }
                }
            }
        }
    }

    for rel in their_files {
        let p_theirs = theirs_dir.join(&rel);
        let p_ours = ours_dir.join(&rel);
        let p_dst = dst_dir.join(&rel);
        let p_base = base_dir.map(|b| b.join(&rel));

        let Ok(b_theirs) = fs::read(&p_theirs) else {
            continue;
        };
        if b_theirs.iter().take(512).any(|&b| b == 0) {
            continue;
        }

        if !p_ours.is_file() {
            // If file existed in base and Component B left it untouched, Component A deleted it -> do NOT resurrect!
            if let Some(ref pb) = p_base {
                if let Ok(b_base) = fs::read(pb) {
                    if b_base == b_theirs {
                        continue;
                    }
                }
            }
            if let Some(par) = p_dst.parent() {
                let _ = fs::create_dir_all(par);
            }
            if fs::write(&p_dst, &b_theirs).is_ok() {
                report.copied_disjoint.push(rel);
            }
            continue;
        }

        let Ok(b_ours) = fs::read(&p_ours) else {
            continue;
        };
        if b_ours == b_theirs {
            continue;
        }

        if let Some(ref pb) = p_base {
            if pb.is_file() {
                if let Ok(b_base) = fs::read(pb) {
                    if b_theirs == b_base {
                        continue;
                    }
                    if b_ours == b_base {
                        if fs::write(&p_dst, &b_theirs).is_ok() {
                            report.copied_disjoint.push(rel);
                        }
                        continue;
                    }
                    if let Ok(out) = Command::new("git")
                        .env("GIT_CONFIG_NOSYSTEM", "1")
                        .env("GIT_CONFIG_GLOBAL", "/dev/null")
                        .args(["merge-file", "-p"])
                        .arg(&p_ours)
                        .arg(pb)
                        .arg(&p_theirs)
                        .output()
                    {
                        if out.status.success() {
                            if fs::write(&p_dst, &out.stdout).is_ok() {
                                report.clean_merged.push(rel);
                                continue;
                            }
                        }
                    }
                }
            }
        }
        report.conflicts.push(rel);
    }

    Ok(report)
}
