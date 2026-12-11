//! Async OS sandboxes with global CPU exec_slots semaphore, nice(10) QoS,
//! zero-copy Seatbelt RO mounts, APFS CoW clones, and output capping/spilling.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use tokio::process::Command;
use tokio::sync::Semaphore;

use crate::mcp::write_mcp_cli;
use crate::teach::SkillInfo;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ExecResult {
    pub command: String,
    pub exit_code: i32,
    pub output: String,
    pub truncated: bool,
    pub total_lines: usize,
    pub total_bytes: usize,
    pub spill_path: String,
    pub cwd: String,
    pub duration_s: f64,
    pub timed_out: bool,
}

pub const NONINTERACTIVE_ENV: &[(&str, &str)] = &[
    ("CI", "1"),
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("GIT_EDITOR", "true"),
    ("EDITOR", "true"),
    ("VISUAL", "true"),
    ("DEBIAN_FRONTEND", "noninteractive"),
    ("TERM", "dumb"),
    ("NO_COLOR", "1"),
    ("PYTHONUNBUFFERED", "1"),
    ("PIP_NO_INPUT", "1"),
    // Prevent thread bombs when 30-1000 agents run concurrently
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("RAYON_NUM_THREADS", "2"),
    ("MAKEFLAGS", "-j2"),
];

pub fn default_exec_slots() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 16)
}

pub fn which(name: &str) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    for extra in ["/usr/local/bin", "/opt/homebrew/bin", "/usr/bin", "/bin"] {
        dirs.push(PathBuf::from(extra));
    }
    for d in dirs {
        let cand = d.join(name);
        if cand.is_file() {
            if let Ok(meta) = fs::metadata(&cand) {
                if meta.permissions().mode() & 0o111 != 0 {
                    return Some(cand);
                }
            }
        }
    }
    None
}

pub fn detect_sandbox_backend(preferred: &str) -> String {
    if preferred != "auto" {
        return preferred.to_string();
    }

    // 1. Apple native Linux microVM container runtime (only if daemon is running)
    if let Some(bin) = which("container") {
        if std::process::Command::new(bin)
            .arg("ls")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return "container".to_string();
        }
    }

    // 2. Docker daemon
    if let Some(bin) = which("docker") {
        if std::process::Command::new(bin)
            .arg("info")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return "docker".to_string();
        }
    }

    // 3. macOS native Seatbelt (zero resident RAM per agent!)
    #[cfg(target_os = "macos")]
    if Path::new("/usr/bin/sandbox-exec").is_file() {
        if std::process::Command::new("/usr/bin/sandbox-exec")
            .args(["-p", "(version 1)(allow default)(deny network*)", "/bin/echo", "ok"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return "seatbelt".to_string();
        }
    }

    "none".to_string()
}

/// Fast CoW clone (APFS `cp -cR` on macOS, `--reflink=auto` on Linux) with recursive fallback.
/// For large multi-file repos containing `node_modules`/`target`/`.venv`/`.git`, skips copying
/// heavyweight build caches and symlinks `node_modules` so parallel ants spin up in <50ms.
pub fn copy_tree_cow(src: &Path, dst: &Path) -> Result<()> {
    if dst.exists() {
        make_writable_tree(dst);
        fs::remove_dir_all(dst)?;
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }

    let has_heavy_deps = ["node_modules", "target", ".venv", ".next"]
        .iter()
        .any(|d| src.join(d).exists());
    if has_heavy_deps {
        return copy_repo_fast(src, dst);
    }

    #[cfg(target_os = "macos")]
    {
        if std::process::Command::new("/bin/cp")
            .args(["-cR"])
            .arg(src)
            .arg(dst)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return Ok(());
        }
    }

    #[cfg(target_os = "linux")]
    {
        if std::process::Command::new("cp")
            .args(["-a", "--reflink=auto"])
            .arg(src)
            .arg(dst)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return Ok(());
        }
    }

    copy_dir_recursive(src, dst)
}

/// Atomically stage and promote `src` -> `dst` so an interrupted promotion never leaves `dst` empty or partial.
pub fn promote_tree_atomic(src: &Path, dst: &Path) -> Result<()> {
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let stem = dst.file_name().and_then(|s| s.to_str()).unwrap_or("artifacts");
    let pid = std::process::id();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let stage = parent.join(format!(".{}.stage.{}.{}", stem, pid, nonce));
    let backup = parent.join(format!(".{}.prev.{}.{}", stem, pid, nonce));

    copy_tree_cow(src, &stage)?;
    let had_dst = fs::symlink_metadata(dst).is_ok();
    if had_dst {
        if fs::symlink_metadata(&backup).is_ok() {
            let _ = fs::remove_dir_all(&backup);
            let _ = fs::remove_file(&backup);
        }
        fs::rename(dst, &backup)?;
    }
    if let Err(e) = fs::rename(&stage, dst) {
        if had_dst && backup.exists() {
            let _ = fs::rename(&backup, dst);
        }
        let _ = fs::remove_dir_all(&stage);
        return Err(e.into());
    }
    if backup.exists() {
        let _ = fs::remove_dir_all(&backup);
    }
    Ok(())
}

/// Fast multi-file repo clone: copies source files cleanly, skips `.git`/`target`/`.venv`/`.next`,
/// and symlinks `node_modules` to the canonical read-only source install for zero-copy instant startup.
pub fn copy_repo_fast(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let fname = entry.file_name();
        let name = fname.to_string_lossy();
        if matches!(
            name.as_ref(),
            ".git" | ".kiln" | "target" | ".venv" | "venv" | ".next" | "__pycache__"
        ) {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&fname);
        if name == "node_modules" {
            let target_real = fs::canonicalize(&from).unwrap_or(from);
            #[cfg(unix)]
            {
                let _ = std::os::unix::fs::symlink(target_real, to);
            }
            continue;
        }
        let ty = entry.file_type()?;
        if ty.is_dir() {
            copy_repo_fast(&from, &to)?;
        } else if ty.is_file() {
            fs::copy(&from, &to)?;
        } else if ty.is_symlink() {
            if let Ok(link_target) = fs::read_link(&from) {
                #[cfg(unix)]
                {
                    let _ = std::os::unix::fs::symlink(link_target, to);
                }
            }
        }
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let to = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &to)?;
        } else if ty.is_file() {
            fs::copy(entry.path(), to)?;
        }
    }
    Ok(())
}

pub fn make_writable_tree(path: &Path) {
    if fs::symlink_metadata(path).is_err() {
        return;
    }
    let mut stack = vec![path.to_path_buf()];
    while let Some(cur) = stack.pop() {
        if let Ok(meta) = fs::symlink_metadata(&cur) {
            if meta.file_type().is_symlink() {
                continue;
            }
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o200);
            let _ = fs::set_permissions(&cur, perms);
            if meta.is_dir() {
                if let Ok(rd) = fs::read_dir(&cur) {
                    for e in rd.flatten() {
                        stack.push(e.path());
                    }
                }
            }
        }
    }
}

fn lock_readonly_tree(path: &Path) {
    let mut dirs = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    while let Some(cur) = stack.pop() {
        if let Ok(meta) = fs::symlink_metadata(&cur) {
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                dirs.push(cur.clone());
                if let Ok(rd) = fs::read_dir(&cur) {
                    for e in rd.flatten() {
                        stack.push(e.path());
                    }
                }
            } else {
                let mut perms = meta.permissions();
                perms.set_mode(perms.mode() & !0o222);
                let _ = fs::set_permissions(&cur, perms);
            }
        }
    }
    for d in dirs.into_iter().rev() {
        if let Ok(meta) = fs::symlink_metadata(&d) {
            if meta.file_type().is_symlink() {
                continue;
            }
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() & !0o222);
            let _ = fs::set_permissions(&d, perms);
        }
    }
}

pub fn sh_quote(s: &str) -> String {
    if s.is_empty() {
        return "''".to_string();
    }
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

pub fn truncate_and_spill(
    raw_output: &str,
    spill_host_path: &Path,
    spill_visible_path: &str,
    max_lines: usize,
    max_chars: usize,
) -> (String, bool, usize, usize) {
    if let Some(p) = spill_host_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let _ = fs::write(spill_host_path, raw_output.as_bytes());

    let total_bytes = raw_output.len();
    let lines: Vec<&str> = raw_output.lines().collect();
    let total_lines = lines.len();

    if total_lines <= max_lines && raw_output.len() <= max_chars {
        return (raw_output.to_string(), false, total_lines, total_bytes);
    }

    let half_lines = (max_lines / 2).max(1).min(total_lines / 2);
    let mut combined = if total_lines > max_lines && half_lines > 0 {
        let head = lines[..half_lines].join("\n");
        let tail = lines[total_lines - half_lines..].join("\n");
        let omitted = total_lines.saturating_sub(2 * half_lines);
        format!(
            "{}\n... [truncated {} lines ({} total, {} bytes); full output saved at {}] ...\n{}",
            head, omitted, total_lines, total_bytes, spill_visible_path, tail
        )
    } else {
        raw_output.to_string()
    };

    if combined.len() > max_chars {
        let half_c = (max_chars.saturating_sub(180) / 2).max(400);
        let head_str: String = combined.chars().take(half_c).collect();
        let total_chars = combined.chars().count();
        let tail_str: String = combined
            .chars()
            .skip(total_chars.saturating_sub(half_c))
            .collect();
        combined = format!(
            "{}\n... [truncated to {} chars ({} lines, {} bytes); full output saved at {}] ...\n{}",
            head_str, max_chars, total_lines, total_bytes, spill_visible_path, tail_str
        );
    }

    (combined, true, total_lines, total_bytes)
}

fn is_secret_env(key: &str) -> bool {
    let u = key.to_ascii_uppercase();
    u.contains("API_KEY") || u.contains("TOKEN") || u.contains("SECRET") || u.contains("PASSWORD")
}

#[derive(Debug, Clone)]
pub struct SandboxConfig {
    pub backend: String,
    pub image: String,
    pub allow_network: bool,
    pub cmd_timeout_s: u64,
    pub max_output_lines: usize,
    pub max_output_chars: usize,
    pub cpus: u32,
    pub memory: String,
    pub exec_slots: Arc<Semaphore>,
}

pub struct Sandbox {
    pub backend: String,
    pub host_inputs: PathBuf,
    pub host_work: PathBuf,
    pub host_artifacts: PathBuf,
    pub host_tmp: PathBuf,
    host_ro_inputs: PathBuf,
    host_ro_champion: PathBuf,
    host_out_dir: PathBuf,
    host_bin_dir: PathBuf,
    host_cwd_file: PathBuf,
    host_champion_src: Option<PathBuf>,
    host_mcp_socket: Option<PathBuf>,
    extra_skills: Vec<SkillInfo>,
    extra_checks: Vec<PathBuf>,
    cfg: SandboxConfig,

    pub inputs_path: String,
    pub work_path: String,
    pub artifacts_path: String,
    pub champion_path: Option<String>,
    out_path: String,
    bin_path: String,
    cwd_file_path: String,
    mcp_socket_path: Option<String>,

    staged_inputs_separately: bool,
    staged_champion_separately: bool,
    container_name: Option<String>,
    seatbelt_profile: Option<PathBuf>,
    seq: AtomicUsize,
}

impl Sandbox {
    pub fn new(
        cfg: SandboxConfig,
        inputs_dir: &Path,
        work_dir: &Path,
        artifacts_dir: &Path,
        extra_skills: Vec<SkillInfo>,
        extra_checks: Vec<PathBuf>,
        champion_dir: Option<&Path>,
        mcp_socket: Option<&Path>,
    ) -> Result<Self> {
        let backend = detect_sandbox_backend(&cfg.backend);
        if backend == "none" {
            bail!("No isolated OS sandbox backend (container, docker, or macOS seatbelt) was detected. Install Docker/Apple container or explicitly pass `--sandbox local` to run unsandboxed.");
        }
        let host_inputs = fs::canonicalize(inputs_dir)?;
        fs::create_dir_all(work_dir)?;
        fs::create_dir_all(artifacts_dir)?;
        let host_work = fs::canonicalize(work_dir)?;
        let host_artifacts = fs::canonicalize(artifacts_dir)?;
        let run_root = host_work
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| host_work.clone());
        let host_tmp = run_root.join(".tmp");
        let host_ro_inputs = run_root.join(".inputs_ro");
        let host_ro_champion = run_root.join(".champion_ro");
        let host_meta = host_work.join(".kiln");
        let host_out_dir = host_meta.join("out");
        let host_bin_dir = host_meta.join("bin");
        let host_cwd_file = host_meta.join("cwd");

        let host_champion_src = match champion_dir {
            Some(c) if c.is_dir() => Some(fs::canonicalize(c)?),
            _ => None,
        };
        let host_mcp_socket = match mcp_socket {
            Some(s) => Some(fs::canonicalize(s).unwrap_or_else(|_| s.to_path_buf())),
            None => None,
        };

        let needs_extra_inputs_staging = !extra_skills
            .iter()
            .all(|s| s.host_dir.starts_with(&host_inputs))
            || !extra_checks.is_empty();

        // Zero-copy RO inputs in Seatbelt when nothing extra needs merging!
        let staged_inputs_separately =
            backend == "local" || (backend == "seatbelt" && needs_extra_inputs_staging);
        let staged_champion_separately = backend == "local" && host_champion_src.is_some();

        let (inputs_path, work_path, artifacts_path, champion_path, out_path, bin_path, cwd_file_path, mcp_socket_path) =
            if backend == "container" || backend == "docker" {
                (
                    "/inputs".to_string(),
                    "/work".to_string(),
                    "/artifacts".to_string(),
                    host_champion_src.as_ref().map(|_| "/champion".to_string()),
                    "/work/.kiln/out".to_string(),
                    "/work/.kiln/bin".to_string(),
                    "/work/.kiln/cwd".to_string(),
                    host_mcp_socket.as_ref().map(|_| "/run/kiln-mcp.sock".to_string()),
                )
            } else {
                let ip = if staged_inputs_separately {
                    host_ro_inputs.display().to_string()
                } else {
                    host_inputs.display().to_string()
                };
                let cp = if let Some(ref csrc) = host_champion_src {
                    if staged_champion_separately {
                        Some(host_ro_champion.display().to_string())
                    } else {
                        Some(csrc.display().to_string())
                    }
                } else {
                    None
                };
                (
                    ip,
                    host_work.display().to_string(),
                    host_artifacts.display().to_string(),
                    cp,
                    host_out_dir.display().to_string(),
                    host_bin_dir.display().to_string(),
                    host_cwd_file.display().to_string(),
                    host_mcp_socket.as_ref().map(|s| s.display().to_string()),
                )
            };

        Ok(Self {
            backend,
            host_inputs,
            host_work,
            host_artifacts,
            host_tmp,
            host_ro_inputs,
            host_ro_champion,
            host_out_dir,
            host_bin_dir,
            host_cwd_file,
            host_champion_src,
            host_mcp_socket,
            extra_skills,
            extra_checks,
            cfg,
            inputs_path,
            work_path,
            artifacts_path,
            champion_path,
            out_path,
            bin_path,
            cwd_file_path,
            mcp_socket_path,
            staged_inputs_separately,
            staged_champion_separately,
            container_name: None,
            seatbelt_profile: None,
            seq: AtomicUsize::new(0),
        })
    }

    pub async fn start(&mut self) -> Result<()> {
        fs::create_dir_all(&self.host_tmp)?;
        fs::create_dir_all(&self.host_out_dir)?;
        fs::write(&self.host_cwd_file, &self.work_path)?;
        if self.host_mcp_socket.is_some() {
            write_mcp_cli(&self.host_bin_dir)?;
        }

        if self.backend == "container" || self.backend == "docker" {
            self.start_container().await?;
        } else {
            if self.staged_inputs_separately {
                copy_tree_cow(&self.host_inputs, &self.host_ro_inputs)?;
                if !self.extra_skills.is_empty() {
                    let sdst = self.host_ro_inputs.join("skills");
                    fs::create_dir_all(&sdst)?;
                    for sk in &self.extra_skills {
                        if let Some(fname) = sk.host_dir.file_name() {
                            let target = sdst.join(fname);
                            if !target.exists() {
                                copy_tree_cow(&sk.host_dir, &target)?;
                            }
                        }
                    }
                }
                if !self.extra_checks.is_empty() {
                    let cdst = self.host_ro_inputs.join("ratchet_checks");
                    fs::create_dir_all(&cdst)?;
                    for chk in &self.extra_checks {
                        if chk.is_file() {
                            if let Some(fname) = chk.file_name() {
                                fs::copy(chk, cdst.join(fname))?;
                            }
                        }
                    }
                }
                lock_readonly_tree(&self.host_ro_inputs);
            }
            if self.staged_champion_separately {
                if let Some(ref csrc) = self.host_champion_src {
                    copy_tree_cow(csrc, &self.host_ro_champion)?;
                    lock_readonly_tree(&self.host_ro_champion);
                }
            }
            if self.backend == "seatbelt" {
                self.write_seatbelt_profile()?;
            }
        }
        Ok(())
    }

    async fn start_container(&mut self) -> Result<()> {
        let bin = which(&self.backend).unwrap_or_else(|| PathBuf::from(&self.backend));
        let suffix = format!(
            "{:08x}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u32)
                .unwrap_or(0)
        );
        let name = format!("kiln-{}", suffix);
        let mut cmd = Command::new(bin);
        cmd.args(["run", "-d", "--rm", "--name", &name]);
        if self.backend == "container" {
            cmd.args(["-c", &self.cfg.cpus.to_string(), "-m", &self.cfg.memory]);
        } else {
            cmd.args(["--cpus", &self.cfg.cpus.to_string(), "--memory", &self.cfg.memory]);
        }
        cmd.args([
            "-w",
            "/work",
            "--mount",
            &format!("type=bind,source={},target=/inputs,readonly", self.host_inputs.display()),
            "--mount",
            &format!("type=bind,source={},target=/work", self.host_work.display()),
            "--mount",
            &format!("type=bind,source={},target=/artifacts", self.host_artifacts.display()),
        ]);
        for sk in &self.extra_skills {
            if !sk.host_dir.starts_with(&self.host_inputs) {
                if let Some(fname) = sk.host_dir.file_name().and_then(|s| s.to_str()) {
                    cmd.args([
                        "--mount",
                        &format!(
                            "type=bind,source={},target=/inputs/skills/{},readonly",
                            sk.host_dir.display(),
                            fname
                        ),
                    ]);
                }
            }
        }
        for chk in &self.extra_checks {
            if let Some(fname) = chk.file_name().and_then(|s| s.to_str()) {
                cmd.args([
                    "--mount",
                    &format!(
                        "type=bind,source={},target=/inputs/ratchet_checks/{},readonly",
                        chk.display(),
                        fname
                    ),
                ]);
            }
        }
        if let Some(ref csrc) = self.host_champion_src {
            cmd.args([
                "--mount",
                &format!("type=bind,source={},target=/champion,readonly", csrc.display()),
                "-e",
                "KILN_CHAMPION=/champion",
            ]);
        }
        if let Some(ref sock) = self.host_mcp_socket {
            if self.backend == "container" {
                cmd.args([
                    "--publish-socket",
                    &format!("{}:/run/kiln-mcp.sock", sock.display()),
                ]);
            } else {
                cmd.args([
                    "--mount",
                    &format!("type=bind,source={},target=/run/kiln-mcp.sock", sock.display()),
                ]);
            }
            cmd.args(["-e", "KILN_MCP_SOCKET=/run/kiln-mcp.sock"]);
        }
        if !self.cfg.allow_network {
            cmd.args(["--network", "none"]);
        }
        for (k, v) in NONINTERACTIVE_ENV {
            cmd.args(["-e", &format!("{}={}", k, v)]);
        }
        cmd.args([
            "-e",
            "KILN_INPUTS=/inputs",
            "-e",
            "KILN_WORK=/work",
            "-e",
            "KILN_ARTIFACTS=/artifacts",
            &self.cfg.image,
            "sleep",
            "infinity",
        ]);
        let out = cmd.output().await?;
        if !out.status.success() {
            bail!(
                "Failed to start {} container: {}",
                self.backend,
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        self.container_name = Some(name);
        Ok(())
    }

    fn write_seatbelt_profile(&mut self) -> Result<()> {
        let esc = |p: &Path| {
            p.display()
                .to_string()
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
        };
        let mut lines = vec![
            "(version 1)".to_string(),
            "(allow default)".to_string(),
            "(deny file-write*)".to_string(),
            format!("(allow file-write* (subpath \"{}\"))", esc(&self.host_work)),
            format!("(allow file-write* (subpath \"{}\"))", esc(&self.host_artifacts)),
            format!("(allow file-write* (subpath \"{}\"))", esc(&self.host_tmp)),
            "(allow file-write* (literal \"/dev/null\"))".to_string(),
            "(allow file-write* (literal \"/dev/dtracehelper\"))".to_string(),
            "(allow file-write* (literal \"/dev/tty\"))".to_string(),
            format!("(deny file-write* (subpath \"{}\"))", esc(&self.host_inputs)),
        ];
        if self.staged_inputs_separately {
            lines.push(format!("(deny file-write* (subpath \"{}\"))", esc(&self.host_ro_inputs)));
        }
        if let Some(ref csrc) = self.host_champion_src {
            lines.push(format!("(deny file-write* (subpath \"{}\"))", esc(csrc)));
        }
        if let Ok(real_home) = std::env::var("HOME") {
            for secret_entry in [
                ".ssh",
                ".aws",
                ".gnupg",
                ".config/gh",
                ".config/secrets",
                ".kube",
                ".kiln.env",
                ".env",
            ] {
                let sp = Path::new(&real_home).join(secret_entry);
                if fs::symlink_metadata(&sp).is_ok() {
                    lines.push(format!("(deny file-read* (subpath \"{}\"))", esc(&sp)));
                }
            }
        }
        if !self.cfg.allow_network {
            lines.push("(deny network*)".to_string());
            lines.push("(allow network* (local ip \"localhost:*\"))".to_string());
            lines.push("(allow network* (remote ip \"localhost:*\"))".to_string());
            if let Some(ref sock) = self.host_mcp_socket {
                lines.push(format!(
                    "(allow network-outbound (remote unix-socket (path-literal \"{}\")))",
                    esc(sock)
                ));
            }
        }
        let run_root = self.host_work.parent().unwrap_or(&self.host_work);
        let profile = run_root.join(".sandbox.sb");
        fs::write(&profile, lines.join("\n") + "\n")?;
        self.seatbelt_profile = Some(profile);
        Ok(())
    }

    fn wrap_script(&self, command: &str) -> String {
        let cwd_q = sh_quote(&self.cwd_file_path);
        let work_q = sh_quote(&self.work_path);
        let mut preamble = String::new();
        if self.backend == "seatbelt" || self.backend == "local" {
            let tmp_q = sh_quote(&self.host_tmp.display().to_string());
            preamble.push_str(&format!("export TMPDIR={}\nexport HOME={}\n", tmp_q, tmp_q));
        }
        if let Some(ref sock) = self.mcp_socket_path {
            preamble.push_str(&format!(
                "export PATH={}:\"$PATH\"\nexport KILN_MCP_SOCKET={}\n",
                sh_quote(&self.bin_path),
                sh_quote(sock)
            ));
        }
        format!(
            "{}__kiln_cwd=\"$(cat {} 2>/dev/null || echo {})\"\ncd \"$__kiln_cwd\" 2>/dev/null || cd {}\n{}\n__kiln_rc=$?\npwd > {} 2>/dev/null || true\nexit $__kiln_rc\n",
            preamble, cwd_q, work_q, work_q, command, cwd_q
        )
    }

    pub async fn exec(&self, command: &str, timeout_override_s: Option<u64>) -> ExecResult {
        // Acquire bounded CPU execution slot so 1,000 concurrent agents never fork-bomb the host.
        let _permit = self.cfg.exec_slots.acquire().await.expect("exec_slots semaphore");

        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let timeout_s = timeout_override_s.unwrap_or(self.cfg.cmd_timeout_s);
        let script = self.wrap_script(command);
        let start = Instant::now();

        let mut cmd = if self.backend == "container" || self.backend == "docker" {
            let bin = which(&self.backend).unwrap_or_else(|| PathBuf::from(&self.backend));
            let mut c = Command::new(bin);
            c.args([
                "exec",
                self.container_name.as_deref().unwrap_or(""),
                "bash",
                "-c",
                &script,
            ]);
            c
        } else {
            let mut c = if self.backend == "seatbelt" {
                let mut sc = Command::new("/usr/bin/sandbox-exec");
                sc.args([
                    "-f",
                    self.seatbelt_profile
                        .as_deref()
                        .and_then(|p| p.to_str())
                        .unwrap_or(""),
                    "/bin/bash",
                    "-c",
                    &script,
                ]);
                sc
            } else {
                let mut lc = Command::new("/bin/bash");
                lc.args(["-c", &script]);
                lc
            };
            c.env_clear();
            for (k, v) in std::env::vars() {
                if !is_secret_env(&k) {
                    c.env(k, v);
                }
            }
            for (k, v) in NONINTERACTIVE_ENV {
                c.env(k, v);
            }
            if let Ok(real_home) = std::env::var("HOME") {
                if std::env::var_os("CARGO_HOME").is_none() {
                    let ch = Path::new(&real_home).join(".cargo");
                    if ch.is_dir() {
                        c.env("CARGO_HOME", ch);
                    }
                }
                if std::env::var_os("RUSTUP_HOME").is_none() {
                    let rh = Path::new(&real_home).join(".rustup");
                    if rh.is_dir() {
                        c.env("RUSTUP_HOME", rh);
                    }
                }
            }
            c.env("HOME", &self.host_tmp);
            c.env("TMPDIR", &self.host_tmp);
            c.env("KILN_INPUTS", &self.inputs_path);
            c.env("KILN_WORK", &self.work_path);
            c.env("KILN_ARTIFACTS", &self.artifacts_path);
            if let Some(ref cp) = self.champion_path {
                c.env("KILN_CHAMPION", cp);
            }
            c.current_dir(&self.host_work);
            c
        };

        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // Isolate process group + lower scheduling priority (nice +10) so desktop stays snappy.
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                libc::setpriority(libc::PRIO_PROCESS, 0, 10);
                Ok(())
            });
        }

        let (rc, raw_out, timed_out) = run_child_with_timeout(cmd, Duration::from_secs(timeout_s)).await;
        let duration_s = (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;

        let spill_host = self.host_out_dir.join(format!("{:03}.log", seq));
        let spill_vis = format!("{}/{:03}.log", self.out_path, seq);
        let (bounded, truncated, total_lines, total_bytes) = truncate_and_spill(
            &raw_out,
            &spill_host,
            &spill_vis,
            self.cfg.max_output_lines,
            self.cfg.max_output_chars,
        );

        let cur_cwd = fs::read_to_string(&self.host_cwd_file)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.work_path.clone());

        ExecResult {
            command: command.to_string(),
            exit_code: rc,
            output: bounded,
            truncated,
            total_lines,
            total_bytes,
            spill_path: spill_vis,
            cwd: cur_cwd,
            duration_s,
            timed_out,
        }
    }

    pub async fn run_check_script(&self, host_check_path: &Path, timeout_s: u64) -> (i32, String, f64) {
        let _permit = self.cfg.exec_slots.acquire().await.expect("exec_slots semaphore");
        let start = Instant::now();
        let rel_name = host_check_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("check.sh");

        let mut cmd = if (self.backend == "container" || self.backend == "docker")
            && self.container_name.is_some()
        {
            let bin = which(&self.backend).unwrap_or_else(|| PathBuf::from(&self.backend));
            let orig_dir = self.host_inputs.join("checks");
            let is_orig = host_check_path.parent() == Some(orig_dir.as_path());
            let target = if is_orig {
                format!("/inputs/checks/{}", rel_name)
            } else {
                format!("/inputs/ratchet_checks/{}", rel_name)
            };
            let runner = if rel_name.ends_with(".py") {
                format!("python3 {}", sh_quote(&target))
            } else {
                format!("bash {}", sh_quote(&target))
            };
            let mut c = Command::new(bin);
            c.args([
                "exec",
                self.container_name.as_deref().unwrap_or(""),
                "bash",
                "-c",
                &format!("cd /artifacts && {}", runner),
            ]);
            c
        } else {
            let mut c = if self.backend == "seatbelt" {
                let mut sc = Command::new("/usr/bin/sandbox-exec");
                sc.args([
                    "-f",
                    self.seatbelt_profile
                        .as_deref()
                        .and_then(|p| p.to_str())
                        .unwrap_or(""),
                ]);
                if rel_name.ends_with(".py") {
                    sc.arg("python3").arg(host_check_path);
                } else {
                    sc.arg("/bin/bash").arg(host_check_path);
                }
                sc
            } else if rel_name.ends_with(".py") {
                let mut pc = Command::new("python3");
                pc.arg(host_check_path);
                pc
            } else {
                let mut bc = Command::new("/bin/bash");
                bc.arg(host_check_path);
                bc
            };
            c.env_clear();
            for (k, v) in std::env::vars() {
                if !is_secret_env(&k) {
                    c.env(k, v);
                }
            }
            for (k, v) in NONINTERACTIVE_ENV {
                c.env(k, v);
            }
            if let Ok(real_home) = std::env::var("HOME") {
                if std::env::var_os("CARGO_HOME").is_none() {
                    let ch = Path::new(&real_home).join(".cargo");
                    if ch.is_dir() {
                        c.env("CARGO_HOME", ch);
                    }
                }
                if std::env::var_os("RUSTUP_HOME").is_none() {
                    let rh = Path::new(&real_home).join(".rustup");
                    if rh.is_dir() {
                        c.env("RUSTUP_HOME", rh);
                    }
                }
            }
            c.env("HOME", &self.host_tmp);
            c.env("KILN_INPUTS", &self.host_inputs);
            c.env("KILN_WORK", &self.host_work);
            c.env("KILN_ARTIFACTS", &self.host_artifacts);
            c.env("TMPDIR", &self.host_tmp);
            c.current_dir(&self.host_artifacts);
            c
        };

        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                libc::setpriority(libc::PRIO_PROCESS, 0, 10);
                Ok(())
            });
        }

        let (rc, out, _) = run_child_with_timeout(cmd, Duration::from_secs(timeout_s)).await;
        let dur = (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
        (rc, out, dur)
    }

    pub async fn close(&mut self) {
        if let Some(name) = self.container_name.take() {
            if self.backend == "container" || self.backend == "docker" {
                let bin = which(&self.backend).unwrap_or_else(|| PathBuf::from(&self.backend));
                let _ = Command::new(bin)
                    .args(["stop", &name])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .await;
            }
        }
        if self.staged_inputs_separately && self.host_ro_inputs.exists() {
            make_writable_tree(&self.host_ro_inputs);
            let _ = fs::remove_dir_all(&self.host_ro_inputs);
        }
        if self.staged_champion_separately && self.host_ro_champion.exists() {
            make_writable_tree(&self.host_ro_champion);
            let _ = fs::remove_dir_all(&self.host_ro_champion);
        }
        if let Some(p) = self.seatbelt_profile.take() {
            let _ = fs::remove_file(p);
        }
    }
}

async fn run_child_with_timeout(mut cmd: Command, timeout: Duration) -> (i32, String, bool) {
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (127, format!("[kiln: failed to spawn command: {}]", e), false),
    };
    let pid = child.id();

    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();

    let read_out = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut s) = stdout {
            let _ = tokio::io::AsyncReadExt::read_to_end(s, &mut buf).await;
        }
        buf
    });
    let read_err = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut s) = stderr {
            let _ = tokio::io::AsyncReadExt::read_to_end(s, &mut buf).await;
        }
        buf
    });

    match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => {
            // Bound pipe drain so background daemons holding stdout/stderr open can NEVER deadlock exec_slots!
            let drain = Duration::from_millis(500);
            let out_res = tokio::time::timeout(drain, read_out).await;
            let err_res = tokio::time::timeout(drain, read_err).await;
            // Always tear down the child process group so detached background helpers cannot
            // outlive the sandbox exec call and race host reads/promotion!
            if let Some(p) = pid {
                unsafe {
                    libc::killpg(p as libc::pid_t, libc::SIGKILL);
                }
            }
            let out_b = out_res.ok().and_then(|r| r.ok()).unwrap_or_default();
            let err_b = err_res.ok().and_then(|r| r.ok()).unwrap_or_default();
            let mut combined = String::from_utf8_lossy(&out_b).into_owned();
            if !err_b.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&String::from_utf8_lossy(&err_b));
            }
            (status.code().unwrap_or(1), combined, false)
        }
        Ok(Err(e)) => (1, format!("[kiln: wait error: {}]", e), false),
        Err(_) => {
            if let Some(p) = pid {
                unsafe {
                    libc::killpg(p as libc::pid_t, libc::SIGTERM);
                }
                tokio::time::sleep(Duration::from_millis(300)).await;
                unsafe {
                    libc::killpg(p as libc::pid_t, libc::SIGKILL);
                }
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            let out_b = tokio::time::timeout(Duration::from_secs(1), read_out)
                .await
                .ok()
                .and_then(|r| r.ok())
                .unwrap_or_default();
            let err_b = tokio::time::timeout(Duration::from_secs(1), read_err)
                .await
                .ok()
                .and_then(|r| r.ok())
                .unwrap_or_default();
            let mut combined = String::from_utf8_lossy(&out_b).into_owned();
            combined.push_str(&String::from_utf8_lossy(&err_b));
            combined.push_str(&format!("\n[kiln: command timed out after {}s]", timeout.as_secs()));
            (124, combined, true)
        }
    }
}
