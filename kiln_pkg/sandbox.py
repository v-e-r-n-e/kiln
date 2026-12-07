"""OS-level sandboxes for headless bash execution.

Backends:
  - container : Apple native Linux microVM containers (/usr/local/bin/container)
  - docker    : Docker Linux containers
  - seatbelt  : macOS kernel sandbox-exec (blocks network + writes outside work/artifacts/tmp)
  - local     : Isolated directory fallback with chmod read-only inputs snapshot
"""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import signal
import stat
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .mcp import write_mcp_cli
from .teach import SkillInfo


@dataclass
class ExecResult:
    command: str
    exit_code: int
    output: str
    truncated: bool
    total_lines: int
    total_bytes: int
    spill_path: str
    cwd: str
    duration_s: float
    timed_out: bool = False


NONINTERACTIVE_ENV: dict[str, str] = {
    "CI": "1",
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "GIT_EDITOR": "true",
    "EDITOR": "true",
    "VISUAL": "true",
    "DEBIAN_FRONTEND": "noninteractive",
    "TERM": "dumb",
    "NO_COLOR": "1",
    "PYTHONUNBUFFERED": "1",
    "PIP_NO_INPUT": "1",
}


def _which(name: str) -> str | None:
    search_path = os.environ.get("PATH", "")
    extra = "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
    return shutil.which(name, path=f"{search_path}:{extra}")


def detect_sandbox_backend(preferred: str = "auto") -> str:
    """Resolve 'auto' to the strongest working OS sandbox backend on this host."""
    if preferred != "auto":
        return preferred

    # 1. Apple native Linux microVM container runtime
    container_bin = _which("container")
    if container_bin:
        try:
            r = subprocess.run(
                [container_bin, "ls"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            if r.returncode == 0:
                return "container"
        except Exception:
            pass

    # 2. Docker daemon
    docker_bin = _which("docker")
    if docker_bin:
        try:
            r = subprocess.run(
                [docker_bin, "info"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            if r.returncode == 0:
                return "docker"
        except Exception:
            pass

    # 3. macOS native Seatbelt sandbox-exec (probe to confirm not inside a nested sandbox)
    if platform.system() == "Darwin" and _which("sandbox-exec"):
        try:
            r = subprocess.run(
                [
                    "/usr/bin/sandbox-exec",
                    "-p",
                    "(version 1)(allow default)(deny network*)",
                    "/bin/echo",
                    "ok",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=3,
            )
            if r.returncode == 0:
                return "seatbelt"
        except Exception:
            pass

    return "local"


def _copy_readonly_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        _make_writable_tree(dst)
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for root, dirs, files in os.walk(dst, topdown=False):
        for f in files:
            p = Path(root) / f
            mode = p.stat().st_mode
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        for d in dirs:
            p = Path(root) / d
            mode = p.stat().st_mode
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    mode = dst.stat().st_mode
    dst.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _make_writable_tree(path: Path) -> None:
    if not path.exists():
        return
    for root, dirs, files in os.walk(path):
        rp = Path(root)
        try:
            rp.chmod(rp.stat().st_mode | stat.S_IWUSR)
        except OSError:
            pass
        for f in files:
            fp = rp / f
            try:
                fp.chmod(fp.stat().st_mode | stat.S_IWUSR)
            except OSError:
                pass


def truncate_and_spill(
    raw_output: str,
    spill_host_path: Path,
    spill_visible_path: str,
    max_lines: int = 60,
    max_chars: int = 4000,
) -> tuple[str, bool, int, int]:
    """Always save full output to disk; return a human-sized bounded view."""
    spill_host_path.parent.mkdir(parents=True, exist_ok=True)
    spill_host_path.write_text(raw_output, encoding="utf-8", errors="replace")

    total_bytes = len(raw_output.encode("utf-8", errors="replace"))
    lines = raw_output.splitlines()
    total_lines = len(lines)

    if total_lines <= max_lines and len(raw_output) <= max_chars:
        return raw_output, False, total_lines, total_bytes

    # Head + tail view so errors at the bottom and context at the top both survive.
    half_lines = max(max_lines // 2, 10)
    if total_lines > max_lines:
        head = "\n".join(lines[:half_lines])
        tail = "\n".join(lines[-half_lines:])
        omitted = total_lines - (2 * half_lines)
        combined = (
            f"{head}\n"
            f"... [truncated {omitted} lines ({total_lines} total, {total_bytes} bytes); "
            f"full output saved at {spill_visible_path}] ...\n"
            f"{tail}"
        )
    else:
        combined = raw_output

    if len(combined) > max_chars:
        half_c = max((max_chars - 180) // 2, 400)
        combined = (
            f"{combined[:half_c]}\n"
            f"... [truncated to {max_chars} chars ({total_lines} lines, {total_bytes} bytes); "
            f"full output saved at {spill_visible_path}] ...\n"
            f"{combined[-half_c:]}"
        )

    return combined, True, total_lines, total_bytes


class Sandbox:
    """Isolated bash execution environment with RO inputs and RW work/artifacts."""

    def __init__(
        self,
        backend: str,
        inputs_dir: Path,
        work_dir: Path,
        artifacts_dir: Path,
        image: str = "python:3.12-slim",
        allow_network: bool = False,
        cmd_timeout: int = 60,
        max_output_lines: int = 60,
        max_output_chars: int = 4000,
        cpus: int = 2,
        memory: str = "2g",
        extra_skills: list[SkillInfo] | None = None,
        mcp_socket: Path | None = None,
    ) -> None:
        self.backend = detect_sandbox_backend(backend)
        self.host_inputs = inputs_dir.resolve()
        self.host_work = work_dir.resolve()
        self.host_artifacts = artifacts_dir.resolve()
        self.image = image
        self.allow_network = allow_network
        self.cmd_timeout = cmd_timeout
        self.max_output_lines = max_output_lines
        self.max_output_chars = max_output_chars
        self.cpus = cpus
        self.memory = memory
        self.extra_skills = extra_skills or []
        self.host_mcp_socket = mcp_socket.resolve() if mcp_socket else None

        self.run_root = self.host_work.parent
        self.host_tmp = (self.run_root / ".tmp").resolve()
        self.host_ro_inputs = (self.run_root / ".inputs_ro").resolve()
        self.host_meta = (self.host_work / ".kiln").resolve()
        self.host_out_dir = (self.host_meta / "out").resolve()
        self.host_bin_dir = (self.host_meta / "bin").resolve()
        self.host_cwd_file = (self.host_meta / "cwd").resolve()

        self._container_name: str | None = None
        self._seatbelt_profile: Path | None = None
        self._seq = 0

        if self.backend in ("container", "docker"):
            self.inputs_path = "/inputs"
            self.work_path = "/work"
            self.artifacts_path = "/artifacts"
            self.out_path = "/work/.kiln/out"
            self.bin_path = "/work/.kiln/bin"
            self.cwd_file_path = "/work/.kiln/cwd"
            self.mcp_socket_path = "/run/kiln-mcp.sock" if self.host_mcp_socket else None
        else:
            self.inputs_path = str(self.host_ro_inputs)
            self.work_path = str(self.host_work)
            self.artifacts_path = str(self.host_artifacts)
            self.out_path = str(self.host_out_dir)
            self.bin_path = str(self.host_bin_dir)
            self.cwd_file_path = str(self.host_cwd_file)
            self.mcp_socket_path = str(self.host_mcp_socket) if self.host_mcp_socket else None

    def start(self) -> None:
        self.host_work.mkdir(parents=True, exist_ok=True)
        self.host_artifacts.mkdir(parents=True, exist_ok=True)
        self.host_tmp.mkdir(parents=True, exist_ok=True)
        self.host_out_dir.mkdir(parents=True, exist_ok=True)
        self.host_cwd_file.write_text(self.work_path, encoding="utf-8")
        if self.host_mcp_socket:
            write_mcp_cli(self.host_bin_dir)

        # Initialize git repo in work/ so every epoch has clean diffs and history.
        if not (self.host_work / ".git").exists():
            subprocess.run(
                ["git", "init", "-q"],
                cwd=self.host_work,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["git", "config", "user.email", "kiln@local"],
                cwd=self.host_work,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["git", "config", "user.name", "kiln"],
                cwd=self.host_work,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            gitignore = self.host_work / ".gitignore"
            if not gitignore.exists():
                gitignore.write_text(".kiln/\n", encoding="utf-8")
            subprocess.run(
                ["git", "add", "-A"],
                cwd=self.host_work,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["git", "commit", "-q", "-m", "kiln: init", "--allow-empty"],
                cwd=self.host_work,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        if self.backend == "container":
            self._start_apple_container()
        elif self.backend == "docker":
            self._start_docker()
        else:
            # Make an isolated read-only snapshot of inputs/ (plus any external skills).
            self._stage_ro_inputs_and_skills()
            if self.backend == "seatbelt":
                self._write_seatbelt_profile()

    def _stage_ro_inputs_and_skills(self) -> None:
        if self.host_ro_inputs.exists():
            _make_writable_tree(self.host_ro_inputs)
            shutil.rmtree(self.host_ro_inputs)
        shutil.copytree(self.host_inputs, self.host_ro_inputs)
        if self.extra_skills:
            skills_dst = self.host_ro_inputs / "skills"
            skills_dst.mkdir(parents=True, exist_ok=True)
            for sk in self.extra_skills:
                target = skills_dst / sk.host_dir.name
                if not target.exists():
                    shutil.copytree(sk.host_dir, target)
        # Lock entire staged inputs tree read-only.
        for root, dirs, files in os.walk(self.host_ro_inputs, topdown=False):
            for f in files:
                p = Path(root) / f
                p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            for d in dirs:
                p = Path(root) / d
                p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        self.host_ro_inputs.chmod(
            self.host_ro_inputs.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
        )

    def _start_apple_container(self) -> None:
        container_bin = _which("container") or "container"
        name = f"kiln-{uuid.uuid4().hex[:10]}"
        cmd = [
            container_bin,
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "-c",
            str(self.cpus),
            "-m",
            self.memory,
            "-w",
            "/work",
            "--mount",
            f"type=bind,source={self.host_inputs},target=/inputs,readonly",
            "--mount",
            f"type=bind,source={self.host_work},target=/work",
            "--mount",
            f"type=bind,source={self.host_artifacts},target=/artifacts",
        ]
        for sk in self.extra_skills:
            if not str(sk.host_dir).startswith(str(self.host_inputs)):
                cmd += [
                    "--mount",
                    f"type=bind,source={sk.host_dir},target=/inputs/skills/{sk.host_dir.name},readonly",
                ]
        if self.host_mcp_socket:
            cmd += [
                "--publish-socket",
                f"{self.host_mcp_socket}:/run/kiln-mcp.sock",
                "-e",
                "KILN_MCP_SOCKET=/run/kiln-mcp.sock",
            ]
        if not self.allow_network:
            cmd += ["--network", "none"]
        for k, v in NONINTERACTIVE_ENV.items():
            cmd += ["-e", f"{k}={v}"]
        cmd += [
            "-e",
            "KILN_INPUTS=/inputs",
            "-e",
            "KILN_WORK=/work",
            "-e",
            "KILN_ARTIFACTS=/artifacts",
            self.image,
            "sleep",
            "infinity",
        ]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Failed to start Apple container: {r.stderr.strip()}")
        self._container_name = name

    def _start_docker(self) -> None:
        docker_bin = _which("docker") or "docker"
        name = f"kiln-{uuid.uuid4().hex[:10]}"
        cmd = [
            docker_bin,
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "--cpus",
            str(self.cpus),
            "--memory",
            self.memory,
            "-w",
            "/work",
            "--mount",
            f"type=bind,source={self.host_inputs},target=/inputs,readonly",
            "--mount",
            f"type=bind,source={self.host_work},target=/work",
            "--mount",
            f"type=bind,source={self.host_artifacts},target=/artifacts",
        ]
        for sk in self.extra_skills:
            if not str(sk.host_dir).startswith(str(self.host_inputs)):
                cmd += [
                    "--mount",
                    f"type=bind,source={sk.host_dir},target=/inputs/skills/{sk.host_dir.name},readonly",
                ]
        if self.host_mcp_socket:
            cmd += [
                "--mount",
                f"type=bind,source={self.host_mcp_socket},target=/run/kiln-mcp.sock",
                "-e",
                "KILN_MCP_SOCKET=/run/kiln-mcp.sock",
            ]
        if not self.allow_network:
            cmd += ["--network", "none"]
        for k, v in NONINTERACTIVE_ENV.items():
            cmd += ["-e", f"{k}={v}"]
        cmd += [
            "-e",
            "KILN_INPUTS=/inputs",
            "-e",
            "KILN_WORK=/work",
            "-e",
            "KILN_ARTIFACTS=/artifacts",
            self.image,
            "sleep",
            "infinity",
        ]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Failed to start Docker container: {r.stderr.strip()}")
        self._container_name = name

    def _write_seatbelt_profile(self) -> None:
        # Escape paths for Seatbelt S-expression strings.
        def esc(p: Path) -> str:
            return str(p.resolve()).replace("\\", "\\\\").replace('"', '\\"')

        lines = [
            "(version 1)",
            "(allow default)",
            "(deny file-write*)",
            f'(allow file-write* (subpath "{esc(self.host_work)}"))',
            f'(allow file-write* (subpath "{esc(self.host_artifacts)}"))',
            f'(allow file-write* (subpath "{esc(self.host_tmp)}"))',
            '(allow file-write* (literal "/dev/null"))',
            '(allow file-write* (literal "/dev/dtracehelper"))',
            '(allow file-write* (literal "/dev/tty"))',
            f'(deny file-write* (subpath "{esc(self.host_ro_inputs)}"))',
            f'(deny file-write* (subpath "{esc(self.host_inputs)}"))',
        ]
        if not self.allow_network:
            lines.append("(deny network*)")
            if self.host_mcp_socket:
                sock_str = esc(self.host_mcp_socket)
                lines.append(f'(allow network-outbound (remote unix-socket (path-literal "{sock_str}")))')
        profile_path = self.run_root / ".sandbox.sb"
        profile_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._seatbelt_profile = profile_path

    def _wrap_script(self, command: str) -> str:
        # Preserve cwd across stateless command invocations inside the sandbox.
        # Also re-export TMPDIR inside bash because macOS SIP strips TMPDIR across /bin/bash / sandbox-exec.
        cwd_q = shlex.quote(self.cwd_file_path)
        work_q = shlex.quote(self.work_path)
        tmp_export = ""
        if self.backend in ("seatbelt", "local"):
            tmp_q = shlex.quote(str(self.host_tmp))
            tmp_export = f"export TMPDIR={tmp_q}\nexport HOME={tmp_q}\n"
        mcp_export = ""
        if self.mcp_socket_path:
            bin_q = shlex.quote(self.bin_path)
            sock_q = shlex.quote(self.mcp_socket_path)
            mcp_export = f'export PATH={bin_q}:"$PATH"\nexport KILN_MCP_SOCKET={sock_q}\n'
        return (
            f"{tmp_export}"
            f"{mcp_export}"
            f'__kiln_cwd="$(cat {cwd_q} 2>/dev/null || echo {work_q})"\n'
            f'cd "$__kiln_cwd" 2>/dev/null || cd {work_q}\n'
            f"{command}\n"
            f"__kiln_rc=$?\n"
            f"pwd > {cwd_q} 2>/dev/null || true\n"
            f"exit $__kiln_rc\n"
        )

    def exec(self, command: str, timeout: int | None = None) -> ExecResult:
        self._seq += 1
        seq = self._seq
        eff_timeout = timeout or self.cmd_timeout
        script = self._wrap_script(command)

        start_t = time.monotonic()
        timed_out = False
        rc = 0
        raw_out = ""

        if self.backend == "container":
            bin_path = _which("container") or "container"
            argv = [bin_path, "exec", self._container_name or "", "bash", "-c", script]
            env = None
            cwd = None
        elif self.backend == "docker":
            bin_path = _which("docker") or "docker"
            argv = [bin_path, "exec", self._container_name or "", "bash", "-c", script]
            env = None
            cwd = None
        else:
            env = os.environ.copy()
            # Never leak API keys into the agent sandbox!
            for secret_key in list(env.keys()):
                upper = secret_key.upper()
                if any(tok in upper for tok in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")):
                    env.pop(secret_key, None)
            env.update(NONINTERACTIVE_ENV)
            env["HOME"] = str(self.host_tmp)
            env["TMPDIR"] = str(self.host_tmp)
            env["KILN_INPUTS"] = self.inputs_path
            env["KILN_WORK"] = self.work_path
            env["KILN_ARTIFACTS"] = self.artifacts_path
            cwd = str(self.host_work)

            if self.backend == "seatbelt" and self._seatbelt_profile:
                argv = [
                    "/usr/bin/sandbox-exec",
                    "-f",
                    str(self._seatbelt_profile),
                    "/bin/bash",
                    "-c",
                    script,
                ]
            else:
                argv = ["/bin/bash", "-c", script]

        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env=env,
            cwd=cwd,
            start_new_session=True,
        )
        try:
            raw_out, _ = proc.communicate(timeout=eff_timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                raw_out, _ = proc.communicate(timeout=2)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
                try:
                    raw_out, _ = proc.communicate(timeout=2)
                except Exception:
                    raw_out = ""
            raw_out = (raw_out or "") + f"\n[kiln: command timed out after {eff_timeout}s]"

        duration_s = round(time.monotonic() - start_t, 3)

        spill_host = self.host_out_dir / f"{seq:03d}.log"
        spill_vis = f"{self.out_path}/{seq:03d}.log"
        bounded, truncated, total_lines, total_bytes = truncate_and_spill(
            raw_out or "",
            spill_host,
            spill_vis,
            max_lines=self.max_output_lines,
            max_chars=self.max_output_chars,
        )

        try:
            cur_cwd = self.host_cwd_file.read_text(encoding="utf-8").strip() or self.work_path
        except OSError:
            cur_cwd = self.work_path

        return ExecResult(
            command=command,
            exit_code=rc,
            output=bounded,
            truncated=truncated,
            total_lines=total_lines,
            total_bytes=total_bytes,
            spill_path=spill_vis,
            cwd=cur_cwd,
            duration_s=duration_s,
            timed_out=timed_out,
        )

    def run_check_script(self, host_check_path: Path, timeout: int = 120) -> tuple[int, str, float]:
        """Run a check script from inputs/checks/ cleanly against this run's artifacts."""
        rel_name = host_check_path.name
        start_t = time.monotonic()

        if self.backend in ("container", "docker") and self._container_name:
            bin_path = _which(self.backend) or self.backend
            target = f"/inputs/checks/{rel_name}"
            runner = f"python3 {shlex.quote(target)}" if rel_name.endswith(".py") else f"bash {shlex.quote(target)}"
            argv = [
                bin_path,
                "exec",
                self._container_name,
                "bash",
                "-c",
                f"cd /artifacts && {runner}",
            ]
            env = None
            cwd = None
        else:
            env = os.environ.copy()
            for secret_key in list(env.keys()):
                upper = secret_key.upper()
                if any(tok in upper for tok in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")):
                    env.pop(secret_key, None)
            env.update(NONINTERACTIVE_ENV)
            env["KILN_INPUTS"] = str(self.host_inputs)
            env["KILN_WORK"] = str(self.host_work)
            env["KILN_ARTIFACTS"] = str(self.host_artifacts)
            env["TMPDIR"] = str(self.host_tmp)
            cwd = str(self.host_artifacts)
            if rel_name.endswith(".py"):
                argv = ["python3", str(host_check_path)]
            else:
                argv = ["/bin/bash", str(host_check_path)]

        try:
            r = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                env=env,
                cwd=cwd,
                timeout=timeout,
            )
            return r.returncode, r.stdout, round(time.monotonic() - start_t, 3)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or "") if isinstance(e.stdout, str) else ""
            return 124, out + f"\n[check timed out after {timeout}s]", round(time.monotonic() - start_t, 3)

    def git_snapshot(self, message: str) -> None:
        """Commit any pending changes in work/ so git log tracks epochs cleanly."""
        subprocess.run(
            ["git", "add", "-A"],
            cwd=self.host_work,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["git", "commit", "-q", "-m", message],
            cwd=self.host_work,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def close(self) -> None:
        if self._container_name and self.backend in ("container", "docker"):
            bin_path = _which(self.backend) or self.backend
            subprocess.run(
                [bin_path, "stop", self._container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            self._container_name = None
        if self.host_ro_inputs.exists():
            _make_writable_tree(self.host_ro_inputs)
            shutil.rmtree(self.host_ro_inputs, ignore_errors=True)
        if self._seatbelt_profile and self._seatbelt_profile.exists():
            self._seatbelt_profile.unlink(missing_ok=True)
