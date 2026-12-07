"""Single-run sawtooth bash reconciler with verification gate and optional Breaker pass."""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .llm import LLMClient, LLMError
from .mcp import MCPProxy
from .sandbox import ExecResult, Sandbox
from .teach import TeachingBundle, load_teaching_bundle


BASH_TOOL: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command inside the isolated sandbox. "
                "Working directory persists between calls. Output is bounded; "
                "large outputs are spilled to a log file you can inspect with rg/sed/head/tail."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command or script to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]


@dataclass
class CheckResult:
    name: str
    exit_code: int
    passed: bool
    output: str
    duration_s: float


@dataclass
class RunConfig:
    max_epochs: int = 6
    max_turns_per_epoch: int = 24
    max_epoch_tokens: int = 20000
    max_total_tokens: int = 500000
    cmd_timeout: int = 60
    max_output_lines: int = 60
    max_output_chars: int = 4000
    breaker: bool = False
    max_breaker_rounds: int = 1
    sandbox: str = "auto"
    image: str = "python:3.12-slim"
    allow_network: bool = False


@dataclass
class RunSummary:
    run_id: str
    status: str  # "passed", "failed", "error"
    backend: str
    model: str
    epochs: int = 0
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration_s: float = 0.0
    checks_passed: int = 0
    checks_total: int = 0
    all_checks_passed: bool = False
    breaker_passed: bool | None = None
    breaker_notes: str = ""
    artifact_files: list[str] = field(default_factory=list)
    checks: list[CheckResult] = field(default_factory=list)
    error: str = ""


def _list_tree(root: Path, max_files: int = 60) -> list[str]:
    if not root.exists():
        return []
    files: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            if rel.startswith(".git/") or rel.startswith(".kiln/"):
                continue
            files.append(rel)
            if len(files) >= max_files:
                files.append("... (more files)")
                break
    return files


def _git_info(work_dir: Path) -> tuple[str, str]:
    status = ""
    log = ""
    try:
        r = subprocess.run(
            ["git", "status", "--short"],
            cwd=work_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        status = "\n".join(r.stdout.strip().splitlines()[:25])
    except Exception:
        pass
    try:
        r = subprocess.run(
            ["git", "log", "-n", "5", "--oneline"],
            cwd=work_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        log = r.stdout.strip()
    except Exception:
        pass
    return status, log


def _discover_checks(inputs_dir: Path) -> list[Path]:
    checks_dir = inputs_dir / "checks"
    if not checks_dir.is_dir():
        return []
    scripts: list[Path] = []
    for p in sorted(checks_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.suffix in (".sh", ".py") or (p.stat().st_mode & 0o111):
            scripts.append(p)
    return scripts


def _read_bounded_file(path: Path, max_chars: int = 6000) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated; full file is {len(text)} chars at {path.name}]"


def _build_system_prompt(sb: Sandbox) -> str:
    return (
        "You are an autonomous worker inside an isolated Linux/Unix sandbox. "
        "There is no human to chat with.\n"
        f"- Inputs (READ-ONLY): {sb.inputs_path}\n"
        f"- Workspace (read-write, git): {sb.work_path}\n"
        f"- Deliverables (read-write): {sb.artifacts_path}\n\n"
        f"Goal: satisfy {sb.inputs_path}/spec.md and pass all executable checks in "
        f"{sb.inputs_path}/checks (if present). Place final deliverables in {sb.artifacts_path}.\n"
        "Use the `bash` tool for all actions. Keep outputs focused (use rg, sed, head, tail, pytest -q). "
        "Stop calling tools only when deliverables in the deliverables directory are complete and verified."
    )


def _build_epoch_seed(
    epoch: int,
    sb: Sandbox,
    inputs_dir: Path,
    work_dir: Path,
    artifacts_dir: Path,
    cmd_history: list[str],
    gate_feedback: str,
    teaching: TeachingBundle | None = None,
    mcp_summary: list[str] | None = None,
) -> str:
    spec_text = _read_bounded_file(inputs_dir / "spec.md", max_chars=5000)
    input_files = _list_tree(inputs_dir, max_files=40)
    artifact_files = _list_tree(artifacts_dir, max_files=40)
    git_status, git_log = _git_info(work_dir)
    state_note = _read_bounded_file(work_dir / "STATE.md", max_chars=1500)

    parts: list[str] = [f"=== EPOCH {epoch} (FRESH CONTEXT) ==="]
    parts.append("## spec.md\n" + (spec_text or "(missing spec.md — inspect inputs directory)"))

    if teaching and teaching.agents_md:
        agents_txt = teaching.agents_md
        if len(agents_txt) > 3500:
            agents_txt = (
                agents_txt[:3500]
                + f"\n... [truncated; full AGENTS.md at {sb.inputs_path}/AGENTS.md]"
            )
        parts.append("## AGENTS.md (project rules & conventions)\n" + agents_txt)

    if teaching and teaching.skills:
        skill_lines = [
            f"- {sk.name}: {sk.description or '(no description)'} -> {sb.inputs_path}/{sk.rel_skill_file}"
            for sk in teaching.skills
        ]
        parts.append(
            "## skills (read SKILL.md via bash when relevant)\n" + "\n".join(skill_lines)
        )

    if mcp_summary:
        parts.append(
            "## mcp (call via `mcp` CLI on $PATH: `mcp tools`, `mcp schema <srv> <tool>`, "
            "`mcp call <srv> <tool> '{...}'`)\n" + "\n".join(mcp_summary)
        )

    parts.append("## inputs/\n" + ("\n".join(input_files) or "(empty)"))
    parts.append("## artifacts/\n" + ("\n".join(artifact_files) or "(empty — deliverables go here)"))
    if git_log:
        parts.append("## work/ git log\n" + git_log)
    if git_status:
        parts.append("## work/ git status\n" + git_status)
    if state_note:
        parts.append("## work/STATE.md\n" + state_note)
    if cmd_history:
        parts.append("## recent command history\n" + "\n".join(cmd_history[-25:]))
    if gate_feedback:
        parts.append("## VERIFICATION FEEDBACK (MUST RESOLVE)\n" + gate_feedback)
    parts.append("Proceed using bash.")
    return "\n\n".join(parts)


def collect_artifact_snapshot(artifacts_dir: Path, max_total_chars: int = 16000) -> str:
    """Build a bounded text view of artifacts/ for Breaker or Judge evaluation."""
    files = _list_tree(artifacts_dir, max_files=60)
    if not files:
        return "(artifacts/ is empty)"
    chunks: list[str] = ["Files:\n" + "\n".join(f"- {f}" for f in files)]
    used = len(chunks[0])
    for rel in files:
        if rel.startswith("..."):
            continue
        fp = artifacts_dir / rel
        if not fp.is_file():
            continue
        try:
            raw = fp.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:1024]:
            chunks.append(f"### {rel}\n(binary file, {len(raw)} bytes)")
            continue
        text = raw.decode("utf-8", errors="replace")
        remaining = max_total_chars - used
        if remaining <= 200:
            chunks.append(f"### {rel}\n(omitted; snapshot budget reached, {len(raw)} bytes)")
            continue
        if len(text) > min(4000, remaining):
            text = text[: min(4000, remaining)] + f"\n... [truncated; {len(raw)} bytes total]"
        block = f"### {rel}\n```\n{text}\n```"
        chunks.append(block)
        used += len(block)
    return "\n\n".join(chunks)


def run_breaker_pass(
    llm: LLMClient,
    inputs_dir: Path,
    artifacts_dir: Path,
    checks: list[CheckResult],
    agents_md: str = "",
) -> tuple[bool, str, int, int]:
    """Fresh-context adversarial critic that sees ONLY spec + AGENTS.md + artifacts + check receipts."""
    spec_text = _read_bounded_file(inputs_dir / "spec.md", max_chars=6000)
    art_snap = collect_artifact_snapshot(artifacts_dir, max_total_chars=14000)
    checks_txt = "\n".join(
        f"- {c.name}: {'PASS' if c.passed else 'FAIL'} (exit {c.exit_code})"
        for c in checks
    ) or "(no automated checks)"
    agents_block = f"\n\n## AGENTS.md Conventions\n{agents_md[:3000]}" if agents_md else ""

    messages = [
        {
            "role": "system",
            "content": (
                "You are an adversarial, fresh-context artifact reviewer. "
                "Inspect ONLY the specification, AGENTS.md conventions, and produced artifacts for "
                "unmet requirements, spec gaming, missing edge cases, or broken behavior. "
                "If the artifacts genuinely satisfy the spec with no material defects, "
                "reply with the exact first line: PASS\n"
                "Otherwise reply with the exact first line: FAIL\n"
                "followed by concise, actionable bullet points of concrete defects."
            ),
        },
        {
            "role": "user",
            "content": (
                f"## Specification\n{spec_text}"
                f"{agents_block}\n\n"
                f"## Check Results\n{checks_txt}\n\n"
                f"## Artifacts\n{art_snap}"
            ),
        },
    ]
    resp = llm.chat(messages, tools=None, temperature=0.2)
    text = (resp.content or "").strip()
    first_line = text.splitlines()[0].strip().upper() if text else ""
    passed = first_line.startswith("PASS")
    return passed, text, resp.prompt_tokens, resp.completion_tokens


def run_single(
    run_id: str,
    inputs_dir: Path,
    run_dir: Path,
    llm: LLMClient,
    config: RunConfig,
    on_event: Callable[[str], None] | None = None,
    teaching: TeachingBundle | None = None,
    mcp_proxy: MCPProxy | None = None,
) -> RunSummary:
    """Execute one autonomous sawtooth reconciliation run inside an OS sandbox."""
    start_t = time.monotonic()
    work_dir = run_dir / "work"
    artifacts_dir = run_dir / "artifacts"
    trace_path = run_dir / "trace.jsonl"
    checks_path = run_dir / "checks.json"
    breaker_path = run_dir / "breaker.md"

    run_dir.mkdir(parents=True, exist_ok=True)

    if teaching is None:
        teaching = load_teaching_bundle(inputs_dir.parent, inputs_dir)

    owned_proxy: MCPProxy | None = None
    active_proxy = mcp_proxy
    if active_proxy is None and teaching.mcp_servers:
        sock = Path("/tmp") / f"kiln-mcp-{uuid.uuid4().hex[:8]}.sock"
        owned_proxy = MCPProxy(teaching.mcp_servers, sock)
        owned_proxy.start()
        active_proxy = owned_proxy

    mcp_summary = active_proxy.summary_lines() if active_proxy else []

    sb = Sandbox(
        backend=config.sandbox,
        inputs_dir=inputs_dir,
        work_dir=work_dir,
        artifacts_dir=artifacts_dir,
        image=config.image,
        allow_network=config.allow_network,
        cmd_timeout=config.cmd_timeout,
        max_output_lines=config.max_output_lines,
        max_output_chars=config.max_output_chars,
        extra_skills=teaching.skills,
        mcp_socket=active_proxy.socket_path if active_proxy else None,
    )

    summary = RunSummary(
        run_id=run_id,
        status="failed",
        backend=sb.backend,
        model=llm.model,
    )

    def emit(msg: str) -> None:
        if on_event:
            on_event(f"[{run_id}] {msg}")

    def log_trace(record: dict) -> None:
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    cmd_history: list[str] = []
    gate_feedback = ""
    breaker_rounds = 0
    check_scripts = _discover_checks(inputs_dir)

    try:
        sb.start()
        emit(f"started (sandbox={sb.backend}, model={llm.model})")
        sys_prompt = _build_system_prompt(sb)

        for epoch in range(1, config.max_epochs + 1):
            if summary.total_tokens >= config.max_total_tokens:
                emit(f"hit max_total_tokens ({config.max_total_tokens})")
                break

            summary.epochs = epoch
            seed = _build_epoch_seed(
                epoch,
                sb,
                inputs_dir,
                work_dir,
                artifacts_dir,
                cmd_history,
                gate_feedback,
                teaching=teaching,
                mcp_summary=mcp_summary,
            )
            gate_feedback = ""
            messages: list[dict] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": seed},
            ]
            epoch_context_tokens = 0
            soft_nudged = False
            soft_limit = int(config.max_epoch_tokens * 0.8)
            agent_declared_done = False

            log_trace({"type": "epoch_start", "epoch": epoch, "seed_chars": len(seed)})

            for turn in range(1, config.max_turns_per_epoch + 1):
                if summary.total_tokens >= config.max_total_tokens:
                    break

                resp = llm.chat(messages, tools=BASH_TOOL)
                summary.turns += 1
                summary.prompt_tokens += resp.prompt_tokens
                summary.completion_tokens += resp.completion_tokens
                summary.total_tokens += resp.total_tokens
                epoch_context_tokens = resp.prompt_tokens + resp.completion_tokens

                messages.append(resp.raw_message)

                if not resp.tool_calls:
                    agent_declared_done = True
                    log_trace(
                        {
                            "type": "declare_done",
                            "epoch": epoch,
                            "turn": turn,
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "note": (resp.content or "")[:300],
                        }
                    )
                    break

                for tc in resp.tool_calls:
                    cmd = str(tc.arguments.get("command") or "").strip()
                    if not cmd:
                        tool_text = "[error: empty command]"
                        res = ExecResult(
                            command="",
                            exit_code=2,
                            output=tool_text,
                            truncated=False,
                            total_lines=1,
                            total_bytes=len(tool_text),
                            spill_path="",
                            cwd=sb.work_path,
                            duration_s=0.0,
                        )
                    else:
                        res = sb.exec(cmd)
                        one_line = " ".join(cmd.splitlines())[:110]
                        cmd_history.append(f"$ {one_line}  # exit {res.exit_code}")

                    footer = f"\n[exit={res.exit_code} | {res.duration_s}s | cwd={res.cwd}]"
                    tool_out = (res.output.rstrip() + footer).strip()

                    if not soft_nudged and epoch_context_tokens >= soft_limit:
                        soft_nudged = True
                        tool_out += (
                            "\n[kiln: epoch context at 80%; reset coming soon — "
                            "commit progress or jot brief notes in STATE.md if needed]"
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_out,
                        }
                    )
                    log_trace(
                        {
                            "type": "bash",
                            "epoch": epoch,
                            "turn": turn,
                            "command": cmd,
                            "exit_code": res.exit_code,
                            "duration_s": res.duration_s,
                            "truncated": res.truncated,
                            "total_lines": res.total_lines,
                            "spill_path": res.spill_path,
                            "epoch_tokens": epoch_context_tokens,
                        }
                    )

                if epoch_context_tokens >= config.max_epoch_tokens:
                    emit(
                        f"epoch {epoch} hit context cap ({epoch_context_tokens} tok) -> sawtooth reset"
                    )
                    break

            sb.git_snapshot(f"kiln: epoch {epoch} snapshot")

            hit_budget = summary.total_tokens >= config.max_total_tokens
            # Run verification gate whenever agent declared done, hit token budget, or on final epoch.
            if agent_declared_done or hit_budget or epoch == config.max_epochs:
                art_files = _list_tree(artifacts_dir)
                check_results: list[CheckResult] = []
                for script in check_scripts:
                    rc, out, dur = sb.run_check_script(script)
                    check_results.append(
                        CheckResult(
                            name=script.name,
                            exit_code=rc,
                            passed=(rc == 0),
                            output=out[-3000:],
                            duration_s=dur,
                        )
                    )

                summary.checks = check_results
                summary.checks_total = len(check_results)
                summary.checks_passed = sum(1 for c in check_results if c.passed)
                summary.artifact_files = art_files

                artifacts_nonempty = len(art_files) > 0
                checks_ok = all(c.passed for c in check_results) and artifacts_nonempty
                summary.all_checks_passed = checks_ok

                checks_path.write_text(
                    json.dumps([asdict(c) for c in check_results], indent=2),
                    encoding="utf-8",
                )
                log_trace(
                    {
                        "type": "verify",
                        "epoch": epoch,
                        "checks_passed": summary.checks_passed,
                        "checks_total": summary.checks_total,
                        "artifacts_count": len(art_files),
                        "ok": checks_ok,
                    }
                )

                if not checks_ok:
                    fail_lines: list[str] = []
                    if not artifacts_nonempty:
                        fail_lines.append(
                            f"- {sb.artifacts_path} is empty! Place your final deliverables there."
                        )
                    for c in check_results:
                        if not c.passed:
                            fail_lines.append(
                                f"### CHECK FAILED: {c.name} (exit {c.exit_code})\n"
                                f"```\n{c.output.strip()[-1500:]}\n```"
                            )
                    gate_feedback = "\n\n".join(fail_lines)
                    emit(
                        f"epoch {epoch} verify failed "
                        f"({summary.checks_passed}/{summary.checks_total} checks)"
                    )
                    if hit_budget:
                        break
                    continue

                # Hard checks passed! Optionally run fresh-context adversarial Breaker.
                if config.breaker and breaker_rounds < config.max_breaker_rounds:
                    breaker_rounds += 1
                    b_pass, b_text, b_pt, b_ct = run_breaker_pass(
                        llm,
                        inputs_dir,
                        artifacts_dir,
                        check_results,
                        agents_md=teaching.agents_md if teaching else "",
                    )
                    summary.prompt_tokens += b_pt
                    summary.completion_tokens += b_ct
                    summary.total_tokens += b_pt + b_ct
                    summary.breaker_passed = b_pass
                    summary.breaker_notes = b_text
                    breaker_path.write_text(b_text + "\n", encoding="utf-8")
                    log_trace(
                        {
                            "type": "breaker",
                            "epoch": epoch,
                            "passed": b_pass,
                            "notes": b_text[:500],
                        }
                    )
                    if not b_pass and epoch < config.max_epochs:
                        gate_feedback = (
                            "Automated checks passed, but a fresh-context Breaker review "
                            "found defects in your deliverables:\n\n" + b_text
                        )
                        emit(f"epoch {epoch} breaker rejected -> retrying in fresh epoch")
                        continue

                summary.status = "passed"
                emit(
                    f"PASSED (epochs={summary.epochs}, turns={summary.turns}, "
                    f"checks={summary.checks_passed}/{summary.checks_total}, "
                    f"tokens={summary.total_tokens})"
                )
                break

        summary.artifact_files = _list_tree(artifacts_dir)
    except LLMError as e:
        summary.status = "error"
        summary.error = str(e)
        emit(f"LLM ERROR: {e}")
    except Exception as e:
        summary.status = "error"
        summary.error = f"{type(e).__name__}: {e}"
        emit(f"ERROR: {summary.error}")
    finally:
        sb.close()
        if owned_proxy is not None:
            owned_proxy.close()
        summary.duration_s = round(time.monotonic() - start_t, 2)
        (run_dir / "result.json").write_text(
            json.dumps(asdict(summary), indent=2), encoding="utf-8"
        )

    return summary
