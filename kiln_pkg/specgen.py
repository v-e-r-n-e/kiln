"""Spec authoring, refinement (`kiln spec`), and artifact distillation (`kiln distill`).

Closes the Spec Compiler loop:
  - `kiln spec <dir> "<intent>"`     : draft or iteratively refine inputs/spec.md + inputs/checks/
  - `kiln distill <src> -o <dir>`    : reverse-engineer inputs/spec.md + verified inputs/checks/ from an existing artifact
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .llm import LLMClient
from .runner import collect_artifact_snapshot
from .sandbox import NONINTERACTIVE_ENV


@dataclass
class SpecResult:
    project_dir: Path
    spec_path: Path
    check_paths: list[Path]
    summary: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    self_check_passed: bool | None = None
    self_check_output: str = ""


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    if "```" in raw:
        parts = raw.split("```")
        for part in parts:
            s = part.strip()
            if s.startswith("json"):
                s = s[4:].strip()
            if s.startswith("{") and s.endswith("}"):
                raw = s
                break
    # Fallback: locate outermost braces
    if not (raw.startswith("{") and raw.endswith("}")):
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw = raw[start : end + 1]
    return json.loads(raw)


def _snapshot_source(src: Path, max_total_chars: int = 24000) -> str:
    """Snapshot either a single artifact file or a directory tree for distillation."""
    src = src.resolve()
    if src.is_file():
        raw = src.read_bytes()
        if b"\x00" in raw[:1024]:
            return f"Single binary file: {src.name} ({len(raw)} bytes)"
        text = raw.decode("utf-8", errors="replace")
        if len(text) > max_total_chars:
            text = text[:max_total_chars] + f"\n... [truncated; {len(raw)} bytes total]"
        return f"Single file: {src.name}\n\n### {src.name}\n```\n{text}\n```"
    if src.is_dir():
        return collect_artifact_snapshot(src, max_total_chars=max_total_chars)
    raise FileNotFoundError(f"Artifact source not found: {src}")


def _write_checks(checks_dir: Path, checks: list[dict[str, Any]]) -> list[Path]:
    checks_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for idx, item in enumerate(checks, 1):
        name = str(item.get("filename") or f"{idx:02d}_check.sh").strip()
        name = Path(name).name
        if not name or name.startswith("."):
            name = f"{idx:02d}_check.sh"
        if not (name.endswith(".sh") or name.endswith(".py")):
            name += ".sh"
        content = str(item.get("content") or "").rstrip() + "\n"
        path = checks_dir / name
        path.write_text(content, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        written.append(path)
    return written


def _run_check_against_artifact(check_path: Path, artifact_src: Path, timeout: int = 60) -> tuple[bool, str]:
    """Verify a distilled check script directly against the original source artifact."""
    artifact_src = artifact_src.resolve()
    art_dir = artifact_src.parent if artifact_src.is_file() else artifact_src

    env = os.environ.copy()
    env.update(NONINTERACTIVE_ENV)
    env["KILN_ARTIFACTS"] = str(art_dir)
    env["KILN_WORK"] = str(art_dir)
    env["KILN_INPUTS"] = str(check_path.parent.parent)

    argv = ["python3", str(check_path)] if check_path.suffix == ".py" else ["/bin/bash", str(check_path)]
    try:
        r = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env=env,
            cwd=str(art_dir),
            timeout=timeout,
        )
        return r.returncode == 0, r.stdout.strip()
    except subprocess.TimeoutExpired:
        return False, f"[check timed out after {timeout}s]"


def generate_or_refine_spec(
    project_dir: Path,
    prompt: str,
    llm: LLMClient,
    include_artifacts: bool = True,
    with_checks: bool = True,
) -> SpecResult:
    """Draft a new inputs/spec.md + checks/ or refine an existing one from user intent/feedback."""
    project_dir = project_dir.resolve()
    inputs_dir = project_dir / "inputs"
    checks_dir = inputs_dir / "checks"
    spec_path = inputs_dir / "spec.md"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    checks_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    existing_spec = spec_path.read_text(encoding="utf-8", errors="replace") if spec_path.is_file() else ""
    existing_checks: list[str] = []
    if checks_dir.is_dir():
        for p in sorted(checks_dir.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                txt = p.read_text(encoding="utf-8", errors="replace")[:4000]
                existing_checks.append(f"### {p.name}\n```\n{txt}\n```")

    artifacts_block = ""
    art_dir = project_dir / "artifacts"
    if include_artifacts and art_dir.is_dir() and any(art_dir.iterdir()):
        artifacts_block = "\n\n## Current Promoted Artifacts\n" + collect_artifact_snapshot(
            art_dir, max_total_chars=8000
        )

    mode = "REFINE" if existing_spec.strip() else "DRAFT"
    checks_instruction = (
        'Also emit 1-2 thorough, self-contained executable check scripts in "checks" '
        '(using `#!/usr/bin/env bash` with `set -euo pipefail`, testing against `$KILN_ARTIFACTS`, '
        'using `mktemp -d` + trap cleanup so checks never mutate `$KILN_ARTIFACTS`).'
        if with_checks
        else 'Set "checks" to [].'
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a spec compiler architect for `kiln`, an autonomous OS-sandboxed bash agent.\n"
                "Your job is to write crisp, unambiguous, verifiable specifications (`spec.md`) and "
                "executable verification scripts (`checks/`) so headless agents can compile exact artifacts.\n"
                "Rules for great kiln specs:\n"
                "- Specify exact deliverable paths inside `artifacts/` (e.g., `artifacts/tool.py`).\n"
                "- Define concrete interfaces, inputs/outputs, exit codes, edge cases, and non-goals.\n"
                "- Keep specs concise and testable — avoid vague hand-waving.\n"
                "- Checks run with `cwd=$KILN_ARTIFACTS` and `$KILN_ARTIFACTS` env var set.\n"
                f"- {checks_instruction}\n\n"
                "Respond ONLY with valid JSON matching:\n"
                '{"spec_md": "...", "checks": [{"filename": "01_functional.sh", "content": "#!/usr/bin/env bash\\n..."}], '
                '"summary": "1-2 sentence summary of what was drafted or changed"}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Mode: {mode}\n\n"
                f"## User Intent / Refinement\n{prompt.strip()}\n\n"
                + (f"## Existing inputs/spec.md\n{existing_spec}\n\n" if existing_spec.strip() else "")
                + (
                    "## Existing inputs/checks/\n" + "\n\n".join(existing_checks) + "\n\n"
                    if existing_checks
                    else ""
                )
                + artifacts_block
            ),
        },
    ]

    resp = llm.chat(messages, tools=None, temperature=0.2)
    parsed = _extract_json_object(resp.content)

    spec_md = str(parsed.get("spec_md") or "").strip()
    if not spec_md:
        raise ValueError("Model returned empty spec_md")
    spec_path.write_text(spec_md + "\n", encoding="utf-8")

    written_checks: list[Path] = []
    if with_checks and isinstance(parsed.get("checks"), list) and parsed["checks"]:
        written_checks = _write_checks(checks_dir, parsed["checks"])

    return SpecResult(
        project_dir=project_dir,
        spec_path=spec_path,
        check_paths=written_checks,
        summary=str(parsed.get("summary") or f"{mode.lower()}ed spec.md").strip(),
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
    )


def distill_spec_from_artifact(
    source_path: Path,
    project_dir: Path,
    llm: LLMClient,
    extra_instructions: str = "",
    verify_against_source: bool = True,
) -> SpecResult:
    """Reverse-engineer a reusable kiln spec.md + self-verified checks/ from an existing artifact."""
    source_path = source_path.resolve()
    project_dir = project_dir.resolve()
    inputs_dir = project_dir / "inputs"
    checks_dir = inputs_dir / "checks"
    spec_path = inputs_dir / "spec.md"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    checks_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    snapshot = _snapshot_source(source_path, max_total_chars=24000)
    extra_block = f"\n\n## Additional Distillation Focus\n{extra_instructions.strip()}" if extra_instructions.strip() else ""

    messages = [
        {
            "role": "system",
            "content": (
                "You reverse-engineer existing code/artifacts into clean, portable `kiln` specifications "
                "and executable contract checks so an autonomous bash agent can re-implement or evolve "
                "the artifact from scratch.\n"
                "Guidelines:\n"
                "- Describe WHAT the artifact does (exact filenames under `artifacts/`, CLI/API contracts, "
                "data formats, invariants, error handling, edge cases), NOT line-by-line implementation trivia.\n"
                "- Preserve the exact deliverable filename(s) (e.g., if source is `foo.py`, require `artifacts/foo.py`).\n"
                "- Emit 1 executable check script (`01_contract.sh`) using `#!/usr/bin/env bash` and `set -euo pipefail` "
                "that verifies the core behaviors against `$KILN_ARTIFACTS` (using `mktemp -d` + trap cleanup, "
                "never modifying files in `$KILN_ARTIFACTS`, and needing no network access).\n\n"
                "Respond ONLY with valid JSON matching:\n"
                '{"spec_md": "...", "checks": [{"filename": "01_contract.sh", "content": "#!/usr/bin/env bash\\n..."}], '
                '"summary": "concise summary of the distilled artifact contract"}'
            ),
        },
        {
            "role": "user",
            "content": f"Distill a reusable kiln spec and contract check from this existing artifact:\n\n{snapshot}{extra_block}",
        },
    ]

    resp = llm.chat(messages, tools=None, temperature=0.2)
    pt = resp.prompt_tokens
    ct = resp.completion_tokens
    parsed = _extract_json_object(resp.content)

    spec_md = str(parsed.get("spec_md") or "").strip()
    if not spec_md:
        raise ValueError("Model returned empty spec_md during distillation")
    spec_path.write_text(spec_md + "\n", encoding="utf-8")

    raw_checks = parsed.get("checks") if isinstance(parsed.get("checks"), list) else []
    written_checks = _write_checks(checks_dir, raw_checks)

    self_ok: bool | None = None
    self_out = ""
    if verify_against_source and written_checks:
        all_ok = True
        outputs: list[str] = []
        for cp in written_checks:
            ok, out = _run_check_against_artifact(cp, source_path)
            outputs.append(f"[{cp.name}: {'PASS' if ok else 'FAIL'}]\n{out}")
            if not ok:
                all_ok = False
        self_ok = all_ok
        self_out = "\n\n".join(outputs).strip()

        # One automatic repair pass if the distilled check failed against the original artifact!
        if not all_ok:
            repair_messages = [
                messages[0],
                messages[1],
                {"role": "assistant", "content": resp.content},
                {
                    "role": "user",
                    "content": (
                        "Your distilled check script FAILED when executed against the ORIGINAL artifact!\n"
                        f"Output:\n```\n{self_out[-2500:]}\n```\n"
                        "Fix the check script (and clarify spec_md if needed) so it accurately tests the "
                        "real behavior of the artifact and exits 0. Return the full updated JSON object."
                    ),
                },
            ]
            rep_resp = llm.chat(repair_messages, tools=None, temperature=0.1)
            pt += rep_resp.prompt_tokens
            ct += rep_resp.completion_tokens
            try:
                rep_parsed = _extract_json_object(rep_resp.content)
                if rep_parsed.get("spec_md"):
                    spec_path.write_text(str(rep_parsed["spec_md"]).strip() + "\n", encoding="utf-8")
                if isinstance(rep_parsed.get("checks"), list) and rep_parsed["checks"]:
                    written_checks = _write_checks(checks_dir, rep_parsed["checks"])
                    all_ok = True
                    outputs = []
                    for cp in written_checks:
                        ok, out = _run_check_against_artifact(cp, source_path)
                        outputs.append(f"[{cp.name}: {'PASS' if ok else 'FAIL'}]\n{out}")
                        if not ok:
                            all_ok = False
                    self_ok = all_ok
                    self_out = "\n\n".join(outputs).strip()
            except Exception:
                pass

    return SpecResult(
        project_dir=project_dir,
        spec_path=spec_path,
        check_paths=written_checks,
        summary=str(parsed.get("summary") or f"Distilled spec from {source_path.name}").strip(),
        prompt_tokens=pt,
        completion_tokens=ct,
        self_check_passed=self_ok,
        self_check_output=self_out,
    )
