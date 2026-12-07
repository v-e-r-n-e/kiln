"""CLI entrypoint for kiln."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path

from . import DEFAULT_BASE_URL, DEFAULT_MODEL, __version__
from .batch import BatchSummary, JudgeResult, render_summary_table, run_batch
from .llm import LLMClient, LLMError
from .runner import CheckResult, RunConfig, RunSummary
from .specgen import distill_spec_from_artifact, generate_or_refine_spec
from .teach import load_teaching_bundle


SPEC_TEMPLATE = """# Specification

Describe the deliverable(s) you want produced in `artifacts/`.

## Requirements
- Be concrete about file names, CLI interface, or output formats expected in `artifacts/`.
- State constraints, edge cases, and non-goals clearly.

## Taste / Quality
- Prefer simple, readable, zero-bloat solutions.
"""

AGENTS_TEMPLATE = """# AGENTS.md

Project-wide conventions, taste rules, and patterns enforced across Builder, Breaker, and Judge passes.

- Prefer small, idiomatic, zero-dependency code where practical.
- Always test edge cases before stopping.
"""

CHECK_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

# Checks run with cwd=$KILN_ARTIFACTS and KILN_INPUTS / KILN_WORK / KILN_ARTIFACTS set.
test -n "$(ls -A "$KILN_ARTIFACTS")"
echo "basic non-empty artifacts check passed"
"""


def cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.dir).resolve()
    inputs_dir = target / "inputs"
    checks_dir = inputs_dir / "checks"
    skills_dir = inputs_dir / "skills"
    checks_dir.mkdir(parents=True, exist_ok=True)
    skills_dir.mkdir(parents=True, exist_ok=True)
    (target / "artifacts").mkdir(parents=True, exist_ok=True)

    spec_file = inputs_dir / "spec.md"
    if not spec_file.exists():
        spec_file.write_text(SPEC_TEMPLATE, encoding="utf-8")

    agents_file = inputs_dir / "AGENTS.md"
    if not agents_file.exists():
        agents_file.write_text(AGENTS_TEMPLATE, encoding="utf-8")

    check_file = checks_dir / "01_basic.sh"
    if not check_file.exists():
        check_file.write_text(CHECK_TEMPLATE, encoding="utf-8")
        check_file.chmod(check_file.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"Initialized kiln project at {target}")
    print(f"  1. Edit {spec_file} and {agents_file}")
    print(f"  2. Add executable checks in {checks_dir}")
    print(f"  3. (Optional) Add skills in {skills_dir}/<name>/SKILL.md or MCP servers in {inputs_dir / 'mcp.json'}")
    print(f"  4. Run: kiln run {target} -n 10 -j 5")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    base_url = args.base_url or os.environ.get("KILN_BASE_URL") or DEFAULT_BASE_URL
    client = LLMClient(base_url=base_url)
    try:
        models = client.list_models()
    except LLMError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    filt = (args.filter or "").lower()
    ids = sorted(str(m.get("id", "")) for m in models if m.get("id"))
    for mid in ids:
        if not filt or filt in mid.lower():
            print(mid)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    project_dir = Path(args.dir).resolve()
    base_url = args.base_url or os.environ.get("KILN_BASE_URL") or DEFAULT_BASE_URL
    model = args.model or os.environ.get("KILN_MODEL") or DEFAULT_MODEL
    judge_model = args.judge_model or model

    config = RunConfig(
        max_epochs=args.max_epochs,
        max_turns_per_epoch=args.max_turns,
        max_epoch_tokens=args.max_epoch_tokens,
        max_total_tokens=args.max_total_tokens,
        cmd_timeout=args.cmd_timeout,
        max_output_lines=args.max_output_lines,
        max_output_chars=args.max_output_chars,
        breaker=args.breaker,
        sandbox=args.sandbox,
        image=args.image,
        allow_network=args.allow_network,
    )

    def llm_factory(run_idx: int) -> LLMClient:
        # Slight temperature diversity across Best-of-N runs unless pinned.
        temp = args.temperature
        if temp is None and args.runs > 1 and run_idx > 0:
            temp = round(0.4 + 0.4 * ((run_idx - 1) / max(args.runs - 1, 1)), 2)
        return LLMClient(
            model=model,
            base_url=base_url,
            temperature=temp,
        )

    judge_client = LLMClient(model=judge_model, base_url=base_url, temperature=0.1)
    use_judge = False if args.no_judge else (True if args.judge else None)

    teaching = load_teaching_bundle(
        project_dir=project_dir,
        inputs_dir=project_dir / "inputs",
        extra_agents_file=Path(args.agents_file).expanduser() if args.agents_file else None,
        extra_skills_dirs=[Path(d).expanduser() for d in (args.skills_dir or [])],
        mcp_config_path=Path(args.mcp_config).expanduser() if args.mcp_config else None,
    )

    summary = run_batch(
        project_dir=project_dir,
        llm_factory=llm_factory,
        config=config,
        n_runs=args.runs,
        concurrency=args.concurrency,
        use_judge=use_judge,
        judge_llm=judge_client,
        quiet=args.quiet,
        teaching=teaching,
    )
    print()
    print(render_summary_table(summary))
    print(f"\nDetails: {project_dir / 'runs' / summary.batch_id / 'summary.md'}")

    passed_any = any(r.status == "passed" for r in summary.runs)
    return 0 if passed_any else 1


def _load_batch_summary(batch_dir: Path) -> BatchSummary:
    raw = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))
    runs = []
    for r in raw.get("runs", []):
        checks = [CheckResult(**c) for c in r.get("checks", [])]
        r_copy = dict(r)
        r_copy["checks"] = checks
        runs.append(RunSummary(**r_copy))
    judge = JudgeResult(**raw["judge"]) if raw.get("judge") else None
    return BatchSummary(
        batch_id=raw["batch_id"],
        project_dir=raw["project_dir"],
        model=raw["model"],
        sandbox=raw["sandbox"],
        n_runs=raw["n_runs"],
        concurrency=raw["concurrency"],
        duration_s=raw["duration_s"],
        best_run=raw.get("best_run"),
        runs=runs,
        judge=judge,
    )


def cmd_inspect(args: argparse.Namespace) -> int:
    project_dir = Path(args.dir).resolve()
    runs_root = project_dir / "runs"
    if not runs_root.is_dir():
        print(f"No runs found in {project_dir}", file=sys.stderr)
        return 1

    if args.batch:
        batch_dir = runs_root / args.batch
    else:
        batches = sorted(p for p in runs_root.iterdir() if p.is_dir() and (p / "summary.json").is_file())
        if not batches:
            print(f"No completed batches found in {runs_root}", file=sys.stderr)
            return 1
        batch_dir = batches[-1]

    summary = _load_batch_summary(batch_dir)
    print(render_summary_table(summary))
    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    project_dir = Path(args.dir).resolve()
    ref = args.run_ref.strip("/")
    if "/" in ref:
        batch_id, run_id = ref.split("/", 1)
        src_art = project_dir / "runs" / batch_id / run_id / "artifacts"
    else:
        # Promote from latest batch if only run-XX given.
        batches = sorted(p for p in (project_dir / "runs").iterdir() if p.is_dir())
        if not batches:
            print("No batches found.", file=sys.stderr)
            return 1
        src_art = batches[-1] / ref / "artifacts"

    if not src_art.is_dir():
        print(f"Artifacts not found at {src_art}", file=sys.stderr)
        return 1

    dst_art = project_dir / "artifacts"
    if dst_art.exists():
        shutil.rmtree(dst_art)
    shutil.copytree(src_art, dst_art)
    print(f"Promoted {src_art} -> {dst_art}")
    return 0


def cmd_spec(args: argparse.Namespace) -> int:
    project_dir = Path(args.dir).resolve()
    parts: list[str] = []
    if args.from_file:
        parts.append(Path(args.from_file).read_text(encoding="utf-8", errors="replace").strip())
    if args.prompt:
        parts.append(" ".join(args.prompt).strip())
    if not parts and not sys.stdin.isatty():
        parts.append(sys.stdin.read().strip())
    prompt = "\n\n".join(p for p in parts if p)
    if not prompt:
        print("Error: provide a prompt, --from <file>, or pipe intent on stdin.", file=sys.stderr)
        return 2

    base_url = args.base_url or os.environ.get("KILN_BASE_URL") or DEFAULT_BASE_URL
    model = args.model or os.environ.get("KILN_MODEL") or DEFAULT_MODEL
    llm = LLMClient(model=model, base_url=base_url, temperature=0.2)

    try:
        res = generate_or_refine_spec(
            project_dir=project_dir,
            prompt=prompt,
            llm=llm,
            include_artifacts=not args.ignore_artifacts,
            with_checks=not args.no_checks,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"Updated {res.spec_path}")
    for cp in res.check_paths:
        print(f"Updated {cp}")
    print(f"Summary: {res.summary}")
    print(f"Tokens: {res.prompt_tokens + res.completion_tokens:,}")

    if args.runs and args.runs > 0:
        print(f"\nLaunching kiln run ({args.runs} runs)...")
        run_argv = ["run", str(project_dir), "-n", str(args.runs), "-j", str(args.concurrency), "-m", model, "--base-url", base_url]
        if args.breaker:
            run_argv.append("--breaker")
        return main(run_argv)

    print(f"\nNext:\n  kiln spec {project_dir} \"<refinement>\"   # loop on spec\n  kiln run {project_dir} -n 10 -j 5      # compile Best-of-10")
    return 0


def cmd_distill(args: argparse.Namespace) -> int:
    source_path = Path(args.source).resolve()
    if not source_path.exists():
        print(f"Error: source not found: {source_path}", file=sys.stderr)
        return 2

    if args.output:
        project_dir = Path(args.output).resolve()
    else:
        stem = source_path.stem if source_path.is_file() else source_path.name
        project_dir = (Path.cwd() / f"{stem}-kiln").resolve()

    base_url = args.base_url or os.environ.get("KILN_BASE_URL") or DEFAULT_BASE_URL
    model = args.model or os.environ.get("KILN_MODEL") or DEFAULT_MODEL
    llm = LLMClient(model=model, base_url=base_url, temperature=0.2)
    extra = " ".join(args.instructions or []).strip()

    try:
        res = distill_spec_from_artifact(
            source_path=source_path,
            project_dir=project_dir,
            llm=llm,
            extra_instructions=extra,
            verify_against_source=not args.no_verify,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"Distilled spec -> {res.spec_path}")
    for cp in res.check_paths:
        print(f"Distilled check -> {cp}")
    print(f"Summary: {res.summary}")
    if res.self_check_passed is not None:
        status = "PASSED" if res.self_check_passed else "FAILED"
        print(f"Self-check against original artifact: {status}")
        if not res.self_check_passed and res.self_check_output:
            print(res.self_check_output[:1000], file=sys.stderr)
    print(f"Tokens: {res.prompt_tokens + res.completion_tokens:,}")
    print(f"\nNext:\n  kiln spec {project_dir} \"<changes>\"   # refine distilled spec\n  kiln run {project_dir} -n 10 -j 5    # re-compile Best-of-10")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kiln",
        description="Declarative OS-sandboxed bash reconciler for Best-of-N artifact generation.",
    )
    p.add_argument("--version", action="version", version=f"kiln {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Scaffold a new kiln project with inputs/ and checks/")
    p_init.add_argument("dir", nargs="?", default=".", help="Project directory")
    p_init.set_defaults(func=cmd_init)

    p_models = sub.add_parser("models", help="List available models from the configured API")
    p_models.add_argument("--base-url", help=f"API base URL (default: {DEFAULT_BASE_URL})")
    p_models.add_argument("--filter", help="Substring filter (e.g. deepseek)")
    p_models.set_defaults(func=cmd_models)

    p_run = sub.add_parser("run", help="Run N headless OS-sandboxed reconcilers and rank artifacts")
    p_run.add_argument("dir", nargs="?", default=".", help="Project directory containing inputs/")
    p_run.add_argument("-n", "--runs", type=int, default=1, help="Number of independent runs (e.g. 10)")
    p_run.add_argument("-j", "--concurrency", type=int, default=5, help="Parallel worker count")
    p_run.add_argument("-m", "--model", help=f"Model ID (default: {DEFAULT_MODEL})")
    p_run.add_argument("--judge-model", help="Optional distinct model for Best-of-N judging")
    p_run.add_argument("--base-url", help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})")
    p_run.add_argument("--temperature", type=float, default=None, help="Sampling temperature")
    p_run.add_argument(
        "--sandbox",
        choices=["auto", "container", "docker", "seatbelt", "local"],
        default="auto",
        help="OS sandbox backend (default: auto)",
    )
    p_run.add_argument("--image", default="python:3.12-slim", help="Container image for container/docker")
    p_run.add_argument("--allow-network", action="store_true", help="Allow network egress inside sandbox")
    p_run.add_argument("--max-epochs", type=int, default=6, help="Max sawtooth epochs per run")
    p_run.add_argument("--max-turns", type=int, default=24, help="Max bash turns per epoch")
    p_run.add_argument("--max-epoch-tokens", type=int, default=20000, help="Context cap triggering sawtooth reset")
    p_run.add_argument("--max-total-tokens", type=int, default=500000, help="Hard cumulative token cap per run")
    p_run.add_argument("--cmd-timeout", type=int, default=60, help="Per-command timeout in seconds")
    p_run.add_argument("--max-output-lines", type=int, default=60, help="Max stdout lines kept in context")
    p_run.add_argument("--max-output-chars", type=int, default=4000, help="Max stdout chars kept in context")
    p_run.add_argument("--agents-file", help="Extra AGENTS.md / instructions file to include")
    p_run.add_argument(
        "--skills-dir",
        action="append",
        help="Extra Agent Skills directory (repeatable, e.g. ~/.claude/skills)",
    )
    p_run.add_argument("--mcp-config", help="Path to mcp.json (default: inputs/mcp.json or project/mcp.json)")
    p_run.add_argument("--breaker", action="store_true", help="Run fresh-context adversarial Breaker pass")
    p_run.add_argument("--judge", action="store_true", help="Force LLM Judge pass")
    p_run.add_argument("--no-judge", action="store_true", help="Disable LLM Judge pass (deterministic rank only)")
    p_run.add_argument("-q", "--quiet", action="store_true", help="Suppress live per-run stderr logs")
    p_run.set_defaults(func=cmd_run)

    p_ins = sub.add_parser("inspect", help="Show ranking table for a batch (default: latest)")
    p_ins.add_argument("dir", nargs="?", default=".", help="Project directory")
    p_ins.add_argument("batch", nargs="?", help="Optional batch ID")
    p_ins.set_defaults(func=cmd_inspect)

    p_pro = sub.add_parser("promote", help="Promote a run's artifacts/ to project/artifacts/")
    p_pro.add_argument("dir", help="Project directory")
    p_pro.add_argument("run_ref", help="Batch/run reference, e.g. 20261207-123000-abcd/run-03")
    p_pro.set_defaults(func=cmd_promote)

    p_spec = sub.add_parser("spec", help="Draft or iteratively refine inputs/spec.md and inputs/checks/")
    p_spec.add_argument("dir", help="Project directory (created if missing)")
    p_spec.add_argument("prompt", nargs="*", help="Intent or refinement instructions (or pipe via stdin)")
    p_spec.add_argument("--from", dest="from_file", help="Read intent/notes from a file")
    p_spec.add_argument("-m", "--model", help=f"Model ID (default: {DEFAULT_MODEL})")
    p_spec.add_argument("--base-url", help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})")
    p_spec.add_argument("--no-checks", action="store_true", help="Only update spec.md, do not overwrite checks/")
    p_spec.add_argument("--ignore-artifacts", action="store_true", help="Do not include promoted artifacts/ as context")
    p_spec.add_argument("-n", "--runs", type=int, default=0, help="Optionally launch kiln run with N runs immediately after")
    p_spec.add_argument("-j", "--concurrency", type=int, default=5, help="Parallel workers when -n is set")
    p_spec.add_argument("--breaker", action="store_true", help="Enable Breaker when -n is set")
    p_spec.set_defaults(func=cmd_spec)

    p_dist = sub.add_parser("distill", help="Distill a reusable inputs/spec.md + verified check from an existing artifact")
    p_dist.add_argument("source", help="Existing artifact file or directory")
    p_dist.add_argument("-o", "--output", help="Target kiln project directory (default: ./<name>-kiln)")
    p_dist.add_argument("instructions", nargs="*", help="Optional focus/constraints for distillation")
    p_dist.add_argument("-m", "--model", help=f"Model ID (default: {DEFAULT_MODEL})")
    p_dist.add_argument("--base-url", help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})")
    p_dist.add_argument("--no-verify", action="store_true", help="Skip verifying distilled check against original artifact")
    p_dist.set_defaults(func=cmd_distill)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
