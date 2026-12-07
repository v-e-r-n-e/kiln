"""Parallel Best-of-N execution, deterministic scoring, and fresh-context Judge."""

from __future__ import annotations

import json
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .llm import LLMClient
from .mcp import MCPProxy
from .runner import RunConfig, RunSummary, collect_artifact_snapshot, run_single
from .teach import TeachingBundle, load_teaching_bundle


@dataclass
class JudgeResult:
    best_run: str | None = None
    ranking: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    rationale: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class BatchSummary:
    batch_id: str
    project_dir: str
    model: str
    sandbox: str
    n_runs: int
    concurrency: int
    duration_s: float
    best_run: str | None
    runs: list[RunSummary]
    judge: JudgeResult | None = None


def deterministic_rank_key(r: RunSummary) -> tuple:
    pass_ratio = (r.checks_passed / r.checks_total) if r.checks_total else (1.0 if r.all_checks_passed else 0.0)
    return (
        1 if r.status == "passed" else 0,
        1 if r.all_checks_passed else 0,
        pass_ratio,
        1 if r.breaker_passed is True else (0 if r.breaker_passed is None else -1),
        -r.total_tokens,
        -r.duration_s,
    )


def run_judge(
    llm: LLMClient,
    inputs_dir: Path,
    batch_dir: Path,
    candidates: list[RunSummary],
    agents_md: str = "",
) -> JudgeResult:
    """Fresh-context comparative judge over passing (or top) candidate artifacts."""
    spec_path = inputs_dir / "spec.md"
    spec_text = spec_path.read_text(encoding="utf-8", errors="replace")[:5000] if spec_path.is_file() else ""
    agents_block = f"\n\n# AGENTS.md Conventions\n{agents_md[:2500]}" if agents_md else ""

    # Compare up to top 10 candidates, keeping per-candidate snapshot compact so judge context stays lean.
    per_cand_budget = max(2200, 18000 // max(len(candidates), 1))
    cand_blocks: list[str] = []
    for c in candidates:
        art_dir = batch_dir / c.run_id / "artifacts"
        snap = collect_artifact_snapshot(art_dir, max_total_chars=per_cand_budget)
        cand_blocks.append(
            f"## Candidate: {c.run_id}\n"
            f"- status: {c.status}, checks: {c.checks_passed}/{c.checks_total}, "
            f"tokens: {c.total_tokens}, duration: {c.duration_s}s\n"
            f"{snap}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are an impartial, fresh-context judge evaluating multiple independent "
                "implementations of the same specification. Compare their actual artifacts on "
                "correctness, edge-case coverage, clarity, simplicity, and adherence to the spec. "
                "Respond ONLY with valid JSON matching this schema:\n"
                '{"best_run": "run-01", "ranking": ["run-01", ...], '
                '"scores": {"run-01": 9.2, ...}, "rationale": "concise comparison of top runs"}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"# Specification\n{spec_text}"
                f"{agents_block}\n\n"
                f"# Candidates\n\n" + "\n\n---\n\n".join(cand_blocks)
            ),
        },
    ]

    resp = llm.chat(messages, tools=None, temperature=0.1)
    text = (resp.content or "").strip()

    # Extract JSON even if wrapped in markdown fences.
    json_text = text
    if "```" in json_text:
        parts = json_text.split("```")
        for part in parts:
            stripped = part.strip()
            if stripped.startswith("json"):
                stripped = stripped[4:].strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                json_text = stripped
                break

    result = JudgeResult(
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
    )
    try:
        parsed: dict[str, Any] = json.loads(json_text)
        valid_ids = {c.run_id for c in candidates}
        ranking = [rid for rid in (parsed.get("ranking") or []) if rid in valid_ids]
        for c in candidates:
            if c.run_id not in ranking:
                ranking.append(c.run_id)
        best = parsed.get("best_run")
        if best not in valid_ids:
            best = ranking[0] if ranking else None
        raw_scores = parsed.get("scores") or {}
        scores = {}
        for k, v in raw_scores.items():
            if k in valid_ids:
                try:
                    scores[k] = round(float(v), 2)
                except (TypeError, ValueError):
                    pass
        result.best_run = best
        result.ranking = ranking
        result.scores = scores
        result.rationale = str(parsed.get("rationale") or "").strip()
    except Exception:
        result.ranking = [c.run_id for c in candidates]
        result.best_run = candidates[0].run_id if candidates else None
        result.rationale = text[:1000]

    return result


def render_summary_markdown(summary: BatchSummary) -> str:
    lines: list[str] = [
        f"# kiln batch `{summary.batch_id}`",
        "",
        f"- **Model:** `{summary.model}`",
        f"- **Sandbox:** `{summary.sandbox}`",
        f"- **Runs:** {summary.n_runs} (concurrency {summary.concurrency})",
        f"- **Wall time:** {summary.duration_s}s",
        f"- **Best run:** `{summary.best_run or 'none'}`",
        "",
        "| Rank | Run | Status | Checks | Judge | Epochs | Turns | Tokens | Time | Artifacts |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    judge_scores = summary.judge.scores if summary.judge else {}
    for idx, r in enumerate(summary.runs, 1):
        j_str = f"{judge_scores[r.run_id]:.1f}" if r.run_id in judge_scores else "-"
        checks_str = f"{r.checks_passed}/{r.checks_total}" if r.checks_total else ("ok" if r.all_checks_passed else "0")
        lines.append(
            f"| {idx} | `{r.run_id}` | {r.status} | {checks_str} | {j_str} | "
            f"{r.epochs} | {r.turns} | {r.total_tokens:,} | {r.duration_s}s | {len(r.artifact_files)} |"
        )

    if summary.judge and summary.judge.rationale:
        lines += ["", "## Judge Rationale", "", summary.judge.rationale]

    if summary.best_run:
        lines += [
            "",
            "## Promote Winner",
            "",
            "```bash",
            f"kiln promote {summary.project_dir} {summary.batch_id}/{summary.best_run}",
            "```",
        ]

    return "\n".join(lines) + "\n"


def render_summary_table(summary: BatchSummary) -> str:
    judge_scores = summary.judge.scores if summary.judge else {}
    header = f"{'RK':>2}  {'RUN':<8} {'STATUS':<7} {'CHECKS':<7} {'JUDGE':>5} {'EP':>2} {'TRN':>3} {'TOKENS':>8} {'TIME':>6}  FILES"
    sep = "-" * len(header)
    rows = [
        f"Batch {summary.batch_id} | model={summary.model} | sandbox={summary.sandbox} | wall={summary.duration_s}s",
        header,
        sep,
    ]
    for idx, r in enumerate(summary.runs, 1):
        j_str = f"{judge_scores[r.run_id]:.1f}" if r.run_id in judge_scores else "-"
        checks_str = f"{r.checks_passed}/{r.checks_total}" if r.checks_total else ("ok" if r.all_checks_passed else "0")
        err_hint = f" ({r.error[:40]})" if r.error else ""
        rows.append(
            f"{idx:>2}  {r.run_id:<8} {r.status:<7} {checks_str:<7} {j_str:>5} "
            f"{r.epochs:>2} {r.turns:>3} {r.total_tokens:>8,} {r.duration_s:>5.1f}s  "
            f"{len(r.artifact_files)}{err_hint}"
        )
    if summary.judge and summary.judge.rationale:
        rows += ["", f"Judge: {summary.judge.rationale}"]
    if summary.best_run:
        rows += [
            "",
            f"Winner: {summary.batch_id}/{summary.best_run}",
            f"Promote: kiln promote {summary.project_dir} {summary.batch_id}/{summary.best_run}",
        ]
    return "\n".join(rows)


def run_batch(
    project_dir: Path,
    llm_factory,
    config: RunConfig,
    n_runs: int = 1,
    concurrency: int = 5,
    use_judge: bool | None = None,
    judge_llm: LLMClient | None = None,
    quiet: bool = False,
    teaching: TeachingBundle | None = None,
) -> BatchSummary:
    """Execute N independent sandbox runs in parallel, then rank and optionally judge."""
    project_dir = project_dir.resolve()
    inputs_dir = project_dir / "inputs"
    if not inputs_dir.is_dir():
        raise FileNotFoundError(f"Missing inputs/ directory at {inputs_dir}")

    if teaching is None:
        teaching = load_teaching_bundle(project_dir, inputs_dir)

    batch_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    batch_dir = project_dir / "runs" / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    eff_conc = max(1, min(concurrency, n_runs))
    start_t = time.monotonic()

    def log_fn(msg: str) -> None:
        if not quiet:
            print(msg, file=sys.stderr, flush=True)

    if teaching.agents_sources:
        log_fn(f"[teach] loaded AGENTS.md ({len(teaching.agents_md)} chars)")
    if teaching.skills:
        log_fn(f"[teach] skills: {', '.join(s.name for s in teaching.skills)}")

    shared_mcp: MCPProxy | None = None
    if teaching.mcp_servers:
        sock_path = Path("/tmp") / f"kiln-mcp-{batch_id[-8:]}.sock"
        shared_mcp = MCPProxy(teaching.mcp_servers, sock_path)
        shared_mcp.start()
        log_fn(f"[mcp] host proxy ready: {', '.join(shared_mcp.clients.keys()) or 'none'}")
        for srv, err in shared_mcp.startup_errors.items():
            log_fn(f"[mcp] server '{srv}' failed to start: {err}")

    def _worker(i: int) -> RunSummary:
        run_id = f"run-{i:02d}"
        llm = llm_factory(i)
        return run_single(
            run_id=run_id,
            inputs_dir=inputs_dir,
            run_dir=batch_dir / run_id,
            llm=llm,
            config=config,
            on_event=log_fn,
            teaching=teaching,
            mcp_proxy=shared_mcp,
        )

    results: list[RunSummary] = []
    try:
        if eff_conc == 1:
            for i in range(1, n_runs + 1):
                results.append(_worker(i))
        else:
            with ThreadPoolExecutor(max_workers=eff_conc) as pool:
                futs = [pool.submit(_worker, i) for i in range(1, n_runs + 1)]
                for fut in as_completed(futs):
                    results.append(fut.result())
    finally:
        if shared_mcp is not None:
            shared_mcp.close()

    # Deterministic baseline ranking.
    results.sort(key=deterministic_rank_key, reverse=True)

    should_judge = (n_runs > 1) if use_judge is None else use_judge
    judge_res: JudgeResult | None = None
    passing = [r for r in results if r.status == "passed"]
    viable = [r for r in results if r.status != "error" and len(r.artifact_files) > 0]
    judge_pool = passing if len(passing) >= 2 else (viable[:5] if len(viable) >= 2 else [])

    if should_judge and len(judge_pool) >= 2:
        log_fn(f"[judge] comparing {len(judge_pool)} candidates...")
        try:
            j_client = judge_llm or llm_factory(0)
            judge_res = run_judge(
                j_client,
                inputs_dir,
                batch_dir,
                judge_pool,
                agents_md=teaching.agents_md,
            )
            # Re-order judge_pool by judge ranking while keeping non-passing runs below passing ones.
            rank_pos = {rid: idx for idx, rid in enumerate(judge_res.ranking)}
            results.sort(
                key=lambda r: (
                    1 if r.status == "passed" else 0,
                    -(rank_pos[r.run_id]) if r.run_id in rank_pos else -999,
                    deterministic_rank_key(r),
                ),
                reverse=True,
            )
        except Exception as e:
            log_fn(f"[judge] failed (falling back to deterministic rank): {e}")

    best_run = None
    if judge_res and judge_res.best_run:
        best_run = judge_res.best_run
    elif passing:
        best_run = results[0].run_id
    elif viable:
        best_run = viable[0].run_id

    sample_model = results[0].model if results else ""
    sample_backend = results[0].backend if results else config.sandbox

    summary = BatchSummary(
        batch_id=batch_id,
        project_dir=str(project_dir),
        model=sample_model,
        sandbox=sample_backend,
        n_runs=n_runs,
        concurrency=eff_conc,
        duration_s=round(time.monotonic() - start_t, 2),
        best_run=best_run,
        runs=results,
        judge=judge_res,
    )

    (batch_dir / "summary.json").write_text(
        json.dumps(asdict(summary), indent=2), encoding="utf-8"
    )
    (batch_dir / "summary.md").write_text(
        render_summary_markdown(summary), encoding="utf-8"
    )
    return summary
