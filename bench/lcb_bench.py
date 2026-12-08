#!/usr/bin/env python3
"""Fair, zero-leakage LiveCodeBench v6 (`all33`) benchmark runner for `kiln`.

Fairness contract:
- Identical dataset (`test6.jsonl` + `all33.txt` + `r13.txt`) and exact grader
  (`eval/suites/livecodebench.py`, float_tol=1e-6, timeout=5.0s) used by Stock Flare T=1.
- Inside each kiln project's read-only `inputs/`: ONLY the problem statement and
  public sample cases (`public_test_cases`). Private hidden test cases NEVER enter
  the sandbox.
- After kiln exits, the single promoted `artifacts/solution.py` is graded once
  against ALL public + private test cases.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

LOOPS_REPO = Path("/Users/elliot/dev/models/ds41flash1017-looped")
BENCH_DATA = LOOPS_REPO / "bench_data"
STOCK_BASELINE_JSON = Path(
    "/Users/elliot/Dropbox/wiki/tools/verne.sh/content/artifacts/looped-deepseek-v41-flare/stock_flare_t1_combined_eval.json"
)

sys.path.insert(0, str(LOOPS_REPO))
from eval.suites.livecodebench import (  # noqa: E402
    FLOAT_TOLERANCE,
    TestCase,
    _decode_test_cases,
    run_functional_test,
    run_stdin_test,
)


def load_all33_with_split_cases(
    split_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    wanted = set(p.strip() for p in (BENCH_DATA / "all33.txt").read_text().splitlines() if p.strip())
    r13 = set(p.strip() for p in (BENCH_DATA / "r13.txt").read_text().splitlines() if p.strip())
    if split_ids:
        wanted = wanted & split_ids

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with (BENCH_DATA / "test6.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row.get("question_id") or row.get("id") or "")
            if qid not in wanted or qid in seen:
                continue
            seen.add(qid)

            pub = _decode_test_cases(row.get("public_test_cases"))
            priv = _decode_test_cases(row.get("private_test_cases"))
            meta = row.get("metadata") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except json.JSONDecodeError:
                    meta = {}
            fn_name = row.get("fn_name") or (meta.get("func_name") if isinstance(meta, dict) else None)
            rows.append(
                {
                    "question_id": qid,
                    "title": str(row.get("question_title") or row.get("title") or qid),
                    "prompt": str(row.get("question_content") or row.get("prompt") or ""),
                    "difficulty": str(row.get("difficulty") or "unknown").lower(),
                    "platform": str(row.get("platform") or "unknown").lower(),
                    "starter_code": str(row.get("starter_code") or ""),
                    "fn_name": str(fn_name) if fn_name else None,
                    "is_hardest13": qid in r13,
                    "public_cases": pub,
                    "private_cases": priv,
                }
            )
    rows.sort(key=lambda r: r["question_id"])
    return rows


PUBLIC_CHECK_PY = r'''#!/usr/bin/env python3
"""Public sample test checker (ONLY public sample cases — zero private test leakage)."""
import json, math, os, re, subprocess, sys, tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

FLOAT_TOL = 1e-6
INT_RE = re.compile(r"^[+-]?\d+$")

def tok_match(a, e):
    if a == e:
        return True
    if INT_RE.match(a) and INT_RE.match(e):
        return int(a) == int(e)
    try:
        da, de = Decimal(a), Decimal(e)
        if da.is_finite() and de.is_finite():
            return abs(da - de) <= max(Decimal(str(FLOAT_TOL)), Decimal(str(FLOAT_TOL)) * abs(de))
    except InvalidOperation:
        pass
    try:
        fa, fe = float(a), float(e)
        return math.isfinite(fa) and math.isfinite(fe) and abs(fa - fe) <= max(FLOAT_TOL, FLOAT_TOL * abs(fe))
    except ValueError:
        return False

def out_match(actual, expected):
    al = [x.rstrip() for x in actual.replace("\r\n", "\n").splitlines()]
    el = [x.rstrip() for x in expected.replace("\r\n", "\n").splitlines()]
    while al and al[-1] == "": al.pop()
    while el and el[-1] == "": el.pop()
    if al == el:
        return True
    at, et = actual.split(), expected.split()
    return len(at) == len(et) and all(tok_match(a, e) for a, e in zip(at, et))

def val_match(a, e):
    if type(a) is bool or type(e) is bool:
        return type(a) is type(e) and a == e
    if isinstance(a, int) and isinstance(e, int):
        return a == e
    if isinstance(a, (int, float)) and isinstance(e, (int, float)):
        return math.isfinite(float(a)) and math.isfinite(float(e)) and abs(float(a) - float(e)) <= max(FLOAT_TOL, FLOAT_TOL * abs(float(e)))
    if isinstance(a, (list, tuple)) and isinstance(e, (list, tuple)):
        return len(a) == len(e) and all(val_match(x, y) for x, y in zip(a, e))
    if isinstance(a, dict) and isinstance(e, dict):
        return set(a.keys()) == set(e.keys()) and all(val_match(a[k], e[k]) for k in e)
    return a == e

sol = Path(os.environ["KILN_ARTIFACTS"]) / "solution.py"
if not sol.is_file():
    print(f"FAIL: Missing {sol}")
    sys.exit(1)

meta = json.loads((Path(os.environ["KILN_INPUTS"]) / "public_tests.json").read_text(encoding="utf-8"))
fn_name = meta.get("fn_name")
cases = meta.get("cases", [])

for idx, tc in enumerate(cases, 1):
    ttype = tc.get("testtype", "stdin")
    if ttype == "functional" and fn_name:
        try:
            args = json.loads(tc["input"])
            if not isinstance(args, list):
                args = [args]
        except Exception:
            args = [json.loads(line) for line in tc["input"].splitlines() if line.strip()]
        expected = json.loads(tc["output"])
        harness = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(sol.parent)!r})\n"
            "from solution import *\n"
            "payload = json.loads(sys.stdin.read())\n"
            "fn = payload['fn_name']\n"
            "target = getattr(Solution(), fn) if ('Solution' in globals() and hasattr(Solution, fn)) else globals()[fn]\n"
            "print(json.dumps({'result': target(*payload['args'])}))\n"
        )
        p = subprocess.run([sys.executable, "-c", harness], input=json.dumps({"fn_name": fn_name, "args": args}), capture_output=True, text=True, timeout=5)
        if p.returncode != 0:
            print(f"FAIL public case {idx}: runtime error: {p.stderr.strip()[-400:]}")
            sys.exit(1)
        got = json.loads(p.stdout)["result"]
        if not val_match(got, expected):
            print(f"FAIL public case {idx}: got={got!r}, expected={expected!r}")
            sys.exit(1)
    else:
        p = subprocess.run([sys.executable, str(sol)], input=tc["input"], capture_output=True, text=True, timeout=5)
        if p.returncode != 0:
            print(f"FAIL public case {idx}: runtime error: {p.stderr.strip()[-400:]}")
            sys.exit(1)
        if not out_match(p.stdout, tc["output"]):
            print(f"FAIL public case {idx}: got={p.stdout.strip()[:200]!r}, expected={tc['output'].strip()[:200]!r}")
            sys.exit(1)

print(f"ALL {len(cases)} PUBLIC SAMPLE CASES PASSED")
'''


def build_kiln_project(prob: dict[str, Any], proj_dir: Path) -> None:
    inputs_dir = proj_dir / "inputs"
    checks_dir = inputs_dir / "checks"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    checks_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    is_func = bool(prob["fn_name"]) and any(c.testtype == "functional" for c in prob["public_cases"] + prob["private_cases"])
    if is_func:
        contract = (
            f"Write a standalone Python 3 solution at `artifacts/solution.py` implementing "
            f"`class Solution` with method `{prob['fn_name']}` (matching the starter code below). "
            f"Must run cleanly within 5s per test case with standard library only."
        )
        if prob["starter_code"].strip():
            contract += f"\n\n## Starter Code\n```python\n{prob['starter_code'].strip()}\n```"
    else:
        contract = (
            "Write a standalone Python 3 solution at `artifacts/solution.py` that reads from "
            "standard input (`sys.stdin`) and prints the exact required answer to standard output. "
            "Must run cleanly within 5s per test case with standard library only."
        )

    spec_md = (
        f"# {prob['title']} ({prob['question_id']})\n\n"
        f"## Deliverable Contract\n{contract}\n\n"
        f"## Problem Statement\n{prob['prompt'].strip()}\n"
    )
    (inputs_dir / "spec.md").write_text(spec_md, encoding="utf-8")

    agents_md = (
        "# AGENTS.md — Competitive Programming Discipline\n\n"
        "- Deliverable MUST be placed at `$KILN_ARTIFACTS/solution.py`.\n"
        "- **Write-first rule:** Write your first clean, working `$KILN_ARTIFACTS/solution.py` and "
        "verify it passes `$KILN_INPUTS/checks/01_public.py` within your first 3-4 turns. NEVER leave "
        "`$KILN_ARTIFACTS/solution.py` empty while exploring in `$KILN_WORK`!\n"
        "- Once a public-passing `$KILN_ARTIFACTS/solution.py` is on disk, spend 1-2 quick turns "
        "differential-testing against a small brute-force check and checking worst-case max-N speed "
        "(<2s), updating `$KILN_ARTIFACTS/solution.py` in place, then re-verify `01_public.py` and STOP.\n"
        "- Handle edge cases: N=1, N=2, all-equal values, modular arithmetic, `sys.setrecursionlimit`, "
        "and fast I/O (`sys.stdin.buffer.read`). Never hardcode sample outputs.\n"
    )
    (inputs_dir / "AGENTS.md").write_text(agents_md, encoding="utf-8")

    pub_payload = {
        "fn_name": prob["fn_name"],
        "cases": [
            {"input": c.input, "output": c.output, "testtype": c.testtype}
            for c in prob["public_cases"]
        ],
    }
    (inputs_dir / "public_tests.json").write_text(json.dumps(pub_payload, indent=2), encoding="utf-8")

    chk_path = checks_dir / "01_public.py"
    chk_path.write_text(PUBLIC_CHECK_PY, encoding="utf-8")
    chk_path.chmod(chk_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def grade_solution_private(prob: dict[str, Any], sol_path: Path) -> dict[str, Any]:
    """Grade against ALL official public + private LiveCodeBench test cases."""
    all_cases: list[TestCase] = list(prob["public_cases"]) + list(prob["private_cases"])
    if not sol_path.is_file():
        return {
            "passed": False,
            "passed_cases": 0,
            "total_cases": len(all_cases),
            "failure_reason": "missing artifacts/solution.py",
        }
    code = sol_path.read_text(encoding="utf-8", errors="replace")
    if not code.strip():
        return {
            "passed": False,
            "passed_cases": 0,
            "total_cases": len(all_cases),
            "failure_reason": "empty solution.py",
        }

    passed_cases = 0
    first_fail = ""
    for tc in all_cases:
        if tc.testtype == "functional" and prob["fn_name"]:
            ok, reason = run_functional_test(
                code, prob["fn_name"], tc, timeout_s=5.0, float_tol=FLOAT_TOLERANCE
            )
        else:
            ok, reason = run_stdin_test(
                code, tc, timeout_s=5.0, float_tol=FLOAT_TOLERANCE
            )
        if ok:
            passed_cases += 1
        elif not first_fail:
            first_fail = reason
            # Stop early on first failure for speed (matches LCB exact pass/fail semantics)
            break

    return {
        "passed": passed_cases == len(all_cases),
        "passed_cases": passed_cases,
        "total_cases": len(all_cases),
        "failure_reason": "" if passed_cases == len(all_cases) else first_fail,
    }


def run_one_problem(
    prob: dict[str, Any],
    out_root: Path,
    base_url: str,
    model: str,
    mode: str,
    exec_slots: int,
    max_wall_s: int,
) -> dict[str, Any]:
    qid = prob["question_id"]
    proj_dir = out_root / "problems" / qid
    build_kiln_project(prob, proj_dir)

    cmd = [
        "kiln",
        "run",
        str(proj_dir),
        "--base-url",
        base_url,
        "-m",
        model,
        "--exec-slots",
        str(exec_slots),
        "--promote-best",
        "--json",
        "--quiet",
    ]
    if mode == "iso":
        # Single-worker bash + sawtooth with built-in wall-clock deadline countdown
        cmd += [
            "--rounds", "1",
            "-n", "1",
            "-j", "1",
            "--no-judge",
            "--max-epochs", "3",
            "--max-turns", "18",
            "--max-epoch-tokens", "24000",
            "--max-total-tokens", "450000",
            "--max-batch-tokens", "500000",
            "--max-wall-s", str(max_wall_s),
            "--cmd-timeout", "20",
        ]
        hard_timeout = max_wall_s + 180
    elif mode == "ratchet":
        # Multi-challenger Ratchet + Executable Bar-Raiser (invents brute-force stress checks!)
        cmd += [
            "--rounds", "2",
            "-n", "3",
            "-j", "3",
            "--anchor", "grandmaster competitive programmer (tourist / AtCoder Red)",
            "--raiser-turns", "12",
            "--max-epochs", "3",
            "--max-turns", "18",
            "--max-epoch-tokens", "24000",
            "--max-total-tokens", "450000",
            "--max-batch-tokens", "2500000",
            "--max-wall-s", str(max_wall_s),
            "--cmd-timeout", "20",
        ]
        hard_timeout = (max_wall_s * 3) + 240
    else:
        raise ValueError(f"Unknown mode: {mode}")

    t0 = time.monotonic()
    timed_out = False
    kiln_rc = 0
    kiln_meta: dict[str, Any] = {}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=hard_timeout)
        kiln_rc = proc.returncode
        try:
            kiln_meta = json.loads(proc.stdout)
        except Exception:
            pass
    except subprocess.TimeoutExpired:
        timed_out = True
        kiln_rc = 124
    wall_s = round(time.monotonic() - t0, 2)

    sol_path = proj_dir / "artifacts" / "solution.py"
    grade = grade_solution_private(prob, sol_path)
    total_tokens = int(kiln_meta.get("total_tokens") or 0)
    completion_tokens = sum(
        int(r.get("completion_tokens") or 0)
        for rd in (kiln_meta.get("rounds") or [])
        for r in (rd.get("runs") or [])
    ) + sum(
        int((rd.get("bar_raiser") or {}).get("completion_tokens") or 0)
        + int((rd.get("judge") or {}).get("completion_tokens") or 0)
        for rd in (kiln_meta.get("rounds") or [])
    )
    if total_tokens == 0:
        for rf in (proj_dir / "runs").rglob("result.json"):
            try:
                rd = json.loads(rf.read_text(encoding="utf-8"))
                total_tokens += int(rd.get("total_tokens") or 0)
                completion_tokens += int(rd.get("completion_tokens") or 0)
            except Exception:
                pass
    rounds_run = len(kiln_meta.get("rounds") or [])
    raiser_added = sum(
        len((rd.get("bar_raiser") or {}).get("accepted_checks") or [])
        for rd in (kiln_meta.get("rounds") or [])
    )

    reason = grade["failure_reason"]
    if timed_out and not grade["passed"]:
        reason = f"outer timeout ({hard_timeout}s); {reason}"

    rec = {
        "question_id": qid,
        "title": prob["title"],
        "difficulty": prob["difficulty"],
        "platform": prob["platform"],
        "is_hardest13": prob["is_hardest13"],
        "passed": grade["passed"],
        "passed_cases": grade["passed_cases"],
        "total_cases": grade["total_cases"],
        "failure_reason": reason,
        "wall_clock_s": wall_s,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "rounds_run": rounds_run,
        "raiser_checks_added": raiser_added,
        "kiln_rc": kiln_rc,
    }
    status_str = "PASS" if rec["passed"] else f"FAIL ({rec['failure_reason'][:60]})"
    print(
        f"[{qid:10s}] {status_str} | {wall_s:6.1f}s | comp={completion_tokens:>6,} | tot={total_tokens:>7,} | raiser=+{raiser_added}",
        file=sys.stderr,
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Fair LiveCodeBench all33 benchmark for kiln vs Stock Flare T=1")
    ap.add_argument("--mode", choices=["iso", "ratchet"], default="iso")
    ap.add_argument("--base-url", default="http://llm-hub:8000/v1")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--parallel-problems", type=int, default=6)
    ap.add_argument("--exec-slots", type=int, default=4)
    ap.add_argument("--max-wall-s", type=int, default=240)
    ap.add_argument("--ids", help="Optional comma-separated subset of question_ids (e.g. abc392_g)")
    ap.add_argument("--out-dir", default="/Users/elliot/Dropbox/wiki/tools/kiln/bench/runs")
    args = ap.parse_args()

    split_ids = set(x.strip() for x in args.ids.split(",") if x.strip()) if args.ids else None
    problems = load_all33_with_split_cases(split_ids)
    if not problems:
        print("No problems matched!", file=sys.stderr)
        return 1

    run_id = f"lcb-{args.mode}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_root = Path(args.out_dir) / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        f"Starting {run_id}: {len(problems)} problems | mode={args.mode} | "
        f"parallel={args.parallel_problems} | model={args.model} @ {args.base_url}",
        file=sys.stderr,
        flush=True,
    )

    t_suite = time.monotonic()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.parallel_problems, len(problems)))) as pool:
        futs = [
            pool.submit(
                run_one_problem,
                p,
                out_root,
                args.base_url,
                args.model,
                args.mode,
                args.exec_slots,
                args.max_wall_s,
            )
            for p in problems
        ]
        for fut in as_completed(futs):
            results.append(fut.result())

    suite_wall_s = round(time.monotonic() - t_suite, 2)
    results.sort(key=lambda r: r["question_id"])

    passed_all = sum(1 for r in results if r["passed"])
    h13 = [r for r in results if r["is_hardest13"]]
    passed_h13 = sum(1 for r in h13 if r["passed"])
    sum_prob_wall = round(sum(r["wall_clock_s"] for r in results), 2)
    total_tok = sum(r["total_tokens"] for r in results)
    total_comp_tok = sum(r["completion_tokens"] for r in results)

    # Load Stock T=1 baseline for exact per-problem delta
    stock_by_id: dict[str, bool] = {}
    if STOCK_BASELINE_JSON.is_file():
        sd = json.loads(STOCK_BASELINE_JSON.read_text(encoding="utf-8"))
        for p in sd["suites"]["livecodebench"]["problems"]:
            stock_by_id[p["question_id"]] = bool(p["passed"])

    newly_solved = [r["question_id"] for r in results if r["passed"] and stock_by_id.get(r["question_id"]) is False]
    regressed = [r["question_id"] for r in results if not r["passed"] and stock_by_id.get(r["question_id"]) is True]
    still_failed = [r["question_id"] for r in results if not r["passed"]]

    summary = {
        "run_id": run_id,
        "mode": args.mode,
        "model": args.model,
        "base_url": args.base_url,
        "parallel_problems": args.parallel_problems,
        "total": len(results),
        "passed": passed_all,
        "pass_rate": round(passed_all / len(results), 4),
        "hardest13_passed": passed_h13,
        "hardest13_total": len(h13),
        "suite_wall_clock_s": suite_wall_s,
        "sum_problem_wall_clock_s": sum_prob_wall,
        "wall_clock_s_per_solved_suite": round(suite_wall_s / passed_all, 2) if passed_all else None,
        "wall_clock_s_per_solved_serial": round(sum_prob_wall / passed_all, 2) if passed_all else None,
        "total_completion_tokens": total_comp_tok,
        "mean_completion_tokens_per_problem": round(total_comp_tok / len(results), 1),
        "total_tokens": total_tok,
        "mean_tokens_per_problem": round(total_tok / len(results), 1),
        "vs_stock_t1_newly_solved": newly_solved,
        "vs_stock_t1_regressed": regressed,
        "failed_ids": still_failed,
        "problems": results,
    }

    (out_root / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        f"# LiveCodeBench `all33` — `kiln` ({args.mode}) vs Stock Flare `T=1`",
        "",
        f"- **Model:** `{args.model}` @ `{args.base_url}`",
        f"- **All 33:** **{passed_all}/{len(results)}** ({summary['pass_rate']*100:.1f}%) — Stock T=1 baseline: `25/33` (75.8%)",
        f"- **Hardest 13:** **{passed_h13}/{len(h13)}** — Stock T=1 baseline: `8/13` (61.5%)",
        f"- **Suite wall clock:** `{suite_wall_s}s` ({summary['wall_clock_s_per_solved_suite'] or 'N/A'}s / solved) — Stock T=1: `2742.7s` (`107.5s` / solved)",
        f"- **Mean completion tokens / problem:** `{summary['mean_completion_tokens_per_problem']:,}` — Stock T=1: `15,980`",
        f"- **Newly solved vs Stock T=1 ({len(newly_solved)}):** {', '.join(newly_solved) or 'none'}",
        f"- **Regressed vs Stock T=1 ({len(regressed)}):** {', '.join(regressed) or 'none'}",
        f"- **Still failing ({len(still_failed)}):** {', '.join(still_failed) or 'none'}",
        "",
        "| Problem | Diff | Stock T=1 | kiln | Wall s | Tokens | Raiser+ | Note |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        st1 = "PASS" if stock_by_id.get(r["question_id"]) else ("FAIL" if r["question_id"] in stock_by_id else "-")
        kr = "PASS" if r["passed"] else "FAIL"
        md_lines.append(
            f"| `{r['question_id']}` | {r['difficulty']} | {st1} | **{kr}** | "
            f"{r['wall_clock_s']} | {r['total_tokens']:,} | +{r['raiser_checks_added']} | {r['failure_reason'][:50]} |"
        )
    (out_root / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md_lines[:11]))
    print(f"\nSaved: {out_root / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
