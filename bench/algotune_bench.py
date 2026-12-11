#!/usr/bin/env python3
"""AlgoTune Continuous-Score Benchmark Harness for `kiln` (single / iso / ratchet / evolve).

Uses genuine Stanford AlgoTune tasks (`bench/vendor/AlgoTune/AlgoTuneTasks/`) with:
- Strict dev/test split (zero overfitting):
  - Dev seeds [101..105]: visible inside sandbox via `inputs/checks/01_bench.sh`, which
    verifies `is_solution()` and emits `KILN_SCORE: <speedup_x>` for quantitative MAP-Elites.
  - Held-out Test seeds [9001..9008]: NEVER enter the sandbox. Graded once at the end in
    a clean isolated host subprocess measuring exact median speedup (`ref_ms / sol_ms`)
    after 1 warmup call (matching AlgoTune's steady-state timing contract).
- Supports four directly comparable regimes on the exact same local model (DS4.1 Flash):
  - `single`:  1-shot LLM call (zero bash / zero profiling baseline)
  - `iso`:     `kiln run --rounds 1 -n 1` (single bash worker + sawtooth)
  - `ratchet`: `kiln run --rounds 2 -n 3` (parallel challengers)
  - `evolve`:  `kiln evolve` (MAP-Elites micro-agent archive optimizing `KILN_SCORE`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ALGOTUNE_ROOT = BENCH_DIR / "vendor" / "AlgoTune" / "AlgoTuneTasks"
VENV_PYTHON = BENCH_DIR / ".venv" / "bin" / "python"

DEV_SEEDS = [101, 102, 103, 104, 105]
TEST_SEEDS = [9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]

# 12 diverse real AlgoTune tasks spanning 6 domains, calibrated to ~15-85ms reference time
ALGOCORE12: list[dict[str, Any]] = [
    {"id": "convolve2d_full_fill", "n": 5, "domain": "signal"},
    {"id": "articulation_points", "n": 420, "domain": "graph"},
    {"id": "shortest_path_dijkstra", "n": 220, "domain": "graph"},
    {"id": "minimum_spanning_tree", "n": 420, "domain": "graph"},
    {"id": "graph_global_efficiency", "n": 280, "domain": "graph"},
    {"id": "stable_matching", "n": 750, "domain": "combinatorics"},
    {"id": "ode_lorenz96_nonchaotic", "n": 15, "domain": "ode"},
    {"id": "pde_burgers1d", "n": 10, "domain": "pde"},
    {"id": "psd_cone_projection", "n": 260, "domain": "linalg"},
    {"id": "polynomial_real", "n": 220, "domain": "numerical"},
    {"id": "spectral_clustering", "n": 60, "domain": "ml"},
    {"id": "min_weight_assignment", "n": 380, "domain": "combinatorics"},
]

# 4 genuinely unseen AlgoTune tasks (never inspected during kiln development), calibrated to ~16-60ms ref
UNSEEN4: list[dict[str, Any]] = [
    {"id": "pagerank", "n": 600, "domain": "graph"},
    {"id": "kmeans", "n": 100, "domain": "ml"},
    {"id": "pde_heat1d", "n": 5, "domain": "pde"},
    {"id": "matrix_exponential", "n": 150, "domain": "linalg"},
]

# 8 genuinely unseen AlgoTune tasks across 6 domains (never inspected during kiln development)
UNSEEN8: list[dict[str, Any]] = UNSEEN4 + [
    {"id": "max_flow_min_cost", "n": 35, "domain": "combinatorics"},
    {"id": "fft_convolution", "n": 150000, "domain": "signal"},
    {"id": "count_connected_components", "n": 800, "domain": "graph"},
    {"id": "voronoi_diagram", "n": 2000, "domain": "geometry"},
]

# 12 audited AlgoTune tasks across 8 domains (strict exact/numerical verifiers — excludes shape-only voronoi_diagram)
BENCH12: list[dict[str, Any]] = [
    {"id": "pagerank", "n": 600, "domain": "graph"},
    {"id": "kmeans", "n": 100, "domain": "ml"},
    {"id": "pde_heat1d", "n": 5, "domain": "pde"},
    {"id": "matrix_exponential", "n": 150, "domain": "linalg"},
    {"id": "max_flow_min_cost", "n": 35, "domain": "combinatorics"},
    {"id": "fft_convolution", "n": 150000, "domain": "signal"},
    {"id": "count_connected_components", "n": 800, "domain": "graph"},
    {"id": "shortest_path_dijkstra", "n": 220, "domain": "graph"},
    {"id": "stable_matching", "n": 750, "domain": "combinatorics"},
    {"id": "ode_lorenz96_nonchaotic", "n": 15, "domain": "ode"},
    {"id": "psd_cone_projection", "n": 260, "domain": "linalg"},
    {"id": "polynomial_real", "n": 220, "domain": "numerical"},
]


EVAL_WORKER_PY = r'''#!/usr/bin/env python3
"""Standalone AlgoTune task evaluator (dev inside sandbox or held-out test on host)."""
import argparse
import copy
import importlib.util
import json
import statistics
import sys
import time
import traceback
import types
from pathlib import Path


def load_task(algotune_root: Path, task_id: str):
    base_mod = types.ModuleType("AlgoTuneTasks.base")
    registry = {}

    class Task:
        def __init__(self, **kwargs):
            pass

    def register_task(name):
        def dec(cls):
            registry[name] = cls
            return cls
        return dec

    base_mod.Task = Task
    base_mod.register_task = register_task
    pkg = types.ModuleType("AlgoTuneTasks")
    pkg.__path__ = [str(algotune_root)]
    sys.modules["AlgoTuneTasks"] = pkg
    sys.modules["AlgoTuneTasks.base"] = base_mod

    py_path = algotune_root / task_id / f"{task_id}.py"
    spec = importlib.util.spec_from_file_location(f"AlgoTuneTasks.{task_id}", py_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return registry[task_id]()


def load_solver(solver_path: Path):
    parent = str(solver_path.parent.resolve())
    if parent not in sys.path:
        sys.path.insert(0, parent)
    mod_name = solver_path.stem  # "solver" — matches solver.py on sys.path for Numba cache=True
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, solver_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "Solver"):
        raise AttributeError("solver.py must define class Solver with solve(self, problem)")
    return mod.Solver()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algotune-root", required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--solver", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json-out", action="store_true")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    solver_path = Path(args.solver)
    if not solver_path.is_file():
        res = {"valid": False, "error": f"missing {solver_path}", "speedup": 0.0}
        if args.json_out:
            print(json.dumps(res))
        else:
            print(res["error"], file=sys.stderr)
        return 1

    try:
        task = load_task(Path(args.algotune_root), args.task_id)
        problems = [task.generate_problem(n=args.n, random_seed=s) for s in seeds]
    except Exception as e:
        res = {"valid": False, "error": f"task load error: {e}", "speedup": 0.0}
        if args.json_out:
            print(json.dumps(res))
        else:
            print(res["error"], file=sys.stderr)
        return 1

    try:
        t_init0 = time.perf_counter()
        solver = load_solver(solver_path)
        init_ms = (time.perf_counter() - t_init0) * 1000.0
    except Exception as e:
        tb = traceback.format_exc(limit=4)
        res = {"valid": False, "error": f"solver import/init error: {e}\n{tb}", "speedup": 0.0}
        if args.json_out:
            print(json.dumps(res))
        else:
            print(res["error"], file=sys.stderr)
        return 1

    # Warmup call (exempts JIT compilation / cache warm from steady-state score)
    try:
        warm_out = solver.solve(problems[0])
        if not task.is_solution(problems[0], warm_out):
            res = {"valid": False, "error": f"incorrect output on warmup seed={seeds[0]}", "speedup": 0.0}
            if args.json_out:
                print(json.dumps(res))
            else:
                print(res["error"], file=sys.stderr)
            return 1
    except Exception as e:
        tb = traceback.format_exc(limit=4)
        res = {"valid": False, "error": f"warmup exception: {e}\n{tb}", "speedup": 0.0}
        if args.json_out:
            print(json.dumps(res))
        else:
            print(res["error"], file=sys.stderr)
        return 1

    # Reference warmup
    _ = task.solve(problems[0])

    ref_times_ms = []
    sol_times_ms = []
    ratios = []

    for seed, prob in zip(seeds, problems):
        # Correctness verification on every instance
        try:
            out = solver.solve(prob)
            if not task.is_solution(prob, out):
                res = {"valid": False, "error": f"is_solution() returned False on seed={seed}", "speedup": 0.0}
                if args.json_out:
                    print(json.dumps(res))
                else:
                    print(res["error"], file=sys.stderr)
                return 1
        except Exception as e:
            tb = traceback.format_exc(limit=4)
            res = {"valid": False, "error": f"exception on seed={seed}: {e}\n{tb}", "speedup": 0.0}
            if args.json_out:
                print(json.dumps(res))
            else:
                print(res["error"], file=sys.stderr)
            return 1

        # Interleaved timing on FRESH deep-copied inputs (prevents in-place mutation or id(prob) caching!)
        r_runs = []
        s_runs = []
        for _ in range(args.repeats):
            p_ref = copy.deepcopy(prob)
            t0 = time.perf_counter()
            task.solve(p_ref)
            r_runs.append((time.perf_counter() - t0) * 1000.0)

            p_sol = copy.deepcopy(prob)
            t1 = time.perf_counter()
            out_t = solver.solve(p_sol)
            s_runs.append((time.perf_counter() - t1) * 1000.0)
            if not task.is_solution(prob, out_t):
                res = {"valid": False, "error": f"timed repeat failed is_solution() on seed={seed}", "speedup": 0.0}
                if args.json_out:
                    print(json.dumps(res))
                else:
                    print(res["error"], file=sys.stderr)
                return 1

        rm = statistics.median(r_runs)
        sm = max(statistics.median(s_runs), 1e-6)
        ref_times_ms.append(rm)
        sol_times_ms.append(sm)
        ratios.append(rm / sm)

    ref_med = statistics.median(ref_times_ms)
    sol_med = statistics.median(sol_times_ms)
    # Geometric mean of per-instance speedups (matches AlgoTune methodology)
    import math
    gmean_speedup = math.exp(sum(math.log(max(r, 1e-6)) for r in ratios) / len(ratios))

    res = {
        "valid": True,
        "error": "",
        "task_id": args.task_id,
        "n": args.n,
        "instances": len(seeds),
        "init_ms": round(init_ms, 2),
        "ref_ms": round(ref_med, 3),
        "sol_ms": round(sol_med, 3),
        "speedup": round(gmean_speedup, 4),
    }
    if args.json_out:
        print(json.dumps(res))
    else:
        print(
            f"PASS {args.task_id} ({len(seeds)} instances, n={args.n}): "
            f"ref={ref_med:.2f}ms -> sol={sol_med:.2f}ms | speedup={gmean_speedup:.3f}x (init={init_ms:.1f}ms)"
        )
        print(f"KILN_SCORE: {gmean_speedup:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def load_task_materials(task_id: str) -> tuple[str, str]:
    tdir = ALGOTUNE_ROOT / task_id
    desc = (tdir / "description.txt").read_text(encoding="utf-8", errors="replace").strip()
    ref_code = (tdir / f"{task_id}.py").read_text(encoding="utf-8", errors="replace").strip()
    return desc, ref_code


def build_kiln_project(task: dict[str, Any], proj_dir: Path) -> None:
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    inputs_dir = proj_dir / "inputs"
    checks_dir = inputs_dir / "checks"
    checks_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    task_id = task["id"]
    n = task["n"]
    desc, ref_code = load_task_materials(task_id)

    spec_md = f"""# AlgoTune Optimization Task: `{task_id}` (domain: {task['domain']}, n={n})

## Goal
Produce a **maximally fast**, **100% mathematically correct** implementation in `artifacts/solver.py` defining:

```python
class Solver:
    def __init__(self):
        # Optional one-time setup / compilation / JIT warmup (exempt from runtime score)
        pass

    def solve(self, problem, **kwargs):
        ...
```

Your score is the **geometric mean speedup** (`T_reference / T_solver`) verified by `$KILN_INPUTS/checks/01_bench.sh` (`KILN_SCORE: <speedup_x>`, higher is better) and later graded on held-out random instances (`n={n}` with unseen seeds).

## Problem Description
{desc}

## Reference Implementation (Beat This!)
Read-only copy also at `$KILN_INPUTS/reference.py`:

```python
{ref_code}
```

## Deliverable Requirements
- Write final code to `$KILN_ARTIFACTS/solver.py` (and any compiled `.so` extensions it loads next to it inside `$KILN_ARTIFACTS/`).
- Must pass `$KILN_INPUTS/checks/01_bench.sh` with exit code 0 on all dev instances AND generalize to arbitrary unseen random seeds (no caching or hardcoding inputs!).
"""
    (inputs_dir / "spec.md").write_text(spec_md, encoding="utf-8")
    (inputs_dir / "reference.py").write_text(ref_code + "\n", encoding="utf-8")

    agents_md = f"""# AGENTS.md — High-Performance AlgoTune Rules

- **Available tools in PATH:** Python 3.12 with `numpy`, `scipy`, `numba`, `cython`, `networkx`, `scikit-learn`, PLUS native C/C++ compilers (`gcc -O3 -march=native -shared -fPIC`, `g++`, or `clang` if installed) via `ctypes` or `cython`!
- **Workflow (FAST):**
  1. Immediately inspect `$KILN_INPUTS/reference.py` to spot the algorithmic bottleneck (Python loops, NetworkX overhead, direct vs FFT, generic LAPACK/SciPy wrappers, redundant allocations).
  2. Write a clean working `$KILN_ARTIFACTS/solver.py` early, run `bash "$KILN_INPUTS/checks/01_bench.sh"`, and measure `KILN_SCORE`.
  3. Profile and iterate! Consider: better asymptotics, vectorization, Numba `@njit`, Cython, or compiling a tiny C shared library (`gcc -O3 -ffast-math -shared -fPIC ... -o "$KILN_ARTIFACTS/_fast.so"`) loaded with `ctypes` relative to `Path(__file__).parent`!
- **Numba / Compiler cache inside sandbox:** Always use `NUMBA_CACHE_DIR="$TMPDIR/numba_cache"` (already set in check script). Never write outside `$KILN_WORK`, `$KILN_ARTIFACTS`, or `$TMPDIR`.
- **Self-contained artifacts:** Anything `solver.py` imports or loads (like `_fast.so` or helper `.py` modules) MUST live inside `$KILN_ARTIFACTS/` and be loaded via `Path(__file__).resolve().parent`.
- **Strict correctness & zero cheating:** Never hardcode outputs, memoize across calls by seed/input, or relax numerical accuracy past `is_solution()` tolerances.
- **Stop cleanly** once you have a verified high `KILN_SCORE` in `$KILN_ARTIFACTS/solver.py`.
"""
    (inputs_dir / "AGENTS.md").write_text(agents_md, encoding="utf-8")

    eval_dev = inputs_dir / "eval_dev.py"
    eval_dev.write_text(EVAL_WORKER_PY, encoding="utf-8")
    eval_dev.chmod(eval_dev.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    dev_seeds_str = ",".join(str(s) for s in DEV_SEEDS)
    check_sh = f"""#!/usr/bin/env bash
set -euo pipefail
export NUMBA_CACHE_DIR="${{TMPDIR:-/tmp}}/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
exec "{VENV_PYTHON}" "$KILN_INPUTS/eval_dev.py" \\
  --algotune-root "{ALGOTUNE_ROOT}" \\
  --task-id "{task_id}" \\
  --n {n} \\
  --seeds "{dev_seeds_str}" \\
  --solver "$KILN_ARTIFACTS/solver.py" \\
  --repeats 3
"""
    chk = checks_dir / "01_bench.sh"
    chk.write_text(check_sh, encoding="utf-8")
    chk.chmod(chk.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def grade_heldout(task: dict[str, Any], solver_path: Path, timeout_s: int = 90) -> dict[str, Any]:
    """Grade promoted artifacts/solver.py once on unseen held-out test seeds."""
    if not solver_path.is_file():
        return {"valid": False, "error": "missing artifacts/solver.py", "speedup": 0.0, "ref_ms": 0.0, "sol_ms": 0.0}

    # Write temporary evaluator script outside sandbox
    eval_script = BENCH_DIR / "_algotune_eval_tmp.py"
    if not eval_script.is_file():
        eval_script.write_text(EVAL_WORKER_PY, encoding="utf-8")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMBA_CACHE_DIR"] = "/tmp/kiln_algotune_numba_cache"

    cmd = []
    if shutil.which("taskset"):
        cmd.extend(["taskset", "-c", "0"])
    cmd.extend([
        str(VENV_PYTHON),
        str(eval_script),
        "--algotune-root", str(ALGOTUNE_ROOT),
        "--task-id", task["id"],
        "--n", str(task["n"]),
        "--seeds", ",".join(str(s) for s in TEST_SEEDS),
        "--solver", str(solver_path),
        "--repeats", "3",
        "--json-out",
    ])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        out = proc.stdout.strip().splitlines()
        if out:
            return json.loads(out[-1])
        return {"valid": False, "error": f"grader rc={proc.returncode}: {proc.stderr[:300]}", "speedup": 0.0, "ref_ms": 0.0, "sol_ms": 0.0}
    except subprocess.TimeoutExpired:
        return {"valid": False, "error": f"held-out grader timeout ({timeout_s}s)", "speedup": 0.0, "ref_ms": 0.0, "sol_ms": 0.0}
    except Exception as e:
        return {"valid": False, "error": f"grader parse error: {e}", "speedup": 0.0, "ref_ms": 0.0, "sol_ms": 0.0}


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the block defining class Solver
        for b in reversed(blocks):
            if "class Solver" in b:
                return b.strip() + "\n"
        return blocks[-1].strip() + "\n"
    return text.strip() + "\n"


def run_single_shot(task: dict[str, Any], proj_dir: Path, base_url: str, model: str, max_wall_s: int) -> tuple[int, int, str]:
    """Pure single-shot LLM baseline (no bash, no profiling) on exact same model."""
    spec_text = (proj_dir / "inputs" / "spec.md").read_text(encoding="utf-8")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert high-performance scientific computing engineer. "
                    "Return ONLY a single complete Python code block implementing `class Solver` with `solve(self, problem, **kwargs)`. "
                    "You have numpy, scipy, numba, cython, networkx, scikit-learn available. Maximize steady-state speed while keeping exact correctness."
                ),
            },
            {"role": "user", "content": spec_text},
        ],
        "temperature": 0.6,
        "max_tokens": 32768,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=max_wall_s + 120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        comp_tok = int(usage.get("completion_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or 0)
        code = extract_python_code(content)
        (proj_dir / "artifacts" / "solver.py").write_text(code, encoding="utf-8")
        return comp_tok, tot_tok, ""
    except Exception as e:
        return 0, 0, f"single-shot API error: {e}"


def _lookup_secret(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    home = Path.home()
    for rel in [".kiln.env", ".config/secrets/env", ".env"]:
        p = home / rel
        if p.is_file():
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if s.startswith("export "):
                    s = s[7:].strip()
                if "=" in s:
                    k, v = s.split("=", 1)
                    if k.strip() == name:
                        v = v.strip().strip('"').strip("'").strip()
                        if v:
                            return v
    return ""


def run_claude_code(
    task: dict[str, Any],
    proj_dir: Path,
    base_url: str,
    model: str,
    max_wall_s: int,
    env: dict[str, str],
) -> tuple[int, int, float, str]:
    """Run stock `claude` CLI against an Anthropic-compatible endpoint (Fireworks or local Flare)."""
    anthropic_base = base_url.rstrip("/")
    if anthropic_base.endswith("/v1"):
        anthropic_base = anthropic_base[:-3]
    cc_env = env.copy()
    cc_env["ANTHROPIC_BASE_URL"] = anthropic_base
    if "fireworks.ai" in base_url:
        fw_key = _lookup_secret("FIREWORKS_API_KEY")
        cc_env["ANTHROPIC_AUTH_TOKEN"] = fw_key
        cc_env["ANTHROPIC_API_KEY"] = fw_key
    elif "openrouter.ai" in base_url:
        or_key = _lookup_secret("OPENROUTER_API_KEY")
        cc_env["ANTHROPIC_AUTH_TOKEN"] = or_key
        cc_env["ANTHROPIC_API_KEY"] = or_key
    else:
        cc_env["ANTHROPIC_API_KEY"] = "local"
    cc_env["ANTHROPIC_MODEL"] = model
    cc_env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
    cc_env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
    cc_env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model
    cc_env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    cc_env["KILN_INPUTS"] = str((proj_dir / "inputs").resolve())
    cc_env["KILN_WORK"] = str((proj_dir / "work").resolve())
    cc_env["KILN_ARTIFACTS"] = str((proj_dir / "artifacts").resolve())
    (proj_dir / "work").mkdir(parents=True, exist_ok=True)

    spec_text = (proj_dir / "inputs" / "spec.md").read_text(encoding="utf-8")
    agents_text = (proj_dir / "inputs" / "AGENTS.md").read_text(encoding="utf-8")
    prompt = (
        f"{spec_text}\n\n{agents_text}\n\n"
        f"Environment paths:\n"
        f"- KILN_INPUTS={cc_env['KILN_INPUTS']}\n"
        f"- KILN_WORK={cc_env['KILN_WORK']}\n"
        f"- KILN_ARTIFACTS={cc_env['KILN_ARTIFACTS']}\n"
        f"Write your fastest verified solution to {cc_env['KILN_ARTIFACTS']}/solver.py "
        f"(plus any compiled .so beside it) and verify with `bash {cc_env['KILN_INPUTS']}/checks/01_bench.sh`.\n"
    )
    cmd = [
        "claude",
        "--verbose",
        "--output-format", "stream-json",
        "--permission-mode", "bypassPermissions",
        "--print",
    ]
    comp_tok = 0
    tot_tok = 0
    dev_score = 0.0
    note = ""
    log_path = proj_dir / "claude.jsonl"
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            subprocess.run(
                cmd,
                input=prompt,
                stdout=lf,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=max_wall_s,
                cwd=str(proj_dir / "work"),
                env=cc_env,
            )
    except subprocess.TimeoutExpired:
        note = f"claude-code timeout ({max_wall_s}s)"
    except Exception as e:
        note = f"claude-code error: {e}"

    if log_path.is_file():
        raw_log = log_path.read_text(encoding="utf-8", errors="replace")
        # Track max(in_t, out_t) per message id so streaming updates never get dropped by early 0-token stubs!
        msg_usage: dict[str, tuple[int, int]] = {}
        anon_idx = 0
        res_comp = 0
        res_tot = 0
        for line in raw_log.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
                if ev.get("type") == "result":
                    u = ev.get("usage") or {}
                    in_t = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
                    out_t = int(u.get("output_tokens") or 0)
                    res_comp = max(res_comp, out_t)
                    res_tot = max(res_tot, in_t + out_t)
                elif ev.get("type") == "assistant":
                    msg = ev.get("message") or {}
                    mid = msg.get("id") or f"anon_{anon_idx}"
                    anon_idx += 1
                    u = msg.get("usage") or {}
                    if u:
                        out_t = int(u.get("output_tokens") or 0)
                        in_t = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
                        prev_in, prev_out = msg_usage.get(mid, (0, 0))
                        msg_usage[mid] = (max(prev_in, in_t), max(prev_out, out_t))
            except Exception:
                pass
        comp_tok = sum(v[1] for v in msg_usage.values())
        tot_tok = sum(v[0] + v[1] for v in msg_usage.values())
        if res_comp > 0:
            comp_tok = max(comp_tok, res_comp)
            tot_tok = max(tot_tok, res_tot)
        for m in re.finditer(r"KILN_SCORE:\s*([0-9]+(?:\.[0-9]+)?)", raw_log):
            dev_score = max(dev_score, float(m.group(1)))
    return comp_tok, tot_tok, dev_score, note


def run_claude_code_bok(
    task: dict[str, Any],
    proj_dir: Path,
    base_url: str,
    model: str,
    max_wall_s: int,
    k_trials: int,
    env: dict[str, str],
) -> tuple[int, int, float, str]:
    """Fair Best-of-K `claude-code` control: runs K independent trials with save-on-pass
    verification and promotes the highest dev-scoring verified trial to `proj_dir/artifacts`."""
    total_comp = 0
    total_tok = 0
    best_dev = 0.0
    best_art: Path | None = None
    notes: list[str] = []

    def _one_trial(t_idx: int) -> tuple[int, int, float, Path | None, str]:
        tdir = proj_dir / f"cc_trial_{t_idx:02d}"
        build_kiln_project(task, tdir)
        ct, tt, _, nt = run_claude_code(task, tdir, base_url, model, max_wall_s, env)
        # Verify trial's artifacts/solver.py cleanly via 01_bench.sh (strict dev score)
        score = 0.0
        art = tdir / "artifacts"
        if (art / "solver.py").is_file():
            cenv = env.copy()
            cenv["KILN_INPUTS"] = str((tdir / "inputs").resolve())
            cenv["KILN_WORK"] = str((tdir / "work").resolve())
            cenv["KILN_ARTIFACTS"] = str(art.resolve())
            try:
                p = subprocess.run(
                    ["bash", str(tdir / "inputs" / "checks" / "01_bench.sh")],
                    capture_output=True, text=True, timeout=60, env=cenv,
                )
                if p.returncode == 0:
                    ms = re.findall(r"KILN_SCORE:\s*([0-9]+(?:\.[0-9]+)?)", p.stdout + "\n" + p.stderr)
                    if ms:
                        score = float(ms[-1])
            except Exception:
                pass
        return ct, tt, score, (art if score > 0.0 else None), nt

    with ThreadPoolExecutor(max_workers=max(1, k_trials)) as pool:
        futs = [pool.submit(_one_trial, i + 1) for i in range(k_trials)]
        for f in as_completed(futs):
            ct, tt, sc, art, nt = f.result()
            total_comp += ct
            total_tok += tt
            if nt:
                notes.append(nt)
            if art is not None and sc > best_dev:
                best_dev = sc
                best_art = art

    if best_art is not None:
        dst = proj_dir / "artifacts"
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(best_art, dst)
    note = f"BoK(K={k_trials})" + (f" [{notes[0]}]" if notes and best_art is None else "")
    return total_comp, total_tok, best_dev, note


def run_one_task(
    task: dict[str, Any],
    out_root: Path,
    base_url: str,
    model: str,
    mode: str,
    sandbox: str,
    exec_slots: int,
    max_wall_s: int,
    evolve_ants: int,
    evolve_conc: int,
    search_roots: int = 8,
    reasoning_effort: str = "default",
    node_turns: int = 6,
    max_node_tokens: int = 0,
) -> dict[str, Any]:
    tid = task["id"]
    proj_dir = out_root / "tasks" / tid
    build_kiln_project(task, proj_dir)

    env = os.environ.copy()
    env["PATH"] = f"{VENV_PYTHON.parent}:{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"

    t0 = time.monotonic()
    comp_tok = 0
    tot_tok = 0
    dev_score = 0.0
    extra_note = ""

    if mode == "single":
        comp_tok, tot_tok, extra_note = run_single_shot(task, proj_dir, base_url, model, max_wall_s)
    elif mode == "claude-code":
        comp_tok, tot_tok, dev_score, extra_note = run_claude_code(task, proj_dir, base_url, model, max_wall_s, env)
    elif mode == "claude-code-bok":
        comp_tok, tot_tok, dev_score, extra_note = run_claude_code_bok(task, proj_dir, base_url, model, max_wall_s, evolve_conc, env)
    else:
        if mode == "iso":
            cmd = [
                "kiln", "run", str(proj_dir),
                "--sandbox", sandbox,
                "--base-url", base_url,
                "-m", model,
                "--rounds", "1",
                "-n", "1",
                "-j", "1",
                "--no-judge",
                "--exec-slots", str(exec_slots),
                "--max-epochs", "3",
                "--max-turns", "16",
                "--max-epoch-tokens", "24000",
                "--max-total-tokens", "450000",
                "--max-batch-tokens", "500000",
                "--max-wall-s", str(max_wall_s),
                "--cmd-timeout", "45",
                "--promote-best",
                "--json",
                "--quiet",
            ]
            hard_timeout = max_wall_s + 180
        elif mode == "ratchet":
            cmd = [
                "kiln", "run", str(proj_dir),
                "--sandbox", sandbox,
                "--base-url", base_url,
                "-m", model,
                "--rounds", "2",
                "-n", "3",
                "-j", "3",
                "--no-judge",
                "--exec-slots", str(exec_slots),
                "--max-epochs", "2",
                "--max-turns", "14",
                "--max-epoch-tokens", "24000",
                "--max-total-tokens", "450000",
                "--max-batch-tokens", "2000000",
                "--max-wall-s", str(max_wall_s),
                "--cmd-timeout", "45",
                "--promote-best",
                "--json",
                "--quiet",
            ]
            hard_timeout = (max_wall_s * 3) + 240
        elif mode == "evolve":
            cmd = [
                "kiln", "evo", str(proj_dir),
                "--sandbox", sandbox,
                "--base-url", base_url,
                "-m", model,
                "--moths", str(evolve_ants),
                "-j", str(evolve_conc),
                "--exec-slots", str(exec_slots),
                "--moth-turns", "16",
                "--seed-turns", "22",
                "--macro-every", str(max(3, evolve_conc)),
                "--niches", "opt",
                "--raiser-every", "0",
                "--anchor", "C/SIMD + Numba + algorithmic HPC specialist",
                "--max-epoch-tokens", "64000",
                "--max-batch-tokens", "15000000",
                "--max-wall-s", str(max_wall_s),
                "--cmd-timeout", "45",
                "--promote-best",
                "--json",
                "--quiet",
            ]
            hard_timeout = (max_wall_s * (math.ceil(evolve_ants / max(1, evolve_conc)) + 4)) + 600
        elif mode == "search":
            cmd = [
                "kiln", "search", str(proj_dir),
                "--sandbox", sandbox,
                "--base-url", base_url,
                "-m", model,
                "--budget", str(evolve_ants),
                "-j", str(evolve_conc),
                "--roots", str(search_roots),
                "--node-turns", str(node_turns),
                "--max-node-tokens", str(max_node_tokens),
                "--exec-slots", str(exec_slots),
                "--max-batch-tokens", "8000000",
                "--max-wall-s", str(max_wall_s),
                "--reasoning-effort", reasoning_effort,
                "--cmd-timeout", "55",
                "--promote-best",
                "--json",
                "--quiet",
            ]
            hard_timeout = max(max_wall_s + 360, 900)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=hard_timeout, env=env)
            if proc.returncode != 0 and not proc.stdout.strip():
                err_tail = (proc.stderr or "").strip()[-600:]
                extra_note = f"rc={proc.returncode}: {err_tail[:180]}"
                print(f"[{tid:24s}] STDERR (rc={proc.returncode}):\n{err_tail}", file=sys.stderr, flush=True)
            try:
                meta = json.loads(proc.stdout)
                tot_tok = int(meta.get("total_tokens") or 0)
                if mode in ("evolve", "search"):
                    dev_score = float(meta.get("best_score") or 0.0)
                    # All-inclusive completion tokens (moths/nodes + audit + helpers)
                    comp_tok = int(meta.get("total_completion_tokens") or 0)
                    if mode == "search":
                        extra_note = (
                            f"nodes={meta.get('nodes_evaluated', 0)} "
                            f"valid={meta.get('nodes_valid', 0)} "
                            f"dup={meta.get('duplicates_skipped', 0)} "
                            f"depth={meta.get('max_depth', 0)} "
                            f"roots={meta.get('roots_explored', 0)}"
                        )
                else:
                    for rd in (meta.get("rounds") or []):
                        for r in (rd.get("runs") or []):
                            if r.get("score"):
                                dev_score = max(dev_score, float(r["score"]))
            except Exception:
                pass
        except subprocess.TimeoutExpired:
            extra_note = f"outer timeout ({hard_timeout}s)"

        # Fallback sum across result.json files if meta did not populate total_completion_tokens
        if comp_tok == 0:
            for rf in (proj_dir / "runs").rglob("result.json"):
                try:
                    rd = json.loads(rf.read_text(encoding="utf-8"))
                    comp_tok += int(rd.get("completion_tokens") or 0)
                    if tot_tok == 0:
                        tot_tok += int(rd.get("total_tokens") or 0)
                except Exception:
                    pass

    wall_s = round(time.monotonic() - t0, 2)
    print(
        f"[{tid:24s}] agent done | dev={dev_score:5.2f}x | {wall_s:6.1f}s | comp={comp_tok:>7,}",
        file=sys.stderr,
        flush=True,
    )
    return {
        "task": task,
        "task_id": tid,
        "domain": task["domain"],
        "n": task["n"],
        "solver_path": str(proj_dir / "artifacts" / "solver.py"),
        "dev_speedup": round(dev_score, 4),
        "extra_note": extra_note,
        "wall_clock_s": wall_s,
        "completion_tokens": comp_tok,
        "total_tokens": tot_tok,
    }


def gmean(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return math.exp(sum(math.log(max(v, 1e-6)) for v in vals) / len(vals))


def main() -> int:
    ap = argparse.ArgumentParser(description="AlgoTune continuous-score benchmark for kiln on DS4.1 Flash")
    ap.add_argument("--mode", choices=["single", "iso", "ratchet", "evolve", "search", "claude-code", "claude-code-bok"], default="evolve")
    ap.add_argument("--sandbox", default="auto")
    ap.add_argument("--base-url", default="http://llm-hub:8000/v1")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--parallel-tasks", type=int, default=4)
    ap.add_argument("--exec-slots", type=int, default=4)
    ap.add_argument("--max-wall-s", type=int, default=180)
    ap.add_argument("--evolve-ants", type=int, default=12)
    ap.add_argument("--evolve-conc", type=int, default=4)
    ap.add_argument("--search-roots", type=int, default=8)
    ap.add_argument("--reasoning-effort", default="default")
    ap.add_argument("--node-turns", type=int, default=6)
    ap.add_argument("--max-node-tokens", type=int, default=0)
    ap.add_argument("--suite", choices=["core12", "unseen4", "unseen8", "bench12"], default="core12")
    ap.add_argument("--ids", help="Optional comma-separated subset of task IDs")
    ap.add_argument("--out-dir", default=str(BENCH_DIR / "runs"))
    args = ap.parse_args()

    if not ALGOTUNE_ROOT.is_dir():
        print(f"Missing AlgoTune repo at {ALGOTUNE_ROOT}", file=sys.stderr)
        return 1
    if not VENV_PYTHON.is_file():
        print(f"Missing venv python at {VENV_PYTHON}", file=sys.stderr)
        return 1

    wanted = set(x.strip() for x in args.ids.split(",") if x.strip()) if args.ids else None
    pool_tasks = (
        BENCH12
        if args.suite == "bench12"
        else (UNSEEN8 if args.suite == "unseen8" else (UNSEEN4 if args.suite == "unseen4" else ALGOCORE12))
    )
    tasks = [t for t in pool_tasks if not wanted or t["id"] in wanted]
    if not tasks:
        print("No matching AlgoTune tasks!", file=sys.stderr)
        return 1

    run_id = f"algotune-{args.mode}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_root = Path(args.out_dir) / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    # Ensure standalone host evaluator exists
    (BENCH_DIR / "_algotune_eval_tmp.py").write_text(EVAL_WORKER_PY, encoding="utf-8")

    print(
        f"Starting {run_id}: {len(tasks)} tasks | mode={args.mode} | parallel={args.parallel_tasks} | "
        f"model={args.model} @ {args.base_url}",
        file=sys.stderr,
        flush=True,
    )

    t0 = time.monotonic()
    raw_runs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.parallel_tasks, len(tasks)))) as pool:
        futs = [
            pool.submit(
                run_one_task,
                t,
                out_root,
                args.base_url,
                args.model,
                args.mode,
                args.sandbox,
                args.exec_slots,
                args.max_wall_s,
                args.evolve_ants,
                args.evolve_conc,
                args.search_roots,
                args.reasoning_effort,
                args.node_turns,
                args.max_node_tokens,
            )
            for t in tasks
        ]
        for fut in as_completed(futs):
            raw_runs.append(fut.result())

    suite_wall_s = round(time.monotonic() - t0, 2)
    raw_runs.sort(key=lambda r: r["task_id"])

    # Phase 2: Sequential held-out grading on a quiet CPU for clean, uncontended timing!
    print("\nGrading held-out test seeds sequentially on quiet CPU...", file=sys.stderr, flush=True)
    results: list[dict[str, Any]] = []
    for rr in raw_runs:
        grade = grade_heldout(rr["task"], Path(rr["solver_path"]))
        valid = bool(grade.get("valid"))
        test_speedup = float(grade.get("speedup") or 0.0) if valid else 0.0
        algotune_speedup = max(1.0, test_speedup) if valid else 1.0
        err = grade.get("error") or rr["extra_note"]
        status = (
            f"PASS {test_speedup:6.2f}x (ref={grade.get('ref_ms',0):.1f}ms -> sol={grade.get('sol_ms',0):.1f}ms)"
            if valid
            else f"FAIL ({err[:65]})"
        )
        print(
            f"[GRADE {rr['task_id']:24s}] {status} | dev={rr['dev_speedup']:5.2f}x",
            file=sys.stderr,
            flush=True,
        )
        results.append(
            {
                "task_id": rr["task_id"],
                "domain": rr["domain"],
                "n": rr["n"],
                "valid": valid,
                "test_speedup": round(test_speedup, 4),
                "algotune_speedup": round(algotune_speedup, 4),
                "dev_speedup": rr["dev_speedup"],
                "ref_ms": float(grade.get("ref_ms") or 0.0),
                "sol_ms": float(grade.get("sol_ms") or 0.0),
                "error": err,
                "wall_clock_s": rr["wall_clock_s"],
                "completion_tokens": rr["completion_tokens"],
                "total_tokens": rr["total_tokens"],
            }
        )

    valid_res = [r for r in results if r["valid"]]
    gm_all = round(gmean([r["algotune_speedup"] for r in results]), 3)
    gm_valid = round(gmean([r["test_speedup"] for r in valid_res]), 3) if valid_res else 0.0
    max_sp = round(max((r["test_speedup"] for r in valid_res), default=0.0), 3)
    tot_comp = sum(r["completion_tokens"] for r in results)
    tot_tok = sum(r["total_tokens"] for r in results)

    summary = {
        "run_id": run_id,
        "mode": args.mode,
        "model": args.model,
        "base_url": args.base_url,
        "tasks_total": len(results),
        "tasks_valid": len(valid_res),
        "valid_rate": round(len(valid_res) / len(results), 4),
        "algotune_gmean_speedup_all": gm_all,
        "gmean_speedup_valid_only": gm_valid,
        "max_speedup": max_sp,
        "suite_wall_clock_s": suite_wall_s,
        "total_completion_tokens": tot_comp,
        "mean_completion_tokens_per_task": round(tot_comp / len(results), 1),
        "total_tokens": tot_tok,
        "results": results,
    }
    (out_root / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        f"# AlgoTune Mini-Suite (`{args.mode}`) — `{args.model}`",
        "",
        f"- **Valid:** **{len(valid_res)}/{len(results)}** ({summary['valid_rate']*100:.1f}%)",
        f"- **AlgoTune Geometric Mean Speedup (All, floor=1.0x):** **{gm_all:.3f}x**",
        f"- **Geometric Mean Speedup (Valid only):** **{gm_valid:.3f}x** (max: **{max_sp:.2f}x**)",
        f"- **Suite wall clock:** `{suite_wall_s}s` | **Mean comp tokens / task:** `{summary['mean_completion_tokens_per_task']:,}`",
        "",
        "| Task | Domain | Valid | Ref ms | Sol ms | Held-Out Speedup | Dev Score | Wall s | Comp Tok | Note |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        sp_s = f"**{r['test_speedup']:.2f}x**" if r["valid"] else "FAIL"
        md.append(
            f"| `{r['task_id']}` | {r['domain']} | {'YES' if r['valid'] else 'NO'} | "
            f"{r['ref_ms']:.2f} | {r['sol_ms']:.2f} | {sp_s} | {r['dev_speedup']:.2f}x | "
            f"{r['wall_clock_s']} | {r['completion_tokens']:,} | {r['error'][:45]} |"
        )
    (out_root / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md))
    print(f"\nSaved: {out_root / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
