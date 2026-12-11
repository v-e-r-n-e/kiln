#!/usr/bin/env bash
set -euo pipefail

export PATH="/mnt/models/kiln-bench/target/release:/mnt/models/kiln-bench/node/bin:${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"
export CARGO_TARGET_DIR="/mnt/models/kiln-bench/target"
export CARGO_HOME="/mnt/models/kiln-bench/cargo-home"
chmod 600 "${HOME}/.kiln.env" 2>/dev/null || true
PY="/mnt/models/kiln-bench/kiln/bench/.venv/bin/python"
KILN_DIR="/mnt/models/kiln-bench/kiln"

cmd="${1:-all}"
shift || true

run_general_bok() {
  echo "=== [STAGE 1] general_bench claude-code-bok (K=3) ==="
  cd "$KILN_DIR"
  "$PY" bench/general_bench.py \
    --mode claude-code-bok \
    --base-url http://127.0.0.1:8000/v1 \
    --model DeepSeek-V4.1-Flash \
    --parallel-tasks 3 \
    --max-wall-s 600 \
    --evolve-conc 3 \
    --out-dir /mnt/models/kiln-bench/general-shootout-bok
}

run_py_sql_kiln() {
  echo "=== [STAGE 1b] py-mini-sql kiln evolve (v0.7.2, fixed dev check) ==="
  cd "$KILN_DIR"
  "$PY" bench/general_bench.py \
    --mode evolve \
    --sandbox local \
    --base-url http://127.0.0.1:8000/v1 \
    --model DeepSeek-V4.1-Flash \
    --parallel-tasks 1 \
    --exec-slots 4 \
    --max-wall-s 270 \
    --evolve-ants 14 \
    --evolve-conc 3 \
    --ids py-mini-sql \
    --out-dir /mnt/models/kiln-bench/general-shootout-v072-fixed
}

run_unseen8_bok() {
  echo "=== [STAGE 2] algotune UNSEEN8 claude-code-bok (K=3) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode claude-code-bok \
    --suite unseen8 \
    --base-url http://127.0.0.1:8000/v1 \
    --model DeepSeek-V4.1-Flash \
    --parallel-tasks 2 \
    --max-wall-s 600 \
    --evolve-conc 3 \
    --out-dir /mnt/models/kiln-bench/algotune-unseen8-bok
}

run_unseen8_kiln() {
  local tag="${1:-v072}"
  shift || true
  echo "=== [STAGE 3] algotune UNSEEN8 kiln evolve ($tag) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode evolve \
    --suite unseen8 \
    --sandbox local \
    --base-url http://127.0.0.1:8000/v1 \
    --model DeepSeek-V4.1-Flash \
    --parallel-tasks 2 \
    --exec-slots 4 \
    --max-wall-s 270 \
    --evolve-ants 14 \
    --evolve-conc 3 \
    --out-dir "/mnt/models/kiln-bench/algotune-unseen8-${tag}" \
    "$@"
}

run_build() {
  echo "=== Building kiln release binary ==="
  cd "$KILN_DIR"
  cargo build --release
  /mnt/models/kiln-bench/target/release/kiln --version
}

run_fw_models() {
  /mnt/models/kiln-bench/target/release/kiln models \
    --base-url https://api.fireworks.ai/inference/v1 \
    --filter deepseek
}

run_fw_general() {
  local model="${1:-accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast}"
  local tag="${2:-v080-fw}"
  echo "=== [FIREWORKS] general_bench ALL 3 CONCURRENT ($tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/general_bench.py \
    --mode evolve \
    --sandbox local \
    --base-url https://api.fireworks.ai/inference/v1 \
    --model "$model" \
    --parallel-tasks 3 \
    --exec-slots 12 \
    --max-wall-s 240 \
    --evolve-ants 16 \
    --evolve-conc 4 \
    --out-dir "/mnt/models/kiln-bench/general-shootout-${tag}"
}

run_fw_unseen8() {
  local model="${1:-accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast}"
  local tag="${2:-v080-fw-ultra}"
  echo "=== [FIREWORKS] algotune UNSEEN8 ALL 8 CONCURRENT ($tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode evolve \
    --suite unseen8 \
    --sandbox local \
    --base-url https://api.fireworks.ai/inference/v1 \
    --model "$model" \
    --parallel-tasks 8 \
    --exec-slots 24 \
    --max-wall-s 240 \
    --evolve-ants 14 \
    --evolve-conc 4 \
    --out-dir "/mnt/models/kiln-bench/algotune-unseen8-${tag}"
}

run_fw_bench12_cc() {
  local model="${1:-accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast}"
  local tag="${2:-bench12-cc-fw-ultra}"
  echo "=== [FIREWORKS] BENCH12 stock claude-code (12 concurrent | $tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode claude-code \
    --suite bench12 \
    --base-url https://api.fireworks.ai/inference/v1 \
    --model "$model" \
    --parallel-tasks 12 \
    --max-wall-s 600 \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_fw_bench12_evo() {
  local model="${1:-accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast}"
  local tag="${2:-bench12-evo-v090-fw-ultra}"
  local moths="${3:-12}"
  echo "=== [FIREWORKS] BENCH12 kiln evo v0.9.0 (12 concurrent, ${moths} moths | $tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode evolve \
    --suite bench12 \
    --sandbox local \
    --base-url https://api.fireworks.ai/inference/v1 \
    --model "$model" \
    --parallel-tasks 12 \
    --exec-slots 32 \
    --max-wall-s 240 \
    --evolve-ants "$moths" \
    --evolve-conc 4 \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_fw_smoke_search() {
  local model="${1:-accounts/fireworks/models/deepseek-v4p1-flash-1017}"
  local tag="${2:-smoke-search-v10-fw-std}"
  local budget="${3:-40}"
  echo "=== [FIREWORKS] SMOKE kiln search v1.0 (kmeans,pde_heat1d | budget=${budget} | $tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode search \
    --suite bench12 \
    --ids kmeans,pde_heat1d \
    --sandbox local \
    --base-url https://api.fireworks.ai/inference/v1 \
    --model "$model" \
    --parallel-tasks 2 \
    --exec-slots 12 \
    --evolve-ants "$budget" \
    --evolve-conc 6 \
    --search-roots 6 \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_fw_bench12_search() {
  local model="${1:-accounts/fireworks/models/deepseek-v4p1-flash-1017}"
  local tag="${2:-bench12-search-v10-fw-std}"
  local budget="${3:-60}"
  echo "=== [FIREWORKS] BENCH12 kiln search v1.0 (6 concurrent tasks, budget=${budget}, j=6, roots=8 | $tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode search \
    --suite bench12 \
    --sandbox local \
    --base-url https://api.fireworks.ai/inference/v1 \
    --model "$model" \
    --parallel-tasks 6 \
    --exec-slots 24 \
    --evolve-ants "$budget" \
    --evolve-conc 6 \
    --search-roots 8 \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_or_models() {
  /mnt/models/kiln-bench/target/release/kiln models \
    --base-url https://openrouter.ai/api/v1 \
    --filter deepseek
}

run_or_smoke_search() {
  local model="${1:-deepseek/deepseek-v4.1-flash-1017:nitro}"
  local tag="${2:-smoke-search-v10-or}"
  local budget="${3:-40}"
  echo "=== [OPENROUTER] SMOKE kiln search v1.0 (kmeans,pde_heat1d | budget=${budget} | $tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode search \
    --suite bench12 \
    --ids kmeans,pde_heat1d \
    --sandbox local \
    --base-url https://openrouter.ai/api/v1 \
    --model "$model" \
    --parallel-tasks 2 \
    --exec-slots 12 \
    --evolve-ants "$budget" \
    --evolve-conc 6 \
    --search-roots 6 \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_or_bench12_search() {
  local model="${1:-deepseek/deepseek-v4.1-flash-1017:nitro}"
  local tag="${2:-bench12-search-v10-or}"
  local budget="${3:-40}"
  echo "=== [OPENROUTER] BENCH12 kiln search v1.0 (2 concurrent tasks, budget=${budget}, j=4, roots=6 | $tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode search \
    --suite bench12 \
    --sandbox local \
    --base-url https://openrouter.ai/api/v1 \
    --model "$model" \
    --parallel-tasks 2 \
    --exec-slots 12 \
    --evolve-ants "$budget" \
    --evolve-conc 4 \
    --search-roots 6 \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_local_models() {
  /mnt/models/kiln-bench/target/release/kiln models \
    --base-url http://127.0.0.1:8000/v1
}

run_local_bench12_search() {
  local model="${1:-DeepSeek-V4.1-Flash}"
  local tag="${2:-bench12-search-v10-local}"
  local budget="${3:-50}"
  local wall_s="${4:-480}"
  local effort="${5:-none}"
  echo "=== [LOCAL llm-hub] BENCH12 kiln search v1.0 (2 concurrent tasks, budget=${budget}, j=3, roots=8, wall=${wall_s}s, effort=${effort} | $tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode search \
    --suite bench12 \
    --sandbox local \
    --base-url http://127.0.0.1:8000/v1 \
    --model "$model" \
    --parallel-tasks 2 \
    --exec-slots 12 \
    --max-wall-s "$wall_s" \
    --evolve-ants "$budget" \
    --evolve-conc 3 \
    --search-roots 8 \
    --reasoning-effort "$effort" \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_dump_bench12_stats() {
  "$PY" - << 'PYEOF'
import json, pathlib, re

def estimate_cc_tokens(task_dir):
    lf = task_dir / "claude.jsonl"
    if not lf.is_file():
        return 0, 0
    raw = lf.read_text(encoding="utf-8", errors="replace")
    out_chars = 0
    in_chars = 0
    for line in raw.splitlines():
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
            if ev.get("type") == "assistant":
                msg = ev.get("message") or {}
                for blk in msg.get("content") or []:
                    if isinstance(blk, dict):
                        out_chars += len(str(blk.get("text") or ""))
                        out_chars += len(str(blk.get("thinking") or ""))
                        out_chars += len(json.dumps(blk.get("input") or ""))
            elif ev.get("type") == "user":
                in_chars += len(line)
        except Exception:
            pass
    # Empirical ratio calibrated from count_connected_components (77,811 exact comp tok)
    return max(1, out_chars // 4), max(1, (out_chars + in_chars) // 4)

def load_suite(root_glob):
    roots = sorted(pathlib.Path("/mnt/models/kiln-bench").glob(root_glob))
    if not roots:
        return None
    r = roots[-1]
    res = json.loads((r / "results.json").read_text())
    for item in res["results"]:
        tid = item["task_id"]
        tdir = r / "tasks" / tid
        if res["mode"] == "claude-code":
            item["agents_spawned"] = 1
            if item["completion_tokens"] < 500:
                ec, et = estimate_cc_tokens(tdir)
                item["est_completion_tokens"] = ec
                item["est_total_tokens"] = et
            else:
                item["est_completion_tokens"] = item["completion_tokens"]
                item["est_total_tokens"] = item["total_tokens"]
        elif res["mode"] == "claude-code-bok":
            item["agents_spawned"] = 3
            item["est_completion_tokens"] = item["completion_tokens"]
            item["est_total_tokens"] = item["total_tokens"]
        else:
            evos = sorted((tdir / "runs").glob("evo-*"))
            agents = 0
            if evos:
                evo = evos[-1]
                moths = len(list(evo.glob("moth-*"))) + len(list(evo.glob("ant-*")))
                profs = len(list(evo.glob("macro-profiler-*")))
                sci = 1 if (evo / "paradigm-breeder").exists() else 0
                agents = moths + profs + sci
            item["agents_spawned"] = agents
            item["est_completion_tokens"] = item["completion_tokens"]
            item["est_total_tokens"] = item["total_tokens"]
    return res

out = {
    "cc_std": load_suite("bench12-cc-fw-std/algotune-*"),
    "evo_v090_std": load_suite("bench12-evo-v090-fw-std/algotune-*"),
    "evo_v080_ultra": load_suite("algotune-unseen8-v080-fw-ultra/algotune-*"),
    "bok_local": load_suite("algotune-unseen8-bok/algotune-*"),
    "evo_v072_local": load_suite("algotune-unseen8-v072/algotune-*"),
}
has_mpl = False
try:
    import matplotlib
    has_mpl = True
except Exception:
    pass
out["has_matplotlib"] = has_mpl
p = pathlib.Path("/mnt/models/kiln-bench/bench12_combined.json")
p.write_text(json.dumps(out, indent=2))
print("WROTE", p, "has_matplotlib=", has_mpl)
for k in ["cc_std", "evo_v090_std"]:
    if out[k]:
        rs = out[k]["results"]
        print(k, "tasks=", len(rs), "valid=", out[k]["tasks_valid"], "gm_all=", out[k]["algotune_gmean_speedup_all"],
              "wall=", out[k]["suite_wall_clock_s"],
              "sum_est_comp=", sum(r["est_completion_tokens"] for r in rs),
              "sum_agents=", sum(r["agents_spawned"] for r in rs))
PYEOF
}

run_kill_bench() {
  pkill -f "bench/algotune_bench.py" || true
  pkill -f "target/release/kiln" || true
  pkill -f "claude --verbose" || true
  sleep 1
  echo "Stopped prior benchmark runs."
}

run_inspect() {
  local dir="${1:-/mnt/models/kiln-bench/general-shootout-v072}"
  "$PY" - "$dir" << 'PYEOF'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
if not root.exists():
    print("Missing:", root)
    sys.exit(0)
runs = sorted([p for p in root.iterdir() if p.is_dir()]) if not (root / "results.json").exists() else [root]
for r in runs[-3:]:
    print("===", r, "===")
    rp = r / "report.md"
    if rp.exists():
        print(rp.read_text())
    for tdir in sorted((r / "tasks").glob("*")) if (r / "tasks").exists() else []:
        evos = (sorted((tdir / "runs").glob("evo-*")) + sorted((tdir / "runs").glob("search-*"))) if (tdir / "runs").exists() else []
        for evo in evos[-1:]:
            ev = evo / "summary.json"
            if ev.exists():
                d = json.loads(ev.read_text())
                print(f"-- {tdir.name} ({evo.name}) summary --")
                print("  best_score:", d.get("best_score"), "best_node:", d.get("best_node_id") or d.get("best_ant"),
                      "nodes:", d.get("nodes_evaluated"), "valid:", d.get("nodes_valid"),
                      "dup:", d.get("duplicates_skipped"), "audit_rej:", d.get("spec_audit_rejected"),
                      "audit_err:", d.get("audit_errors"),
                      "comp_tok:", d.get("total_completion_tokens"), "dur_s:", d.get("duration_s") or d.get("wall_clock_s"))
                if d.get("bandit"):
                    print("  bandit:", json.dumps(d.get("bandit")))
                for n in (d.get("top_nodes") or [])[:5]:
                    print("   top:", json.dumps({k: n.get(k) for k in ("id","move_kind","depth","score","bytes","completion_tokens","thesis")}))
                for sp in d.get("species") or []:
                    print("   species:", json.dumps(sp)[:220])
                for a in d.get("archive") or d.get("ants") or []:
                    print("   entry:", json.dumps(a)[:220])
                for ad in sorted(evo.glob("ant-*")) + sorted(evo.glob("seed-*")):
                    rf = ad / "result.json"
                    if rf.exists():
                        rd = json.loads(rf.read_text())
                        print(f"   dir {ad.name}: ok={rd.get('passed')} sc={rd.get('score')} tok={rd.get('completion_tokens')} wall={rd.get('wall_clock_s')}")
            else:
                entries = sorted(p.name for p in evo.iterdir())
                print(f"-- {tdir.name} ({evo.name}) live ({len(entries)} entries): {entries[-15:]}")
                for ad in sorted(evo.glob("ant-*")) + sorted(evo.glob("seed-*")):
                    rf = ad / "result.json"
                    if rf.exists():
                        rd = json.loads(rf.read_text())
                        print(f"   {ad.name}: status={rd.get('status')} score={rd.get('score')} tok={rd.get('completion_tokens')} wall={rd.get('wall_clock_s')}")
                    else:
                        print(f"   {ad.name}: RUNNING")
PYEOF
}

run_cat_py() {
  local dir="${1}"
  "$PY" - "$dir" << 'PYEOF'
import pathlib, sys
d = pathlib.Path(sys.argv[1])
for p in sorted(d.rglob("*.py")):
    print(f"===== {p.relative_to(d)} ({p.stat().st_size}B) =====")
    print(p.read_text(errors="replace")[:4000])
PYEOF
}

run_cat_diags() {
  local dir="${1}"
  "$PY" - "$dir" << 'PYEOF'
import pathlib, sys
d = pathlib.Path(sys.argv[1])
for p in sorted(d.glob("node-*/diag.txt"))[:8]:
    print(f"===== {p.parent.name}/diag.txt =====")
    print(p.read_text(errors="replace")[:900])
PYEOF
}

run_gpu_stats() {
  echo "=== GPU TEMPS / FAN / CLOCKS / THROTTLE ==="
  nvidia-smi --query-gpu=index,temperature.gpu,fan.speed,power.draw,power.limit,clocks.gr,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown --format=csv 2>/dev/null || nvidia-smi --query-gpu=index,temperature.gpu,fan.speed,power.draw,power.limit,clocks.gr --format=csv 2>/dev/null || echo "nvidia-smi unavailable"
  nvidia-smi -q -d TEMPERATURE 2>/dev/null | grep -E 'GPU 0000|GPU Current Temp|GPU T.Limit|GPU Shutdown|GPU Slowdown|GPU Max Operating' | head -n 30 || true
}

run_flare_tps() {
  "$PY" - << 'PYEOF'
import time, urllib.request, re
def grab():
    txt = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=3).read().decode("utf-8", "replace")
    vals = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r'^([a-zA-Z0-9_:]+(?:\{[^}]*\})?)\s+([0-9eE.+\-]+)', line)
        if m:
            k, v = m.group(1), float(m.group(2))
            if any(w in k for w in ("token", "gen", "decode", "prefill", "req", "batch", "active", "running")):
                vals[k] = v
    return vals
a = grab()
t0 = time.monotonic()
time.sleep(5.0)
b = grab()
dt = time.monotonic() - t0
print(f"=== Flare /metrics delta over {dt:.2f}s ===")
for k in sorted(b):
    da = b[k] - a.get(k, 0.0)
    if da != 0.0 or any(w in k for w in ("running", "active", "waiting", "batch")):
        if da != 0.0:
            print(f"  {k}: +{da:.1f} ({da/dt:.1f}/s) [total={b[k]:.0f}]")
        else:
            print(f"  {k}: {b[k]:.1f}")
PYEOF
}

run_cap_gpus_250w() {
  if ! sudo -n true 2>/dev/null; then
    echo "NEEDS_SUDO_PASSWORD"
    exit 0
  fi
  sudo -n nvidia-smi -pm 1
  sudo -n nvidia-smi -pl 250
  sudo -n tee /etc/systemd/system/nvidia-power-limit.service >/dev/null << 'UNIT'
[Unit]
Description=Set NVIDIA GPU persistence mode and 250W power limit
After=multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -pl 250

[Install]
WantedBy=multi-user.target
UNIT
  sudo -n systemctl daemon-reload
  sudo -n systemctl enable nvidia-power-limit.service
  sleep 5
  nvidia-smi --query-gpu=index,temperature.gpu,fan.speed,power.draw,power.limit,clocks.gr --format=csv
}

run_flare_probe() {
  "$PY" - << 'PYEOF'
import json, urllib.request
url = "http://127.0.0.1:8000/v1/chat/completions"
for label, extra in [
    ("default", {}),
    ("reasoning_effort=low", {"reasoning_effort": "low"}),
    ("chat_template_kwargs.thinking=false", {"chat_template_kwargs": {"thinking": False}}),
    ("enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}),
]:
    payload = {
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": "Write a 3-line Python function `def add(a, b):` returning a+b. No explanation."}],
        "max_tokens": 512,
        **extra,
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
        msg = resp["choices"][0]["message"]
        u = resp.get("usage", {})
        print(f"[{label}] comp={u.get('completion_tokens')} rc={len(msg.get('reasoning_content') or msg.get('reasoning') or '')} content={repr((msg.get('content') or '')[:120])}")
    except Exception as e:
        print(f"[{label}] ERR: {e}")
PYEOF
}

run_local_bench12_search_v11() {
  local model="${1:-DeepSeek-V4.1-Flash}"
  local tag="${2:-bench12-search-v11-local}"
  local budget="${3:-14}"
  local wall_s="${4:-540}"
  local turns="${5:-6}"
  echo "=== [LOCAL llm-hub] BENCH12 kiln search v1.1 HYBRID (2 concurrent tasks, budget=${budget}, j=2, roots=5, node_turns=${turns}, wall=${wall_s}s | $tag | $model) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode search \
    --suite bench12 \
    --sandbox local \
    --base-url http://127.0.0.1:8000/v1 \
    --model "$model" \
    --parallel-tasks 2 \
    --exec-slots 12 \
    --max-wall-s "$wall_s" \
    --evolve-ants "$budget" \
    --evolve-conc 2 \
    --search-roots 5 \
    --node-turns "$turns" \
    --max-node-tokens 0 \
    --reasoning-effort default \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_local_bench4_v11_fill() {
  local model="${1:-DeepSeek-V4.1-Flash}"
  local tag="${2:-bench12-search-v11-local-fill4}"
  local budget="${3:-14}"
  local wall_s="${4:-540}"
  local turns="${5:-6}"
  echo "=== [LOCAL llm-hub] FILL-4 kiln search v1.1 HYBRID (pagerank,kmeans,matrix_exponential,pde_heat1d | budget=${budget}, j=2, roots=5, node_turns=${turns}, wall=${wall_s}s) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode search \
    --suite bench12 \
    --ids pagerank,kmeans,matrix_exponential,pde_heat1d \
    --sandbox local \
    --base-url http://127.0.0.1:8000/v1 \
    --model "$model" \
    --parallel-tasks 2 \
    --exec-slots 12 \
    --max-wall-s "$wall_s" \
    --evolve-ants "$budget" \
    --evolve-conc 2 \
    --search-roots 5 \
    --node-turns "$turns" \
    --max-node-tokens 0 \
    --reasoning-effort default \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

run_local_bench4_v11_deep10() {
  local model="${1:-DeepSeek-V4.1-Flash}"
  local tag="${2:-bench4-search-v11-deep10-local}"
  local budget="${3:-10}"
  local wall_s="${4:-600}"
  local turns="${5:-10}"
  echo "=== [LOCAL llm-hub] DEEP-10 kiln search v1.1 (kmeans,ode_lorenz96_nonchaotic,fft_convolution,polynomial_real | budget=${budget}, j=2, roots=4, node_turns=${turns}, wall=${wall_s}s) ==="
  cd "$KILN_DIR"
  "$PY" bench/algotune_bench.py \
    --mode search \
    --suite bench12 \
    --ids kmeans,ode_lorenz96_nonchaotic,fft_convolution,polynomial_real \
    --sandbox local \
    --base-url http://127.0.0.1:8000/v1 \
    --model "$model" \
    --parallel-tasks 2 \
    --exec-slots 12 \
    --max-wall-s "$wall_s" \
    --evolve-ants "$budget" \
    --evolve-conc 2 \
    --search-roots 4 \
    --node-turns "$turns" \
    --max-node-tokens 0 \
    --reasoning-effort default \
    --out-dir "/mnt/models/kiln-bench/${tag}"
}

case "$cmd" in
  general_bok) run_general_bok ;;
  py_sql_kiln) run_py_sql_kiln ;;
  unseen8_bok) run_unseen8_bok ;;
  unseen8_kiln) run_unseen8_kiln "$@" ;;
  fw_models) run_fw_models ;;
  fw_general) run_fw_general "$@" ;;
  fw_unseen8) run_fw_unseen8 "$@" ;;
  fw_bench12_cc) run_fw_bench12_cc "$@" ;;
  fw_bench12_evo) run_fw_bench12_evo "$@" ;;
  fw_smoke_search) run_fw_smoke_search "$@" ;;
  fw_bench12_search) run_fw_bench12_search "$@" ;;
  or_models) run_or_models ;;
  or_smoke_search) run_or_smoke_search "$@" ;;
  or_bench12_search) run_or_bench12_search "$@" ;;
  local_models) run_local_models ;;
  local_bench12_search) run_local_bench12_search "$@" ;;
  local_bench12_search_v11) run_local_bench12_search_v11 "$@" ;;
  local_bench4_v11_fill) run_local_bench4_v11_fill "$@" ;;
  local_bench4_v11_deep10) run_local_bench4_v11_deep10 "$@" ;;
  dump_bench12_stats) run_dump_bench12_stats ;;
  kill_bench) run_kill_bench ;;
  build) run_build ;;
  inspect) run_inspect "$@" ;;
  cat_py) run_cat_py "$@" ;;
  cat_diags) run_cat_diags "$@" ;;
  gpu_stats) run_gpu_stats ;;
  flare_tps) run_flare_tps ;;
  cap_gpus_250w) run_cap_gpus_250w ;;
  flare_probe) run_flare_probe ;;
  all)
    run_general_bok
    run_py_sql_kiln
    run_unseen8_bok
    run_unseen8_kiln v072
    ;;
  *)
    echo "Unknown command: $cmd" >&2
    exit 2
    ;;
esac
