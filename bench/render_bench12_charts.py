#!/usr/bin/env python3
"""Generate clean, publication-grade SVG benchmark comparison charts (zero dependencies)."""
import json
import math
from pathlib import Path

ROOT = Path("/Users/elliot/Dropbox/wiki/tools/kiln/bench/runs")
DATA = json.loads((ROOT / "bench12_combined.json").read_text())
OUT_DIRS = [
    ROOT / "charts",
    Path("/Users/elliot/.gemini/antigravity-cli/brain/ee47d8e3-c642-4837-bdb0-dfaeb4853c56"),
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

BG = "#0f172a"
PANEL = "#1e293b"
GRID = "#334155"
TEXT = "#f8fafc"
MUTED = "#94a3b8"
CC_COLOR = "#38bdf8"      # sky blue - stock claude-code
BOK_COLOR = "#818cf8"     # indigo - claude-code-bok
EVO9_COLOR = "#f59e0b"    # amber - kiln evo v0.9 lean (Standard)
EVO8_COLOR = "#10b981"    # emerald - kiln v0.8 deep (Ultra-Fast)
FAIL_COLOR = "#ef4444"    # red


def save(name: str, svg: str) -> None:
    for d in OUT_DIRS:
        (d / name).write_text(svg, encoding="utf-8")


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def gmean(vals):
    return math.exp(sum(math.log(max(v, 1e-6)) for v in vals) / len(vals))


def render_bench12_speedups():
    cc_map = {r["task_id"]: r for r in DATA["cc_std"]["results"]}
    e9_map = {r["task_id"]: r for r in DATA["evo_v090_std"]["results"]}
    e8_map = {r["task_id"]: r for r in DATA["evo_v080_ultra"]["results"] if r["task_id"] != "voronoi_diagram"}

    tasks = sorted(
        e9_map.keys(),
        key=lambda t: max(
            e9_map[t]["test_speedup"],
            cc_map[t]["test_speedup"],
            e8_map.get(t, {}).get("test_speedup", 0.0),
        ),
        reverse=True,
    )

    W, H = 1040, 740
    left, right, top, bottom = 235, 975, 115, 675
    plot_w = right - left
    row_h = (bottom - top) / len(tasks)
    max_log = math.log10(1000.0)

    def x_pos(val: float) -> float:
        if val <= 1.0:
            return left
        return left + min(1.0, math.log10(val) / max_log) * plot_w

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}" rx="12"/>',
        f'<text x="32" y="42" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="22" font-weight="700">BENCH12 (12 Audited Tasks, 8 Domains) — Held-Out Speedup (Log Scale)</text>',
        f'<text x="32" y="66" fill="{MUTED}" font-family="Inter,system-ui,sans-serif" font-size="13">Same DeepSeek-V4.1-Flash-1017 weights on Fireworks AI | Stock claude-code (10/12 valid) vs kiln evo v0.9 Lean (12/12) vs kiln v0.8 Deep (7 shared)</text>',
        # Legend
        f'<rect x="32" y="80" width="14" height="12" rx="2" fill="{CC_COLOR}"/>',
        f'<text x="52" y="91" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="12">Stock claude-code (Std, 600s, 1 agent) — 10/12 valid, 25.5x geo-mean</text>',
        f'<rect x="445" y="80" width="14" height="12" rx="2" fill="{EVO9_COLOR}"/>',
        f'<text x="465" y="91" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="12">kiln evo v0.9 Lean (Std, 12 moths, 291k tok) — 12/12 valid, 27.1x</text>',
        f'<circle cx="835" cy="86" r="5" fill="{EVO8_COLOR}"/>',
        f'<text x="846" y="91" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="12">kiln v0.8 Deep (Ultra, 818k tok)</text>',
    ]

    # Grid lines at 1x, 10x, 100x, 1000x
    for tick in [1, 3, 10, 30, 100, 300, 1000]:
        gx = x_pos(float(tick))
        major = tick in (1, 10, 100, 1000)
        dash = "" if major else ' stroke-dasharray="3,4"'
        lines.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{bottom}" stroke="{GRID}" stroke-width="{"1.2" if major else "0.7"}"{dash}/>')
        lines.append(f'<text x="{gx:.1f}" y="{bottom + 20}" fill="{MUTED}" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="11">{tick}x</text>')

    for idx, tid in enumerate(tasks):
        yc = top + idx * row_h
        if idx % 2 == 0:
            lines.append(f'<rect x="20" y="{yc:.1f}" width="{W - 40}" height="{row_h:.1f}" fill="{PANEL}" opacity="0.45" rx="4"/>')
        dom = e9_map[tid]["domain"]
        lines.append(f'<text x="{left - 12}" y="{yc + row_h * 0.48:.1f}" fill="{TEXT}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,monospace" font-size="12" font-weight="600">{esc(tid)}</text>')
        lines.append(f'<text x="{left - 12}" y="{yc + row_h * 0.78:.1f}" fill="{MUTED}" text-anchor="end" font-family="Inter,system-ui,sans-serif" font-size="10">{esc(dom)}</text>')

        cc = cc_map[tid]
        e9 = e9_map[tid]
        bar_h = 13.0
        y_cc = yc + 8
        y_e9 = yc + 24

        # claude-code bar
        if cc["valid"]:
            x2 = x_pos(cc["test_speedup"])
            lines.append(f'<rect x="{left}" y="{y_cc:.1f}" width="{max(2.0, x2 - left):.1f}" height="{bar_h}" rx="3" fill="{CC_COLOR}"/>')
            lines.append(f'<text x="{x2 + 6:.1f}" y="{y_cc + 10.5:.1f}" fill="{CC_COLOR}" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="600">{cc["test_speedup"]:.1f}x</text>')
        else:
            lines.append(f'<rect x="{left}" y="{y_cc:.1f}" width="46" height="{bar_h}" rx="3" fill="{FAIL_COLOR}" opacity="0.85"/>')
            lines.append(f'<text x="{left + 23}" y="{y_cc + 10:.1f}" fill="{TEXT}" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="10" font-weight="700">FAIL</text>')

        # kiln evo v0.9 bar
        x2_e9 = x_pos(e9["test_speedup"])
        lines.append(f'<rect x="{left}" y="{y_e9:.1f}" width="{max(2.0, x2_e9 - left):.1f}" height="{bar_h}" rx="3" fill="{EVO9_COLOR}"/>')
        lines.append(f'<text x="{x2_e9 + 6:.1f}" y="{y_e9 + 10.5:.1f}" fill="{EVO9_COLOR}" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="600">{e9["test_speedup"]:.1f}x</text>')

        # kiln v0.8 deep marker on shared 7 tasks
        if tid in e8_map:
            v8 = e8_map[tid]["test_speedup"]
            x8 = x_pos(v8)
            lines.append(f'<line x1="{x2_e9:.1f}" y1="{y_e9 + 6.5:.1f}" x2="{x8:.1f}" y2="{y_e9 + 6.5:.1f}" stroke="{EVO8_COLOR}" stroke-width="1.5" stroke-dasharray="2,2" opacity="0.7"/>')
            lines.append(f'<circle cx="{x8:.1f}" cy="{y_e9 + 6.5:.1f}" r="5.5" fill="{EVO8_COLOR}" stroke="{BG}" stroke-width="1.5"/>')
            lbl_x = x8 + 9 if abs(x8 - x2_e9) > 35 else max(x8, x2_e9) + 48
            lines.append(f'<text x="{lbl_x:.1f}" y="{y_e9 + 10.5:.1f}" fill="{EVO8_COLOR}" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700">{v8:.1f}x</text>')

    lines.append(f'<text x="32" y="{H - 18}" fill="{MUTED}" font-family="Inter,system-ui,sans-serif" font-size="11">All solutions graded sequentially on quiet CPU (taskset -c 0, deepcopy inputs, unseen test seeds 9001..9008). Shape-only voronoi_diagram excluded.</text>')
    lines.append("</svg>")
    save("bench12_speedup_comparison.svg", "\n".join(lines))


def render_pareto_quadrant():
    # Compute shared 7 audited tasks geo-means across all 5 regimes!
    shared7 = ["count_connected_components", "fft_convolution", "kmeans", "matrix_exponential", "max_flow_min_cost", "pagerank", "pde_heat1d"]

    def s7_gm(suite_key):
        m = {r["task_id"]: r for r in DATA[suite_key]["results"]}
        return gmean([max(1.0, m[t]["test_speedup"]) if m[t]["valid"] else 1.0 for t in shared7])

    regimes = [
        {"name": "claude-code (Std, 1 agent)", "gm7": s7_gm("cc_std"), "wall_m": 10.0, "comp_k": 70.0, "agents": 1, "cost": 0.09, "color": CC_COLOR},
        {"name": "claude-code-bok (K=3, Local)", "gm7": s7_gm("bok_local"), "wall_m": 40.2, "comp_k": 290.0, "agents": 3, "cost": 0.35, "color": BOK_COLOR},
        {"name": "kiln evo v0.9 Lean (Std, 12 moths)", "gm7": s7_gm("evo_v090_std"), "wall_m": 14.4, "comp_k": 291.0, "agents": 16, "cost": 0.35, "color": EVO9_COLOR},
        {"name": "kiln v0.7.2 (Local, 14 ants)", "gm7": s7_gm("evo_v072_local"), "wall_m": 170.1, "comp_k": 467.0, "agents": 18, "cost": 0.00, "color": "#a855f7"},
        {"name": "kiln v0.8.0 Deep (Ultra, 14 ants)", "gm7": s7_gm("evo_v080_ultra"), "wall_m": 22.9, "comp_k": 818.0, "agents": 18, "cost": 3.93, "color": EVO8_COLOR},
    ]

    W, H = 1040, 520
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}" rx="12"/>',
        f'<text x="32" y="40" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="21" font-weight="700">Efficiency Trade-Offs (Shared 7 Audited Tasks, DeepSeek-V4.1-Flash)</text>',
        f'<text x="32" y="62" fill="{MUTED}" font-family="Inter,system-ui,sans-serif" font-size="13">Bubble size = agents spawned per task (1 to 18) | Top-left is ideal (higher speedup, lower wall time / tokens)</text>',
    ]

    # Panel 1: Speedup vs Wall-Clock Time (log X: 5m to 200m)
    p1_l, p1_r, p_t, p_b = 80, 490, 105, 430
    lines.append(f'<rect x="{p1_l}" y="{p_t}" width="{p1_r - p1_l}" height="{p_b - p_t}" fill="{PANEL}" rx="8"/>')
    lines.append(f'<text x="{(p1_l + p1_r) / 2:.0f}" y="{p_t - 12}" fill="{TEXT}" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="14" font-weight="600">Speedup vs Suite Wall-Clock Time (min)</text>')

    def x_wall(m):
        return p1_l + 20 + ((math.log10(m) - math.log10(6.0)) / (math.log10(220.0) - math.log10(6.0))) * (p1_r - p1_l - 40)

    def y_gm(g):
        return p_b - 20 - ((g - 15.0) / (56.0 - 15.0)) * (p_b - p_t - 40)

    for wt in [10, 20, 40, 100, 180]:
        gx = x_wall(wt)
        lines.append(f'<line x1="{gx:.1f}" y1="{p_t}" x2="{gx:.1f}" y2="{p_b}" stroke="{GRID}" stroke-dasharray="3,4"/>')
        lines.append(f'<text x="{gx:.1f}" y="{p_b + 18}" fill="{MUTED}" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="11">{wt}m</text>')
    for gt in [20, 30, 40, 50]:
        gy = y_gm(gt)
        lines.append(f'<line x1="{p1_l}" y1="{gy:.1f}" x2="{p1_r}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,4"/>')
        lines.append(f'<text x="{p1_l - 10}" y="{gy + 4:.1f}" fill="{MUTED}" text-anchor="end" font-family="Inter,system-ui,sans-serif" font-size="11">{gt}x</text>')

    # Panel 2: Speedup vs Mean Completion Tokens / Task (0 to 950k)
    p2_l, p2_r = 560, 1000
    lines.append(f'<rect x="{p2_l}" y="{p_t}" width="{p2_r - p2_l}" height="{p_b - p_t}" fill="{PANEL}" rx="8"/>')
    lines.append(f'<text x="{(p2_l + p2_r) / 2:.0f}" y="{p_t - 12}" fill="{TEXT}" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="14" font-weight="600">Speedup vs Completion Tokens / Task</text>')

    def x_tok(k):
        return p2_l + 20 + (k / 950.0) * (p2_r - p2_l - 40)

    for tk in [0, 200, 400, 600, 800]:
        gx = x_tok(tk)
        lines.append(f'<line x1="{gx:.1f}" y1="{p_t}" x2="{gx:.1f}" y2="{p_b}" stroke="{GRID}" stroke-dasharray="3,4"/>')
        lines.append(f'<text x="{gx:.1f}" y="{p_b + 18}" fill="{MUTED}" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="11">{tk}k</text>')
    for gt in [20, 30, 40, 50]:
        gy = y_gm(gt)
        lines.append(f'<line x1="{p2_l}" y1="{gy:.1f}" x2="{p2_r}" y2="{gy:.1f}" stroke="{GRID}" stroke-dasharray="3,4"/>')
        lines.append(f'<text x="{p2_l - 10}" y="{gy + 4:.1f}" fill="{MUTED}" text-anchor="end" font-family="Inter,system-ui,sans-serif" font-size="11">{gt}x</text>')

    # Plot bubbles on both panels
    lbl_offsets = [
        (14, -10, 14, -12),   # cc_std
        (14, 16, 14, 18),     # bok
        (16, -12, 16, -12),   # evo9
        (-125, -14, 16, 16),  # v072
        (16, 4, -145, 4),     # v080
    ]
    for r, (dx1, dy1, dx2, dy2) in zip(regimes, lbl_offsets):
        rad = 6 + math.sqrt(r["agents"]) * 2.4
        cx1, cy = x_wall(r["wall_m"]), y_gm(r["gm7"])
        cx2 = x_tok(r["comp_k"])
        lines.append(f'<circle cx="{cx1:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{r["color"]}" opacity="0.85" stroke="{TEXT}" stroke-width="1.5"/>')
        lines.append(f'<text x="{cx1 + dx1:.1f}" y="{cy + dy1:.1f}" fill="{r["color"]}" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700">{r["gm7"]:.1f}x ({r["wall_m"]:.0f}m)</text>')
        lines.append(f'<circle cx="{cx2:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{r["color"]}" opacity="0.85" stroke="{TEXT}" stroke-width="1.5"/>')
        lines.append(f'<text x="{cx2 + dx2:.1f}" y="{cy + dy2:.1f}" fill="{r["color"]}" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700">{r["gm7"]:.1f}x ({r["comp_k"]:.0f}k)</text>')

    # Legend strip at bottom
    lx = 32
    for r in regimes:
        lines.append(f'<circle cx="{lx + 6}" cy="{H - 28}" r="5" fill="{r["color"]}"/>')
        lines.append(f'<text x="{lx + 16}" y="{H - 24}" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="11">{esc(r["name"])}</text>')
        lx += 200

    lines.append("</svg>")
    save("bench12_efficiency_pareto.svg", "\n".join(lines))


def render_resources_dashboard():
    W, H = 1040, 440
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}" rx="12"/>',
        f'<text x="32" y="40" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="21" font-weight="700">Resource &amp; Reliability Breakdown: Stock claude-code vs kiln evo (Lean vs Deep)</text>',
        f'<text x="32" y="62" fill="{MUTED}" font-family="Inter,system-ui,sans-serif" font-size="13">Why per-moth depth matters: v0.9 Lean starved moths at ~18k comp tok/agent (240s cap on Std), whereas v0.8 Deep gave ~45k/agent and hit 49.3x</text>',
    ]

    cards = [
        ("Valid Pass Rate", [
            ("cc (BENCH12)", 83.3, "10/12 (83%)", CC_COLOR),
            ("evo v0.9 Lean", 100.0, "12/12 (100%)", EVO9_COLOR),
            ("evo v0.8 Deep", 100.0, "7/7 (100%)", EVO8_COLOR),
        ], 100.0),
        ("Suite Wall Clock (min)", [
            ("cc (12 tasks)", 10.0, "10.0 min", CC_COLOR),
            ("evo v0.9 (12)", 14.4, "14.4 min", EVO9_COLOR),
            ("evo v0.8 (8)", 22.9, "22.9 min", EVO8_COLOR),
        ], 26.0),
        ("Comp Tokens / Task", [
            ("cc (est.)", 70.0, "70k (~$0.09)", CC_COLOR),
            ("evo v0.9 Lean", 291.0, "291k ($0.35)", EVO9_COLOR),
            ("evo v0.8 Deep", 818.0, "818k ($3.93)", EVO8_COLOR),
        ], 920.0),
        ("Depth: Comp Tok / Agent", [
            ("cc (1 agent)", 70.0, "70k / agent", CC_COLOR),
            ("evo v0.9 (16)", 18.2, "18k / agent", EVO9_COLOR),
            ("evo v0.8 (18)", 45.4, "45k / agent", EVO8_COLOR),
        ], 80.0),
    ]

    cw, ch = 232, 315
    for ci, (title, rows, vmax) in enumerate(cards):
        cx = 32 + ci * (cw + 16)
        cy = 90
        lines.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="{PANEL}" rx="10"/>')
        lines.append(f'<text x="{cx + 16}" y="{cy + 30}" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="14" font-weight="700">{esc(title)}</text>')
        for ri, (lbl, val, vtxt, col) in enumerate(rows):
            ry = cy + 68 + ri * 76
            lines.append(f'<text x="{cx + 16}" y="{ry}" fill="{MUTED}" font-family="Inter,system-ui,sans-serif" font-size="12">{esc(lbl)}</text>')
            lines.append(f'<text x="{cx + cw - 16}" y="{ry}" fill="{col}" text-anchor="end" font-family="Inter,system-ui,sans-serif" font-size="13" font-weight="700">{esc(vtxt)}</text>')
            lines.append(f'<rect x="{cx + 16}" y="{ry + 10}" width="{cw - 32}" height="18" rx="4" fill="{BG}"/>')
            bw = max(4.0, (val / vmax) * (cw - 32))
            lines.append(f'<rect x="{cx + 16}" y="{ry + 10}" width="{bw:.1f}" height="18" rx="4" fill="{col}"/>')

    lines.append("</svg>")
    save("bench12_resources_dashboard.svg", "\n".join(lines))


def render_general_multifile():
    W, H = 960, 420
    tasks = [
        ("py-mini-sql (Python, 5 mod)", 1.00, 302.40 / 313.55, 1645.80 / 313.55, "314", "302", "1,646"),
        ("rust-wal-kv (Rust, 7 mod)", 1.00, 2677.06 / 2633.57, 8121.45 / 2633.57, "2,634", "2,677", "8,121"),
        ("js-reactive-sheet (JS, 7 mod)", 1.00, 734.93 / 598.41, 1501.09 / 598.41, "598", "735", "1,501"),
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}" rx="12"/>',
        f'<text x="32" y="40" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="21" font-weight="700">Multi-File General Coding Shootout — Held-Out Throughput (Normalized to claude-code = 1.0x)</text>',
        f'<text x="32" y="62" fill="{MUTED}" font-family="Inter,system-ui,sans-serif" font-size="13">Same DeepSeek-V4.1-Flash model | Best-of-3 claude-code averages 1.06x vs single; kiln evo averages 3.44x (3/3 clean sweep)</text>',
        f'<rect x="32" y="78" width="14" height="12" rx="2" fill="{CC_COLOR}"/><text x="52" y="89" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="12">claude-code (K=1)</text>',
        f'<rect x="190" y="78" width="14" height="12" rx="2" fill="{BOK_COLOR}"/><text x="210" y="89" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="12">claude-code-bok (K=3)</text>',
        f'<rect x="375" y="78" width="14" height="12" rx="2" fill="{EVO8_COLOR}"/><text x="395" y="89" fill="{TEXT}" font-family="Inter,system-ui,sans-serif" font-size="12">kiln evo best verified</text>',
    ]
    left, right, top, bottom = 260, 910, 115, 365
    pw = right - left
    rh = (bottom - top) / len(tasks)
    vmax = 6.0

    for tick in [0, 1, 2, 3, 4, 5, 6]:
        gx = left + (tick / vmax) * pw
        lines.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{bottom}" stroke="{GRID}" stroke-dasharray="3,4"/>')
        lines.append(f'<text x="{gx:.1f}" y="{bottom + 20}" fill="{MUTED}" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="11">{tick}x</text>')

    for idx, (name, v1, v3, vk, r1, r3, rk) in enumerate(tasks):
        yc = top + idx * rh
        lines.append(f'<rect x="20" y="{yc + 4:.1f}" width="{W - 40}" height="{rh - 8:.1f}" fill="{PANEL}" opacity="0.5" rx="6"/>')
        lines.append(f'<text x="{left - 14}" y="{yc + rh * 0.54:.1f}" fill="{TEXT}" text-anchor="end" font-family="Inter,system-ui,sans-serif" font-size="13" font-weight="600">{esc(name)}</text>')
        for j, (v, raw, col) in enumerate([(v1, r1, CC_COLOR), (v3, r3, BOK_COLOR), (vk, rk, EVO8_COLOR)]):
            by = yc + 12 + j * 21
            bw = (v / vmax) * pw
            lines.append(f'<rect x="{left}" y="{by:.1f}" width="{bw:.1f}" height="16" rx="3" fill="{col}"/>')
            lines.append(f'<text x="{left + bw + 8:.1f}" y="{by + 12.5:.1f}" fill="{col}" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700">{v:.2f}x ({raw})</text>')

    lines.append("</svg>")
    save("general_multifile_shootout.svg", "\n".join(lines))


if __name__ == "__main__":
    render_bench12_speedups()
    render_pareto_quadrant()
    render_resources_dashboard()
    render_general_multifile()
    print("Generated 4 SVG charts successfully.")
