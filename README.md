# kiln

A zero-chat, bash-native **Rust/Tokio** OS reconciler with a **Monotonic Ratchet** and **Executable Bar-Raiser**.

Instead of chatting with an agent across a 150k-token context window—or letting a Builder stop at a toy L1 MVP—you define read-only `inputs/` (`spec.md`, `AGENTS.md`, `checks/`, `skills/`, `mcp.json`) and let parallel Challengers climb an **L1 → L4 Ambition Ladder** against a ruthless, sandboxed Bar-Raiser.

```text
Round 1 (L1)   inputs/ ─▶ [N × isolated Challengers] ─▶ Merge Gate ─▶ Champion v1
                                                                            │
Bar-Raiser 1   [Read-only bash sandbox fuzzes Champion v1 against --anchor] ▼
               emits verified failing adversarial checks (r01_*.sh) ────────┤
                                                                            ▼
Round 2 (L2)   Champion v1 + r01_*.sh ─▶ [N × Challengers, 0 regressions] ─▶ Champion v2
                                                                            │
Bar-Raiser 2   [L3 Scale / L4 Reference-Grade attack] ──────────────────────▼ ...
```

## Architecture & Performance
- **Single 4.4MB native Rust binary (Tokio + HTTP/2 connection pooling):** Handles up to **1,000 concurrent logical agents** in ~15MB RAM and 0% idle CPU.
- **Decoupled CPU execution (`--exec-slots`):** Agent concurrency (`-j`) is decoupled from local CPU execution slots (`--exec-slots`, default = CPU cores). Every sandboxed command runs with `setsid()`, `nice(10)`, `OMP_NUM_THREADS=1`, and hard process-group timeouts so high concurrency never lags your desktop.
- **Zero-resident-RAM sandboxing:** Automatically selects Apple `container` (Linux microVM) → `docker` → macOS `seatbelt` (`sandbox-exec`, zero bytes resident while waiting on HTTP, zero-copy RO `inputs/`), plus APFS CoW clones (`cp -cR`) for Champion seeding.
- **Sawtooth human-sized context (`~3k → ~20k → ~3k`):** Single `bash` tool, 60-line stdout capping with spilling to `work/.kiln/out/`, and hard fresh-context epoch resets.
- **Executable Bar-Raiser + Zero-Regression Merge Gate:** The Bar-Raiser runs in its own read-only sandbox against the live Champion, fuzzes it against `--anchor`, and only adds check scripts that pass syntax validation and **actually fail** on the Champion. Any Challenger that regresses a previously passing check evaporates.
- **Teaching without schema bloat:** Supports `AGENTS.md`, Agent Skills (`SKILL.md` progressive 1-line index), and host-side `mcp.json` (`stdio` + HTTP/SSE) proxied over a single Unix socket (`mcp` CLI on `$PATH`, secrets never enter the sandbox).

## Build & Install

```bash
cargo build --release
ln -sf "$(pwd)/target/release/kiln" ~/.local/bin/kiln

# (Optional) Install companion Skill so Claude Code / agy / Codex know how to drive kiln
ln -sf "$(pwd)/skills/kiln" ~/.claude/skills/kiln
```

## Quickstart (Venice.ai + DeepSeek V4.1 Flash)

```bash
export VENICE_API_KEY="your-key"

# Default: 3-round Monotonic Ratchet (3 challengers/round + Executable Bar-Raiser)
kiln run examples/kvstore --anchor sqlite3 --rounds 3 -n 3 -j 3

# Separate sharper model for Bar-Raiser & King-of-the-Hill Judge
kiln run examples/kvstore --anchor sqlite3 -m deepseek-v4-1-flash --raiser-model deepseek-v4-pro

# Flat single-round Best-of-10
kiln run examples/kvstore --rounds 1 -n 10 -j 10 --exec-slots 8

# Inspect latest climb table & promote winner
kiln inspect examples/kvstore
kiln promote examples/kvstore <batch-id>/round-03/run-02
```

## Commands
- `kiln init <dir>` — scaffold `inputs/spec.md`, `inputs/AGENTS.md`, `inputs/skills/`, `inputs/checks/`
- `kiln run <dir>` — run Ratchet rounds (default `--rounds 3 -n 3`) or flat Best-of-N (`--rounds 1`)
- `kiln inspect <dir> [batch]` — display round-by-round climb table
- `kiln promote <dir> <batch>/<round/run>` — copy winning `artifacts/` to `<dir>/artifacts/`
- `kiln models [--filter deepseek]` — list models available on the configured API
