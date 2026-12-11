# `kiln`

**Give `kiln` a spec, executable checks, and a budget — it returns the best artifact it verified.**

`kiln` is a compiled Rust/Tokio OS-sandboxed coding harness with three modes:
- **`kiln run`** *(default: 1 round)* — fast, deterministic verified runs inside an isolated OS sandbox (`container`, `docker`, or macOS `seatbelt`; unsandboxed `local` requires explicit `--sandbox local`).
- **`kiln search`** *(v1.1)* — Best-First Generative Graph Search (`A*/PUCT` frontier priority `Q + velocity + MDL + PUCT + Jaccard novelty`, UCB1 bandit over `Teleport / Local / Compress / Diffuse / Recombine`, hybrid profiled micro-agent nodes with CoW rollback via `--node-turns 10` or pure 1-shot via `--node-turns 0`, and a fail-closed thinking-enabled Spec-Integrity Auditor).
- **`kiln evo`** *(alias: `evolve`)* — evolutionary search for tasks with a measurable `KILN_SCORE:` objective, combining **Branch → Deepen → Replace** speciation, **Protected Nurseries**, **Moths** (`--moths`), **3-way `compose`**, subtraction-first **`distill`**, **Structural Diffusion Masking** (`--no-diffusion` to ablate), **Environmental Biomes** (`--no-biomes` to ablate), and an **Adversarial Spec-Integrity Audit**.

---

## Project Contract

Every project directory follows one clean filesystem contract:

```text
my-project/
  inputs/
    spec.md           # What to build & objective (optional KILN_SCORE: <float>)
    AGENTS.md         # Optional conventions / taste rules
    checks/
      01_verify.sh    # Executable check script(s): exit 0 = pass, prints optional KILN_SCORE: <float>
  artifacts/          # Promoted winning deliverable (staged & swapped atomically)
  runs/               # Isolated per-moth workspaces, archives, genealogy, and summaries
```

### Worker Tools
Each worker runs in an isolated sandbox with `$KILN_INPUTS` (read-only), `$KILN_WORK`, and `$KILN_ARTIFACTS` (read-write):
- **`bash`** — multi-line scripts with bounded context + automatic spill-to-disk logs
- **`read_file`** — line-numbered bounded file reads
- **`edit_file`** — atomic exact-match surgical edits
- *(Opt-in)* **`--code-mode`** enables `js_eval` (Node.js sandbox with `kiln.*` SDK); MCP servers and Agent Skills load automatically if present in `inputs/`.

---

## Quickstart

```bash
# 1. Build
cargo build --release

# 2. Configure provider (auto-detected from env or ~/.kiln.env)
export FIREWORKS_API_KEY="fw_..."        # auto-targets Fireworks AI (deepseek-v4p1-flash-1017)
# or export OPENROUTER_API_KEY="sk-or-..."
# or --base-url http://127.0.0.1:8000/v1 -m DeepSeek-V4.1-Flash

# 3. Scaffold a project
kiln init ./demo

# 4. Single-round verified run (fast default)
kiln run ./demo --promote-best

# 5. Best-First Graph Search (`kiln search` v1.1 — hybrid profiled micro-agent nodes)
kiln search ./demo --budget 12 --roots 4 --node-turns 10 -j 3 --promote-best

# 6. Evolutionary optimization on scored tasks (`kiln evo`)
kiln evo ./demo \
  -m accounts/fireworks/models/deepseek-v4p1-flash-1017 \
  --moths 12 -j 4 --promote-best

# 7. Inspect runs or promote any archived winner atomically
kiln inspect ./demo
kiln promote ./demo <batch_id>/<moth_id>
```

---

## Measured Results (`DeepSeek-V4.1-Flash` held constant)

All results below are held-out graded on unseen test seeds (`deepcopy(prob)`, `taskset -c 0`), comparing stock `claude-code` (`K=1`), parallel Best-of-3 `claude-code` (`K=3`), and `kiln evo` (`14` moths):

- **Multi-File General Coding (`py-mini-sql`, `rust-wal-kv`, `js-reactive-sheet`):** `kiln` won **3/3** with **`2.99×` geo-mean speedup over Best-of-3 `claude-code`** (`3.19×` over single `claude-code`), including `js-reactive-sheet` at **`1,501.09`** (`2.04×` BoK-3) in `7.9 min` on Fireworks Ultra-Fast.
- **Audited Unseen AlgoTune (7 tasks across 6 domains):**
  - `claude-code-bok` (`K=3`): **`22.22×`** geo-mean (`40.2 min`)
  - `kiln` v0.7.2 (local `llm-hub`): **`32.91×`** geo-mean (`1.48×` vs BoK-3)
  - `kiln` v0.8.0 (Diffusion + Biomes, Fireworks Ultra-Fast): **`49.31×`** geo-mean (**`2.22×` vs BoK-3, `7/7` wins, `22.9 min` total wall clock**)
  - Standouts: `kmeans` **`39.22×`** (468-byte Python wrapper + compiled AVX-512 CPython C-API extension), `pde_heat1d` **`231.26×`**, `max_flow_min_cost` **`212.58×`**, `count_connected_components` **`206.34×`**, `pagerank` **`192.38×`**.

---

## Security & Reliability Guarantees (v1.1)
- **No silent unsandboxed fallback:** `--sandbox auto` fails loudly if no isolated backend (`container`, `docker`, `seatbelt`) exists; pass `--sandbox local` explicitly to opt out.
- **Symlink, FIFO, hardlink & background-process defense:** Strips non-regular entries and hardlinks (`nlink > 1`, even inside `chmod 555/000` dirs), uses `O_NOFOLLOW` + atomic temp-file rename writes, tears down process groups via `killpg`, and denies Seatbelt reads on `.kiln.env`/`.config/secrets`/`.ssh`/`.aws`.
- **Fail-closed Spec-Integrity Auditor:** Runs with thinking enabled, explicitly rejects cross-call memoization/verifier shortcuts, and refuses promotion on API error or missing `VERDICT:` line.
- **Sandboxed Bar-Raiser checks & host-bound credentials:** Generated checks run inside the sandbox on a disposable CoW copy, and cloud keys (`FIREWORKS_API_KEY`, `OPENROUTER_API_KEY`, `VENICE_API_KEY`) only bind to their own hosts.
- **Atomic promotion & live token accounting:** `promote` stages a complete copy before swapping into `artifacts/`, and live atomic token meters record exact usage even under timeouts.
