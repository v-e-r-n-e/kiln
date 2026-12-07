---
name: kiln
description: >
  Use kiln to compile specifications into Best-of-N verified artifacts in isolated OS sandboxes.
  Covers drafting crisp inputs/spec.md + inputs/checks/, distilling existing codebases into
  verified kiln projects, running kiln run -n 10, evaluating top candidates, iterating on inputs/,
  and promoting winners.
---

# Driving `kiln`

`kiln` is a minimal, zero-chat OS-sandboxed bash reconciler. You (the outer agent) own **upstream spec authoring, codebase distillation, and artifact evaluation**; `kiln` owns **headless Best-of-N parallel compilation**.

Never hand-edit implementation files inside `runs/`. Always steer `kiln` by sharpening `inputs/` and re-running.

## Directory Contract

```text
<project>/
├── inputs/          # Read-only inside sandbox (owned by human / outer agent)
│   ├── spec.md      # Concrete deliverables, interfaces, edge cases, non-goals
│   ├── AGENTS.md    # Conventions & taste rules (also read by Breaker & Judge)
│   ├── checks/      # Executable scripts (.sh/.py), exit 0 = pass
│   ├── skills/      # Optional Agent Skills (<name>/SKILL.md)
│   └── mcp.json     # Optional host-proxied MCP servers
├── runs/            # Auto-created per batch (run-01..run-N + summary.md)
└── artifacts/       # Promoted winning deliverable
```

## Workflow 1: Greenfield Task (Spec → Best-of-N → Iterate → Promote)

1. **Clarify only what's ambiguous** (at most 2–3 crisp questions if the user's goal is fuzzy; skip straight to authoring if clear).
2. **Scaffold:** `kiln init <project>`
3. **Write a tight `inputs/spec.md`:**
   - Name exact deliverable paths under `artifacts/` (e.g., `artifacts/tool.py`).
   - Specify exact CLI flags, stdin/stdout formats, exit codes, error behavior, and dependency constraints.
   - State explicit edge cases and non-goals.
4. **Write anti-gaming `inputs/checks/01_*.sh`:**
   - Checks execute with `cwd=$KILN_ARTIFACTS` and `$KILN_ARTIFACTS`, `$KILN_INPUTS`, `$KILN_WORK` set.
   - Always use `set -euo pipefail`, test inside `TMP="$(mktemp -d)"` with `trap 'rm -rf "$TMP"' EXIT`, and never mutate `$KILN_ARTIFACTS`.
   - Test edge cases (empty input, spaces/newlines, invalid args, exit codes, idempotency/atomicity) so weak implementations cannot pass by hardcoding.
   - Make executable (`chmod +x`).
5. **Compile Best-of-N:**
   ```bash
   kiln run <project> -n 10 -j 5 --breaker
   ```
6. **Evaluate top 1–2 candidates:**
   - Read `<project>/runs/<batch>/summary.md` and inspect/diff only the top 1–2 `run-XX/artifacts/`.
   - If flawed or missing a subtle behavior: **update `inputs/spec.md` and add a regression test in `inputs/checks/`**, then re-run `kiln run`.
   - When satisfied:
     ```bash
     kiln promote <project> <batch>/<run-id>
     ```

## Workflow 2: Distill an Existing Artifact or Codebase

When asked to distill an existing file, script, or repo into a `kiln` project (for clean-room rewrite, language port, or Best-of-N optimization):

1. **Explore the source thoroughly** using `rg`, file reads, `--help`, and existing tests.
2. **Create `<project>`** via `kiln init <project>`.
3. **Write `inputs/spec.md`** capturing *what* the artifact does (exact deliverable filenames under `artifacts/`, CLI/API contract, data formats, invariants, error handling, edge cases)—not line-by-line implementation trivia.
4. **Write `inputs/checks/01_contract.sh`** exercising the core contract and edge cases against `$KILN_ARTIFACTS`.
5. **Verify the check against the original source BEFORE running `kiln`:**
   ```bash
   KILN_ARTIFACTS="<original-artifact-dir>" bash <project>/inputs/checks/01_contract.sh
   ```
   Fix the check (or clarify `spec.md`) until it passes cleanly against the original artifact.
6. **Hand off to `kiln`:**
   - Apply any requested changes (e.g., new features, port to Go/Rust, performance target) into `inputs/spec.md` + `inputs/checks/`.
   - Run `kiln run <project> -n 10 -j 5 --breaker`, inspect the top artifacts, and `kiln promote`.

## Useful Flags
- `-m <model>` — swap models with zero harness changes (default `deepseek-v4-1-flash` on Venice.ai; inspect with `kiln models`)
- `--skills-dir <dir>` — mount external Agent Skills read-only into every sandbox (repeatable)
- `--mcp-config <path>` — attach host-proxied `mcp.json` (exposed via `mcp` CLI inside sandbox)
- `--sandbox auto|container|docker|seatbelt|local` — choose OS isolation backend
- `--max-epoch-tokens 20000` — sawtooth fresh-context reset ceiling
