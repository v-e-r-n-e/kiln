# kiln

A minimal, zero-chat, bash-native OS reconciler for **Best-of-N** artifact generation.

`kiln` does one thing: compile read-only `inputs/` (`spec.md`, `AGENTS.md`, `skills/`, `mcp.json`, `checks/`) through **N isolated OS sandboxes in parallel** and rank the resulting `artifacts/`.

```text
inputs/ (read-only)  ──▶  [ N × OS-sandboxed sawtooth bash loops ]  ──▶  runs/ (ranked)
       ▲                                                                       │
       └──────── evaluate artifacts & sharpen inputs/ ◄──── kiln promote ──────▼
                                                                          artifacts/
```

## Core Ideas
- **Single tool (`bash`):** Zero custom edit/planning/subagent schemas; zero harness-specific posttraining.
- **Sawtooth human-sized context (`~3k → ~20k → ~3k`):** When an epoch hits its token ceiling (default 20k), `kiln` snapshots git state, discards the conversation, and starts a fresh context in the same OS sandbox.
- **Read-only `inputs/` + OS sandbox:** Automatically picks Apple `container` (Linux microVM) → `docker` → macOS `seatbelt` (`sandbox-exec`) → `local`, stripping API secrets and capping/spilling large stdout to `.kiln/out/`.
- **Trivial Best-of-N (`-n 10`):** Run 10 independent sandboxes in parallel, filter with deterministic checks, optionally run a fresh-context Breaker and comparative Judge, and promote the winner.

## Install

```bash
# Put kiln on PATH
ln -sf "$(pwd)/kiln" ~/.local/bin/kiln

# (Optional) Install the companion Skill so Claude Code / agy / Codex know how to
# draft specs, distill existing repos into kiln projects, and run Best-of-N loops
ln -sf "$(pwd)/skills/kiln" ~/.claude/skills/kiln
```

## Quickstart (Venice.ai + DeepSeek V4.1 Flash)

```bash
export VENICE_API_KEY="your-key"

# Inspect available DeepSeek models on Venice
kiln models --filter deepseek

# Run the included WAL key-value store example 10 times (5 in parallel)
kiln run examples/kvstore -n 10 -j 5 --breaker

# Inspect latest batch ranking
kiln inspect examples/kvstore

# Promote the winning artifact to examples/kvstore/artifacts/
kiln promote examples/kvstore <batch-id>/run-03
```

## Teaching `kiln`: `AGENTS.md`, Skills, and Bash-Native MCP

All three work **without bloating the 20k sawtooth context or adding extra LLM tool schemas**:

### 1. `AGENTS.md`
Place conventions, architectural constraints, and taste rules in `inputs/AGENTS.md` (or `project/AGENTS.md`, `inputs/CLAUDE.md`, or `--agents-file <path>`). Automatically loaded into every fresh epoch **and** enforced by the Breaker and Judge.

### 2. Agent Skills (`SKILL.md`)
Drop standard `<skill-name>/SKILL.md` folders into `inputs/skills/` (or pass `--skills-dir ~/.claude/skills`, repeatable).
- Mounted read-only under `$KILN_INPUTS/skills/`.
- Only a compact 1-line index (`name: description -> path`) enters the epoch seed; the agent reads full `SKILL.md` files and runs bundled scripts via `bash` only when needed.

### 3. Bash-Native MCP (`mcp.json`)
Configure standard `stdio` or HTTP MCP servers in `inputs/mcp.json` (or `--mcp-config <path>`):

```json
{
  "mcpServers": {
    "docs": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/docs"]
    },
    "remote-api": {
      "url": "https://example.com/mcp",
      "headers": { "Authorization": "Bearer ${MY_API_TOKEN}" }
    }
  }
}
```

- **Host-side proxy:** MCP servers run on the **host** with `${ENV_VAR}` expansion—secrets and network never enter the OS sandbox.
- **Zero schema bloat:** The epoch seed lists only `server: tool1, tool2`. Inside the sandbox, a `mcp` CLI on `$PATH` talks to the host proxy over a single allowed Unix socket:
  ```bash
  mcp servers
  mcp tools [server]
  mcp schema <server> <tool>
  mcp call <server> <tool> '{"query":"auth"}' | jq .
  ```

## Commands
- `kiln init <dir>` — scaffold `inputs/spec.md`, `inputs/AGENTS.md`, `inputs/skills/`, `inputs/checks/`
- `kiln run <dir> -n 10 -j 5` — run N isolated sandboxes in parallel, verify, and rank
- `kiln inspect <dir> [batch]` — display ranked batch table
- `kiln promote <dir> <batch>/<run>` — copy winning `artifacts/` to `<dir>/artifacts/`
- `kiln models [--filter deepseek]` — list models available on the configured API

## Companion Skill (`skills/kiln/SKILL.md`)
Spec authoring and distilling existing repos into verified `kiln` projects live in [`skills/kiln/SKILL.md`](skills/kiln/SKILL.md) rather than inside the `kiln` binary—keeping `kiln` strictly a headless compiler while teaching any outer agent how to drive it.
