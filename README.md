# kiln

A zero-chat, bash-native OS reconciler for **Best-of-N** artifact generation.

Instead of chatting with an agent across a 150k-token context window, you operate a closed **Spec Compiler** loop:

```text
existing artifact ──(kiln distill)──▶ inputs/ (spec.md + checks/)
                                         ▲  │
                 (kiln spec "<changes>")─┘  ├──(kiln run -n 10)──▶ runs/ (ranked by Judge)
                                            │                             │
                                            └────(kiln promote)───────────▼
                                                                     artifacts/
```

## Core Ideas
- **Single tool (`bash`):** Zero custom edit/planning/subagent schemas; zero harness-specific posttraining.
- **Sawtooth human-sized context (`~3k → ~20k → ~3k`):** When an epoch hits its token ceiling (default 20k), `kiln` snapshots git state, discards the conversation, and starts a fresh context in the same OS sandbox.
- **Read-only `inputs/` + OS sandbox:** Automatically picks Apple `container` (Linux microVM) → `docker` → macOS `seatbelt` (`sandbox-exec`) → `local`, stripping API secrets and capping/spilling large stdout to `.kiln/out/`.
- **Trivial Best-of-N (`-n 10`):** Run 10 independent sandboxes in parallel, filter with deterministic checks, optionally run a fresh-context Breaker and comparative Judge, and promote the winner.

## Install on `PATH`

```bash
ln -sf "$(pwd)/kiln" ~/.local/bin/kiln
kiln --help
```

## Full Workflow (Venice.ai + DeepSeek V4.1 Flash)

```bash
export VENICE_API_KEY="your-key"

# 1a. Draft a new spec + executable checks from a short prompt
kiln spec my-task "Build a zero-dependency CLI at artifacts/mdsql.py that queries markdown tables with SQL"

# 1b. Or distill a verified spec + contract check from an existing file or repo
kiln distill ./existing-tool.py -o my-task

# 2. Loop on the spec until it says exactly what you want (auto-refines existing spec + checks)
kiln spec my-task "Also support --format csv and exit non-zero on invalid SQL"

# 3. Compile 10 isolated sandboxes in parallel (5 concurrent) + rank with Judge
kiln run my-task -n 10 -j 5 --breaker

# (Shortcut: draft/refine and immediately run Best-of-10 in one command)
kiln spec my-task "Add JSONL output mode" -n 10 -j 5

# 4. Inspect latest batch and promote the winner
kiln inspect my-task
kiln promote my-task <batch-id>/run-03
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
- `kiln spec <dir> "<prompt>"` — draft or iteratively refine `inputs/spec.md` + `inputs/checks/` (optional `-n <N>` to run immediately)
- `kiln distill <src> [-o <dir>]` — reverse-engineer `inputs/spec.md` + self-verified contract checks from an existing file or directory
- `kiln run <dir> -n 10 -j 5` — run N isolated sandboxes in parallel, verify, and rank
- `kiln inspect <dir> [batch]` — display ranked batch table
- `kiln promote <dir> <batch>/<run>` — copy winning `artifacts/` to `<dir>/artifacts/`
- `kiln models [--filter deepseek]` — list models available on the configured API
