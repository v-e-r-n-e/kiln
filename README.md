# kiln

A zero-chat, bash-native OS reconciler for **Best-of-N** artifact generation.

Instead of chatting with an agent across a 150k-token context window, you define **read-only inputs** (`inputs/spec.md`, `inputs/AGENTS.md`, `inputs/skills/`, `inputs/mcp.json`, and `inputs/checks/`), run **N isolated sandboxes in parallel**, and evaluate / promote the winning `artifacts/`.

## Core Ideas
- **Single tool (`bash`):** Zero custom edit/planning/subagent schemas; zero harness-specific posttraining.
- **Sawtooth human-sized context (`~3k → ~20k → ~3k`):** When an epoch hits its token ceiling (default 20k), `kiln` snapshots git state, discards the conversation, and starts a fresh context in the same OS sandbox.
- **Read-only `inputs/` + OS sandbox:** Automatically picks Apple `container` (Linux microVM) → `docker` → macOS `seatbelt` (`sandbox-exec`) → `local`, stripping API secrets and capping/spilling large stdout to `.kiln/out/`.
- **Trivial Best-of-N (`-n 10`):** Run 10 independent sandboxes in parallel, filter with deterministic checks, optionally run a fresh-context Breaker and comparative Judge, and promote the winner.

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

## Quickstart (Venice.ai + DeepSeek V4.1 Flash)

```bash
export VENICE_API_KEY="your-key"

# Inspect available DeepSeek models on Venice
./kiln models --filter deepseek

# Run the included WAL key-value store example 10 times (5 in parallel)
./kiln run examples/kvstore -n 10 -j 5

# Inspect latest batch ranking
./kiln inspect examples/kvstore

# Promote the winning artifact to examples/kvstore/artifacts/
./kiln promote examples/kvstore <batch-id>/run-03
```

## Create Your Own Project

```bash
./kiln init my-task
# Edit my-task/inputs/spec.md, inputs/AGENTS.md, and inputs/checks/
./kiln run my-task -n 10 -j 5 --breaker --skills-dir ~/.claude/skills
```

## Key Flags
- `-n, --runs` — number of independent parallel sandboxes (default `1`)
- `-j, --concurrency` — max parallel runs (default `5`)
- `-m, --model` — model slug (default `deepseek-v4-1-flash`)
- `--base-url` — any OpenAI-compatible API (default `https://api.venice.ai/api/v1`)
- `--sandbox` — `auto | container | docker | seatbelt | local`
- `--agents-file` — extra `AGENTS.md` instructions file
- `--skills-dir` — extra Agent Skills directory (repeatable)
- `--mcp-config` — path to `mcp.json`
- `--max-epoch-tokens` — sawtooth context reset ceiling (default `20000`)
- `--breaker` — run a fresh-context adversarial critic pass after checks pass
- `--judge / --no-judge` — compare and rank passing candidates (auto-enabled when `-n > 1`)
