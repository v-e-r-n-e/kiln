# kiln

A zero-chat, bash-native OS reconciler for **Best-of-N** artifact generation.

Instead of chatting with an agent across a 150k-token context window, you define **read-only inputs** (`inputs/spec.md` + `inputs/checks/`), run **N isolated sandboxes in parallel**, and evaluate / promote the winning `artifacts/`.

## Core Ideas
- **Single tool (`bash`):** Zero custom edit/planning/subagent schemas; zero harness-specific posttraining.
- **Sawtooth human-sized context (`~3k → ~20k → ~3k`):** When an epoch hits its token ceiling (default 20k), `kiln` snapshots git state, discards the conversation, and starts a fresh context in the same OS sandbox.
- **Read-only `inputs/` + OS sandbox:** Automatically picks Apple `container` (Linux microVM) → `docker` → macOS `seatbelt` (`sandbox-exec`) → `local`, stripping API secrets and capping/spilling large stdout to `.kiln/out/`.
- **Trivial Best-of-N (`-n 10`):** Run 10 independent sandboxes in parallel, filter with deterministic checks, optionally run a fresh-context Breaker and comparative Judge, and promote the winner.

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
# Edit my-task/inputs/spec.md and my-task/inputs/checks/
./kiln run my-task -n 10 -j 5 --breaker
```

## Key Flags
- `-n, --runs` — number of independent parallel sandboxes (default `1`)
- `-j, --concurrency` — max parallel runs (default `5`)
- `-m, --model` — model slug (default `deepseek-v4-1-flash`)
- `--base-url` — any OpenAI-compatible API (default `https://api.venice.ai/api/v1`)
- `--sandbox` — `auto | container | docker | seatbelt | local`
- `--max-epoch-tokens` — sawtooth context reset ceiling (default `20000`)
- `--breaker` — run a fresh-context adversarial critic pass after checks pass
- `--judge / --no-judge` — compare and rank passing candidates (auto-enabled when `-n > 1`)
