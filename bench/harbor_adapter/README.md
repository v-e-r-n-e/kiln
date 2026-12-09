# Running `kiln` vs Standard Harnesses on Terminal-Bench 2.0 (via Harbor)

All harnesses below run against the **exact same local model** (`DeepSeek-V4.1-Flash` on `llm-hub:8000/v1`) at **$0 API cost**, isolating pure harness lift.

---

## 1. Where to Run Harbor

**Recommended: directly on `llm-hub` (Linux + Docker + `localhost:8000`)** — zero LAN hop, native Linux containers, and you can build the Linux `kiln` binary in 15 seconds.

*(Alternative on macOS: install OrbStack or Docker Desktop, cross-compile a Linux `kiln` binary, and point containers at `http://llm-hub:8000/v1`.)*

### One-Time Setup (on `llm-hub` or Docker host)

```bash
# 1. Install Harbor CLI
uv tool install harbor

# 2. Build the Linux release binary of kiln
git clone https://github.com/v-e-r-n-e/kiln.git ~/kiln
cd ~/kiln && cargo build --release
export KILN_LINUX_BIN="$HOME/kiln/target/release/kiln"
```

---

## 2. Run `kiln` on Terminal-Bench 2.0 (Canary Slice: 25 Tasks)

Pick a fixed 25-task canary slice (`--n-tasks 25` or explicit `--task-name ...`) so every harness runs the identical task set:

```bash
# Single-worker sawtooth kiln (pure harness apples-to-apples)
PYTHONPATH="$HOME/kiln/bench" \
KILN_LINUX_BIN="$HOME/kiln/target/release/kiln" \
KILN_BASE_URL="http://host.docker.internal:8000/v1" \
KILN_MAX_WALL_S=480 \
harbor run \
  --dataset terminal-bench@2.0 \
  --agent-import-path harbor_adapter.kiln_agent:KilnHarborAgent \
  --model DeepSeek-V4.1-Flash \
  --n-tasks 25 \
  --n-concurrent 4 \
  --env docker

# Optional: kiln + fresh-context adversarial Breaker pass
PYTHONPATH="$HOME/kiln/bench" \
KILN_LINUX_BIN="$HOME/kiln/target/release/kiln" \
KILN_BASE_URL="http://host.docker.internal:8000/v1" \
harbor run \
  --dataset terminal-bench@2.0 \
  --agent-import-path harbor_adapter.kiln_agent:KilnBreakerHarborAgent \
  --model DeepSeek-V4.1-Flash \
  --n-tasks 25 \
  --n-concurrent 4 \
  --env docker
```

*(On Linux Docker, pass `--add-host=host.docker.internal:host-gateway` or set `KILN_BASE_URL=http://<llm-hub-tailscale-ip>:8000/v1`.)*

---

## 3. Run Standard Harnesses on the Exact Same `DeepSeek-V4.1-Flash`

### A. `mini-SWE-agent` (Harbor Built-In, OpenAI-Compatible)

```bash
OPENAI_BASE_URL="http://llm-hub:8000/v1" \
OPENAI_API_KEY="local" \
harbor run \
  --dataset terminal-bench@2.0 \
  --agent mini-swe-agent \
  --model openai/DeepSeek-V4.1-Flash \
  --n-tasks 25 \
  --n-concurrent 4 \
  --env docker
```

### B. `claude-code` on Local `DeepSeek-V4.1-Flash` (via LiteLLM Anthropic→OpenAI Shim, `$0`)

Claude Code speaks the Anthropic `/v1/messages` API. Start a local LiteLLM proxy pointing at `llm-hub`:

```bash
cat <<'EOF' > /tmp/litellm_ds41.yaml
model_list:
  - model_name: claude-sonnet-4-5
    litellm_params:
      model: openai/DeepSeek-V4.1-Flash
      api_base: http://llm-hub:8000/v1
      api_key: local
EOF

uvx --from 'litellm[proxy]' litellm --config /tmp/litellm_ds41.yaml --port 4000
```

Then run Harbor’s built-in `claude-code` agent pointed at the proxy:

```bash
ANTHROPIC_BASE_URL="http://host.docker.internal:4000" \
ANTHROPIC_API_KEY="local" \
harbor run \
  --dataset terminal-bench@2.0 \
  --agent claude-code \
  --model anthropic/claude-sonnet-4-5 \
  --n-tasks 25 \
  --n-concurrent 4 \
  --env docker
```

---

## 4. Comparing Results (Free Frontier Reference Too)

Harbor writes structured `jobs/<timestamp>/result.json` summaries with resolution rate, input/output tokens, and wall-clock time. You get **two** comparisons for `$0`:
1. **Pure Harness Delta (Same Model):** `kiln` vs `mini-SWE-agent` vs `claude-code`, all on `DeepSeek-V4.1-Flash`.
2. **Frontier Pareto Check:** Compare your local `$0` scores against Harbor Hub’s published Terminal-Bench 2.0 leaderboard for Claude Code + Opus/Sonnet and Codex + GPT-5.
