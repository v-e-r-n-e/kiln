"""Harbor `BaseInstalledAgent` adapter for `kiln`.

Allows running `kiln` head-to-head against Claude Code, Codex, OpenHands, and
mini-SWE-agent on Terminal-Bench 2.0 (and any Harbor Hub dataset) using the
exact same local model (`DeepSeek-V4.1-Flash` @ `http://llm-hub:8000/v1`).

Usage:
    PYTHONPATH=/path/to/kiln/bench \\
    KILN_BASE_URL=http://llm-hub:8000/v1 \\
    KILN_LINUX_BIN=/path/to/kiln-linux-x86_64 \\
    harbor run \\
      --dataset terminal-bench@2.0 \\
      --agent-import-path harbor_adapter.kiln_agent:KilnHarborAgent \\
      --model DeepSeek-V4.1-Flash \\
      --env docker
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class KilnHarborAgent(BaseInstalledAgent):
    """Single-worker sawtooth `kiln` agent running inside Harbor's container."""

    # Freehand-style KV-preserving high context: resets only on 3-strike tunneling or 128k cap.
    # High cumulative token cap (20M) avoids cutting off long KV-cached runs unfairly vs claude-code.
    USE_BREAKER: bool = False
    MAX_EPOCHS: int = 4
    MAX_TURNS: int = 60
    MAX_EPOCH_TOKENS: int = 128000
    MAX_TOTAL_TOKENS: int = 20_000_000

    @staticmethod
    def name() -> str:
        return "kiln"

    async def install(self, environment: BaseEnvironment) -> None:
        """Install the static Linux `kiln` binary into `/usr/local/bin/kiln` inside the container."""
        # 1. Fast path: already installed in container image
        check = await self.exec_as_root(environment, command="command -v kiln || true")
        if (getattr(check, "stdout", "") or "").strip():
            return

        # 2. Preferred offline path: upload prebuilt Linux binary from host ($KILN_LINUX_BIN)
        linux_bin = os.environ.get("KILN_LINUX_BIN", "").strip()
        if linux_bin and Path(linux_bin).is_file():
            await environment.upload_file(linux_bin, "/usr/local/bin/kiln")
            await self.exec_as_root(environment, command="chmod +x /usr/local/bin/kiln")
            return

        # 3. Fallback: download release binary if KILN_RELEASE_URL is set
        release_url = os.environ.get("KILN_RELEASE_URL", "").strip()
        if release_url:
            await self.exec_as_root(
                environment,
                command=(
                    f"curl -fsSL {shlex.quote(release_url)} -o /usr/local/bin/kiln "
                    "&& chmod +x /usr/local/bin/kiln"
                ),
            )
            return

        raise RuntimeError(
            "kiln binary not found in container. Set KILN_LINUX_BIN=/path/to/kiln (Linux x86_64/arm64) "
            "or KILN_RELEASE_URL before running Harbor. See bench/harbor_adapter/README.md."
        )

    def _resolve_model_and_url(self) -> tuple[str, str]:
        raw_model = (
            getattr(self, "model_name", None)
            or os.environ.get("KILN_MODEL")
            or "DeepSeek-V4.1-Flash"
        )
        # Strip Harbor/LiteLLM provider prefix if present (e.g. "openai/DeepSeek-V4.1-Flash")
        if "/" in raw_model and raw_model.split("/", 1)[0] in {"openai", "local", "vllm", "flare", "hosted_vllm"}:
            model = raw_model.split("/", 1)[1]
        else:
            model = raw_model

        base_url = (
            os.environ.get("KILN_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://host.docker.internal:8000/v1"
        )
        return model, base_url

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Stage a kiln project pointing at the live container workspace and execute kiln."""
        model, base_url = self._resolve_model_and_url()
        max_wall_s = int(os.environ.get("KILN_MAX_WALL_S", "900"))
        cmd_timeout = int(os.environ.get("KILN_CMD_TIMEOUT", "120"))

        # Capture the container's real starting directory (usually /app) so kiln works directly there
        pwd_res = await self.exec_as_agent(environment, command="pwd")
        task_workdir = (getattr(pwd_res, "stdout", "") or "/app").strip().splitlines()[-1] or "/app"

        proj = "/tmp/kiln-harbor-task"
        spec_md = (
            "# Terminal-Bench Task Specification\n\n"
            f"**Live Task Directory:** `{task_workdir}`\n\n"
            "## Task Instruction\n\n"
            f"{instruction.strip()}\n"
        )

        agents_md = (
            "# AGENTS.md — Live Container Execution Rules\n\n"
            f"- Start by running `cd {task_workdir}` and inspecting the existing files and tools.\n"
            "- Make all required changes directly in the live container filesystem.\n"
            "- Put temporary test binaries, scratch scripts, and build probes in `/tmp` so you NEVER leave extra untracked files in the task directory.\n"
            "- Verify every requirement thoroughly with real commands, then stop immediately.\n"
        )

        # Stage inputs cleanly inside the container using quoted heredocs (zero artificial DONE.md check)
        stage_cmd = f"""
set -euo pipefail
rm -rf {shlex.quote(proj)}
mkdir -p {shlex.quote(proj)}/inputs/checks {shlex.quote(proj)}/artifacts
cat <<'__KILN_SPEC_EOF__' > {shlex.quote(proj)}/inputs/spec.md
{spec_md}
__KILN_SPEC_EOF__
cat <<'__KILN_AGENTS_EOF__' > {shlex.quote(proj)}/inputs/AGENTS.md
{agents_md}
__KILN_AGENTS_EOF__
"""
        await self.exec_as_agent(environment, command=stage_cmd)

        kiln_args = [
            "kiln", "run", proj,
            "--sandbox", "local",
            "--live-workspace",
            "--base-url", base_url,
            "-m", model,
            "--rounds", "1",
            "-n", "1",
            "-j", "1",
            "--no-judge",
            "--max-epochs", str(self.MAX_EPOCHS),
            "--max-turns", str(self.MAX_TURNS),
            "--max-epoch-tokens", str(self.MAX_EPOCH_TOKENS),
            "--max-total-tokens", str(self.MAX_TOTAL_TOKENS),
            "--max-batch-tokens", str(self.MAX_TOTAL_TOKENS + 200000),
            "--max-wall-s", str(max_wall_s),
            "--cmd-timeout", str(cmd_timeout),
            "--max-output-lines", "120",
            "--max-output-chars", "8000",
            "--json",
            "--quiet",
        ]
        if self.USE_BREAKER:
            kiln_args.append("--breaker")

        api_key = os.environ.get("KILN_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        env_prefix = f"OPENAI_API_KEY={shlex.quote(api_key)} " if api_key else ""
        # Use `|| true` so Harbor still runs its official verifier even if DONE.md wasn't written
        run_cmd = (
            f"{env_prefix}{shlex.join(kiln_args)} "
            f"> {shlex.quote(proj)}/kiln_summary.json "
            f"2> {shlex.quote(proj)}/kiln_stderr.log || true"
        )

        await self.exec_as_agent(environment, command=run_cmd)

        # Parse kiln summary JSON back into Harbor's AgentContext for exact token accounting
        read_res = await self.exec_as_agent(
            environment, command=f"cat {shlex.quote(proj)}/kiln_summary.json 2>/dev/null || true"
        )
        raw_json = (getattr(read_res, "stdout", "") or "").strip()
        if raw_json:
            try:
                data: dict[str, Any] = json.loads(raw_json)
                prompt_tok = 0
                cache_tok = 0
                comp_tok = 0
                for rd in data.get("rounds") or []:
                    for r in rd.get("runs") or []:
                        prompt_tok += int(r.get("prompt_tokens") or 0)
                        cache_tok += int(r.get("cached_tokens") or 0)
                        comp_tok += int(r.get("completion_tokens") or 0)
                if hasattr(context, "n_input_tokens"):
                    context.n_input_tokens = prompt_tok
                if hasattr(context, "n_cache_tokens") and cache_tok > 0:
                    context.n_cache_tokens = cache_tok
                if hasattr(context, "n_output_tokens"):
                    context.n_output_tokens = comp_tok
                if hasattr(context, "metadata") and isinstance(context.metadata, dict):
                    context.metadata["kiln_batch_id"] = data.get("batch_id")
                    context.metadata["kiln_total_tokens"] = data.get("total_tokens")
                    context.metadata["kiln_duration_s"] = data.get("duration_s")
            except Exception:
                pass


class KilnBreakerHarborAgent(KilnHarborAgent):
    """Sawtooth `kiln` + fresh-context adversarial Breaker pass inside Harbor."""

    USE_BREAKER: bool = True

    @staticmethod
    def name() -> str:
        return "kiln-breaker"
