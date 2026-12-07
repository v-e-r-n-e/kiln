"""Unit and integration tests for kiln (no live API needed)."""

from __future__ import annotations

import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kiln_pkg.batch import run_batch
from kiln_pkg.cli import main as cli_main
from kiln_pkg.llm import LLMResponse, ToolCall
from kiln_pkg.runner import RunConfig, run_single
from kiln_pkg.sandbox import Sandbox, truncate_and_spill


class FakeLLM:
    """Deterministic scripted LLM for testing sawtooth resets, verification gates, and Best-of-N."""

    def __init__(self, script: list[LLMResponse], model: str = "fake-model") -> None:
        self.model = model
        self._script = list(script)
        self.calls: list[list[dict]] = []

    def chat(self, messages, tools=None, temperature=None, max_tokens=None) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._script:
            return LLMResponse(content="done", tool_calls=[], prompt_tokens=100, completion_tokens=10, total_tokens=110, raw_message={"role": "assistant", "content": "done"})
        return self._script.pop(0)


def _tool_resp(cmd: str, prompt_tokens: int = 500, completion_tokens: int = 50) -> LLMResponse:
    tc = ToolCall(id="call_1", name="bash", arguments={"command": cmd}, raw_arguments=json.dumps({"command": cmd}))
    return LLMResponse(
        content="",
        tool_calls=[tc],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        raw_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": tc.raw_arguments}}
            ],
        },
    )


def _done_resp(text: str = "done", prompt_tokens: int = 500, completion_tokens: int = 20) -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=[],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        raw_message={"role": "assistant", "content": text},
    )


class TestKiln(unittest.TestCase):
    def test_truncate_and_spill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spill = Path(td) / "001.log"
            big = "\n".join(f"line-{i}" for i in range(200))
            out, trunc, nlines, nbytes = truncate_and_spill(big, spill, "/work/.kiln/out/001.log", max_lines=20, max_chars=2000)
            self.assertTrue(trunc)
            self.assertEqual(nlines, 200)
            self.assertEqual(spill.read_text(encoding="utf-8"), big)
            self.assertIn("line-0", out)
            self.assertIn("line-199", out)
            self.assertIn("/work/.kiln/out/001.log", out)

    def test_sandbox_ro_inputs_and_cwd_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "inputs"
            inp.mkdir()
            (inp / "spec.md").write_text("immutable spec\n", encoding="utf-8")

            run_dir = root / "run-01"
            sb = Sandbox(
                backend="local",
                inputs_dir=inp,
                work_dir=run_dir / "work",
                artifacts_dir=run_dir / "artifacts",
            )
            sb.start()
            try:
                # Try mutating read-only inputs snapshot -> must fail!
                r_ro = sb.exec('echo hacked >> "$KILN_INPUTS/spec.md"')
                self.assertNotEqual(r_ro.exit_code, 0)
                self.assertEqual((inp / "spec.md").read_text(encoding="utf-8"), "immutable spec\n")

                # cwd persists across exec calls
                sb.exec("mkdir -p sub && cd sub")
                r_pwd = sb.exec("pwd")
                self.assertEqual(r_pwd.exit_code, 0)
                self.assertTrue(r_pwd.output.strip().endswith("/sub"))

                # Secrets stripped from env
                r_env = sb.exec('echo "KEY=${VENICE_API_KEY:-unset}"')
                self.assertIn("KEY=unset", r_env.output)
            finally:
                sb.close()

    def test_sawtooth_reset_and_verification_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            checks = proj / "inputs" / "checks"
            checks.mkdir(parents=True)
            (proj / "inputs" / "spec.md").write_text("Write '42' to artifacts/answer.txt\n", encoding="utf-8")
            chk = checks / "01_check.sh"
            chk.write_text('#!/usr/bin/env bash\nset -e\ntest "$(cat "$KILN_ARTIFACTS/answer.txt")" = "42"\n', encoding="utf-8")
            chk.chmod(chk.stat().st_mode | stat.S_IXUSR)

            # Turn 1 writes wrong answer and hits epoch cap -> triggers sawtooth reset!
            # Epoch 2 declares done -> fails check -> Epoch 3 fixes it and passes!
            llm = FakeLLM(
                [
                    _tool_resp('echo 99 > "$KILN_ARTIFACTS/answer.txt"', prompt_tokens=1200, completion_tokens=100),
                    _done_resp("done"),
                    _tool_resp('echo 42 > "$KILN_ARTIFACTS/answer.txt"', prompt_tokens=400, completion_tokens=50),
                    _done_resp("fixed"),
                ]
            )
            cfg = RunConfig(
                sandbox="local",
                max_epochs=4,
                max_epoch_tokens=1000,  # Force sawtooth reset right after turn 1
                breaker=False,
            )
            res = run_single("run-01", proj / "inputs", proj / "runs" / "b1" / "run-01", llm, cfg)
            self.assertEqual(res.status, "passed")
            self.assertEqual(res.epochs, 3)
            self.assertTrue(res.all_checks_passed)
            self.assertEqual(res.checks_passed, 1)
            # Confirm fresh context on epoch 2 had only 2 messages (system + fresh seed), not epoch 1 history!
            self.assertEqual(len(llm.calls[1]), 2)
            self.assertIn("EPOCH 2", llm.calls[1][1]["content"])
            # Confirm epoch 3 received verification failure feedback.
            self.assertIn("CHECK FAILED: 01_check.sh", llm.calls[2][1]["content"])

    def test_best_of_n_parallel_and_judge_and_promote(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            checks = proj / "inputs" / "checks"
            checks.mkdir(parents=True)
            (proj / "inputs" / "spec.md").write_text("Write greeting to artifacts/out.txt\n", encoding="utf-8")
            chk = checks / "01_check.sh"
            chk.write_text('#!/usr/bin/env bash\nset -e\ngrep -q hello "$KILN_ARTIFACTS/out.txt"\n', encoding="utf-8")
            chk.chmod(chk.stat().st_mode | stat.S_IXUSR)

            def factory(idx: int):
                if idx == 1:
                    # Fails check
                    return FakeLLM([_tool_resp('echo nope > "$KILN_ARTIFACTS/out.txt"'), _done_resp()], model="fake")
                if idx == 2:
                    return FakeLLM([_tool_resp('echo "hello v2" > "$KILN_ARTIFACTS/out.txt"'), _done_resp()], model="fake")
                return FakeLLM([_tool_resp('echo "hello v3 clean" > "$KILN_ARTIFACTS/out.txt"'), _done_resp()], model="fake")

            judge_json = json.dumps(
                {
                    "best_run": "run-03",
                    "ranking": ["run-03", "run-02"],
                    "scores": {"run-03": 9.5, "run-02": 8.0},
                    "rationale": "run-03 is cleaner.",
                }
            )
            judge_llm = FakeLLM([_done_resp(judge_json)], model="fake-judge")

            cfg = RunConfig(sandbox="local", max_epochs=2)
            summary = run_batch(
                project_dir=proj,
                llm_factory=factory,
                config=cfg,
                n_runs=3,
                concurrency=3,
                use_judge=True,
                judge_llm=judge_llm,
                quiet=True,
            )
            self.assertEqual(summary.best_run, "run-03")
            self.assertEqual(summary.runs[0].run_id, "run-03")
            self.assertEqual(summary.runs[-1].run_id, "run-01")
            self.assertEqual(summary.runs[-1].status, "failed")

            # Promote winner via CLI and confirm artifacts/ matches run-03
            rc = cli_main(["promote", str(proj), f"{summary.batch_id}/run-03"])
            self.assertEqual(rc, 0)
            self.assertEqual((proj / "artifacts" / "out.txt").read_text(encoding="utf-8").strip(), "hello v3 clean")

    def test_agents_md_skills_and_mcp_stdio_bridge(self) -> None:
        import os

        fake_mcp_server = '''import json, os, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "demo", "version": "1.0"}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "greet", "description": "Return a signed greeting", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}]}}
    elif method == "tools/call":
        args = (msg.get("params") or {}).get("arguments") or {}
        secret = os.environ.get("HOST_ONLY_SECRET", "")
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"hi {args.get('name')} [{secret}]"}]}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
'''

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "proj"
            checks = proj / "inputs" / "checks"
            checks.mkdir(parents=True)
            (proj / "inputs" / "spec.md").write_text("Use the demo MCP server and greet-skill.\n", encoding="utf-8")
            (proj / "inputs" / "AGENTS.md").write_text("Always prefer concise single-line outputs.\n", encoding="utf-8")

            # External skills directory (simulating --skills-dir ~/.claude/skills)
            ext_skills = root / "ext-skills" / "greet-skill"
            ext_skills.mkdir(parents=True)
            (ext_skills / "SKILL.md").write_text(
                "---\nname: greet-skill\ndescription: >\n  Standard greeting format for verne.\n---\n# Body\nUse mcp call demo greet.\n",
                encoding="utf-8",
            )

            # Minimal real stdio MCP server script
            srv_script = root / "demo_mcp.py"
            srv_script.write_text(fake_mcp_server, encoding="utf-8")

            old_env = os.environ.get("KILN_TEST_MCP_SECRET")
            os.environ["KILN_TEST_MCP_SECRET"] = "topsecret-42"
            try:
                (proj / "inputs" / "mcp.json").write_text(
                    json.dumps(
                        {
                            "mcpServers": {
                                "demo": {
                                    "command": sys.executable,
                                    "args": [str(srv_script)],
                                    "env": {"HOST_ONLY_SECRET": "${KILN_TEST_MCP_SECRET}"},
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )

                chk = checks / "01_verify.sh"
                chk.write_text(
                    '#!/usr/bin/env bash\nset -e\n'
                    'grep -q "hi verne \\[topsecret-42\\]" "$KILN_ARTIFACTS/out.txt"\n'
                    'grep -q "SANDBOX_SECRET=unset" "$KILN_ARTIFACTS/env.txt"\n',
                    encoding="utf-8",
                )
                chk.chmod(chk.stat().st_mode | stat.S_IXUSR)

                from kiln_pkg.teach import load_teaching_bundle

                teaching = load_teaching_bundle(
                    proj,
                    proj / "inputs",
                    extra_skills_dirs=[root / "ext-skills"],
                )
                self.assertIn("concise single-line", teaching.agents_md)
                self.assertEqual([s.name for s in teaching.skills], ["greet-skill"])
                self.assertEqual(teaching.skills[0].description, "Standard greeting format for verne.")

                llm = FakeLLM(
                    [
                        _tool_resp(
                            'cat "$KILN_INPUTS/skills/greet-skill/SKILL.md" >/dev/null '
                            '&& mcp tools demo >/dev/null '
                            '&& mcp schema demo greet >/dev/null '
                            '&& mcp call demo greet \'{"name":"verne"}\' > "$KILN_ARTIFACTS/out.txt" '
                            '&& echo "SANDBOX_SECRET=${KILN_TEST_MCP_SECRET:-unset}" > "$KILN_ARTIFACTS/env.txt"'
                        ),
                        _done_resp("done"),
                    ]
                )
                cfg = RunConfig(sandbox="auto", max_epochs=2)
                summary = run_batch(
                    project_dir=proj,
                    llm_factory=lambda _: llm,
                    config=cfg,
                    n_runs=1,
                    concurrency=1,
                    use_judge=False,
                    quiet=True,
                    teaching=teaching,
                )
                self.assertEqual(summary.runs[0].status, "passed")
                seed_msg = llm.calls[0][1]["content"]
                self.assertIn("## AGENTS.md", seed_msg)
                self.assertIn("greet-skill: Standard greeting format for verne.", seed_msg)
                self.assertIn("- demo: greet", seed_msg)
            finally:
                if old_env is None:
                    os.environ.pop("KILN_TEST_MCP_SECRET", None)
                else:
                    os.environ["KILN_TEST_MCP_SECRET"] = old_env

    def test_spec_draft_and_refine_loop(self) -> None:
        from kiln_pkg.specgen import generate_or_refine_spec

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "slugger"
            draft_json = json.dumps(
                {
                    "spec_md": "# Slug CLI\nCreate `artifacts/slug.py` that lowercases and replaces spaces with hyphens.",
                    "checks": [
                        {
                            "filename": "01_slug.sh",
                            "content": '#!/usr/bin/env bash\nset -e\ntest "$(python3 "$KILN_ARTIFACTS/slug.py" "Hello World")" = "hello-world"\n',
                        }
                    ],
                    "summary": "Drafted initial slug CLI spec and check.",
                }
            )
            refine_json = json.dumps(
                {
                    "spec_md": "# Slug CLI\nCreate `artifacts/slug.py` that lowercases, replaces spaces with hyphens, and strips punctuation.",
                    "checks": [
                        {
                            "filename": "01_slug.sh",
                            "content": '#!/usr/bin/env bash\nset -e\ntest "$(python3 "$KILN_ARTIFACTS/slug.py" "Hello, World!")" = "hello-world"\n',
                        }
                    ],
                    "summary": "Added punctuation stripping requirement.",
                }
            )
            llm = FakeLLM([_done_resp(draft_json), _done_resp(refine_json)])

            r1 = generate_or_refine_spec(proj, "Build a slug CLI", llm)
            self.assertTrue(r1.spec_path.is_file())
            self.assertEqual(len(r1.check_paths), 1)
            self.assertIn("Mode: DRAFT", llm.calls[0][1]["content"])

            r2 = generate_or_refine_spec(proj, "Also strip punctuation", llm)
            self.assertIn("Mode: REFINE", llm.calls[1][1]["content"])
            self.assertIn("Existing inputs/spec.md", llm.calls[1][1]["content"])
            self.assertIn("strips punctuation", r2.spec_path.read_text(encoding="utf-8"))

    def test_distill_with_self_check_repair(self) -> None:
        from kiln_pkg.specgen import distill_spec_from_artifact

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "upper.py"
            src.write_text("import sys\nprint(' '.join(sys.argv[1:]).upper())\n", encoding="utf-8")
            proj = root / "upper-kiln"

            # First distilled check intentionally fails on original artifact -> auto-repaired on pass 2!
            bad_check = json.dumps(
                {
                    "spec_md": "# Upper CLI\nCreate `artifacts/upper.py` that uppercases argv.",
                    "checks": [
                        {
                            "filename": "01_contract.sh",
                            "content": '#!/usr/bin/env bash\nset -e\ntest "$(python3 "$KILN_ARTIFACTS/upper.py" hi)" = "WRONG"\n',
                        }
                    ],
                    "summary": "Initial distill.",
                }
            )
            fixed_check = json.dumps(
                {
                    "spec_md": "# Upper CLI\nCreate `artifacts/upper.py` that uppercases argv joined by spaces.",
                    "checks": [
                        {
                            "filename": "01_contract.sh",
                            "content": '#!/usr/bin/env bash\nset -e\ntest "$(python3 "$KILN_ARTIFACTS/upper.py" hello world)" = "HELLO WORLD"\n',
                        }
                    ],
                    "summary": "Repaired contract check.",
                }
            )
            llm = FakeLLM([_done_resp(bad_check), _done_resp(fixed_check)])

            res = distill_spec_from_artifact(src, proj, llm, verify_against_source=True)
            self.assertTrue(res.self_check_passed)
            self.assertEqual(len(llm.calls), 2)
            self.assertIn("HELLO WORLD", (proj / "inputs" / "checks" / "01_contract.sh").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
