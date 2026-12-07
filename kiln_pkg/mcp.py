"""Bash-native MCP bridge: host-side JSON-RPC 2.0 proxy + sandbox `mcp` CLI.

MCP servers run on the HOST (keeping credentials and network outside the OS sandbox).
Inside the sandbox, the agent sees ZERO extra JSON tool schemas — just a `mcp` CLI
on $PATH talking over a Unix domain socket:
    mcp servers
    mcp tools [server]
    mcp schema <server> <tool>
    mcp call <server> <tool> ['{"arg":"val"}']
"""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .teach import MCPServerConfig


MCP_PROTOCOL_VERSION = "2024-11-05"


class MCPError(RuntimeError):
    """Raised when an MCP server call fails."""


class StdioMCPClient:
    """Minimal JSON-RPC 2.0 client over stdio (newline-delimited JSON)."""

    def __init__(self, cfg: MCPServerConfig, timeout: int = 30) -> None:
        self.cfg = cfg
        self.timeout = timeout
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._next_id = 0
        self.tools: list[dict[str, Any]] = []

    def start(self) -> None:
        assert self.cfg.command
        env = os.environ.copy()
        env.update(self.cfg.env)
        self._proc = subprocess.Popen(
            [self.cfg.command, *self.cfg.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        # Handshake
        self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "kiln", "version": "0.1.0"},
            },
        )
        self._notify("notifications/initialized", {})
        res = self._request("tools/list", {})
        self.tools = list(res.get("tools") or [])

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self._proc or not self._proc.stdin:
            raise MCPError(f"MCP server {self.cfg.name} is not running")
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        with self._lock:
            self._proc.stdin.write(json.dumps(msg) + "\n")
            self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise MCPError(f"MCP server {self.cfg.name} is not running")
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            payload = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params,
            }
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()

            # Read lines until we get the matching JSON-RPC response ID.
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise MCPError(f"MCP server {self.cfg.name} closed stdout unexpectedly")
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") != req_id:
                    continue
                if "error" in msg and msg["error"]:
                    raise MCPError(f"{self.cfg.name} error: {msg['error']}")
                return msg.get("result") or {}

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._request("tools/call", {"name": tool_name, "arguments": arguments})

    def close(self) -> None:
        if self._proc:
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


class HttpMCPClient:
    """Minimal MCP Streamable-HTTP / JSON-RPC-over-HTTP client."""

    def __init__(self, cfg: MCPServerConfig, timeout: int = 30) -> None:
        self.cfg = cfg
        self.timeout = timeout
        self._lock = threading.Lock()
        self._next_id = 0
        self._session_id: str | None = None
        self.tools: list[dict[str, Any]] = []

    def start(self) -> None:
        self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "kiln", "version": "0.1.0"},
            },
        )
        res = self._request("tools/list", {})
        self.tools = list(res.get("tools") or [])

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self.cfg.url
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.cfg.headers,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        req = urllib.request.Request(
            self.cfg.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._session_id = sid
                ctype = resp.headers.get("Content-Type", "")
                raw_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:400]
            raise MCPError(f"HTTP {e.code} from {self.cfg.name}: {body}") from e
        except Exception as e:
            raise MCPError(f"HTTP MCP error ({self.cfg.name}): {e}") from e

        # Support both JSON and SSE data: frames
        msg: dict[str, Any] = {}
        if "text/event-stream" in ctype:
            for line in raw_text.splitlines():
                if line.startswith("data:"):
                    chunk = line[5:].strip()
                    if chunk:
                        try:
                            parsed = json.loads(chunk)
                            if parsed.get("id") == req_id or "result" in parsed or "error" in parsed:
                                msg = parsed
                        except json.JSONDecodeError:
                            pass
        else:
            msg = json.loads(raw_text)

        if "error" in msg and msg["error"]:
            raise MCPError(f"{self.cfg.name} error: {msg['error']}")
        return msg.get("result") or {}

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._request("tools/call", {"name": tool_name, "arguments": arguments})

    def close(self) -> None:
        pass


class MCPProxy:
    """Host-side Unix domain socket server bridging sandbox `mcp` CLI to MCP servers."""

    def __init__(self, configs: list[MCPServerConfig], socket_path: Path) -> None:
        self.configs = configs
        self.socket_path = socket_path.resolve()
        self.clients: dict[str, StdioMCPClient | HttpMCPClient] = {}
        self.startup_errors: dict[str, str] = {}
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        for cfg in self.configs:
            client: StdioMCPClient | HttpMCPClient = (
                StdioMCPClient(cfg) if cfg.command else HttpMCPClient(cfg)
            )
            try:
                client.start()
                self.clients[cfg.name] = client
            except Exception as e:
                self.startup_errors[cfg.name] = str(e)
                try:
                    client.close()
                except Exception:
                    pass

        if self.socket_path.exists():
            self.socket_path.unlink()
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)

        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.socket_path))
        self._sock.listen(16)
        self._sock.settimeout(0.5)

        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def summary_lines(self) -> list[str]:
        """Compact 1-line-per-server index for the fresh epoch seed (zero schema bloat)."""
        lines: list[str] = []
        for name, client in sorted(self.clients.items()):
            tool_names = ", ".join(str(t.get("name", "")) for t in client.tools) or "(no tools)"
            lines.append(f"- {name}: {tool_names}")
        for name, err in sorted(self.startup_errors.items()):
            lines.append(f"- {name}: [unavailable: {err[:80]}]")
        return lines

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            data = b""
            while not data.endswith(b"\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            if not data:
                return
            req = json.loads(data.decode("utf-8", errors="replace"))
            resp = self._dispatch(req)
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except Exception as e:
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(e)}) + "\n").encode("utf-8"))
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        action = req.get("action")
        if action == "servers":
            return {
                "ok": True,
                "servers": sorted(self.clients.keys()),
                "errors": self.startup_errors,
            }
        if action == "tools":
            srv = req.get("server")
            targets = [srv] if srv else sorted(self.clients.keys())
            out: dict[str, list[dict[str, str]]] = {}
            for name in targets:
                if name not in self.clients:
                    return {"ok": False, "error": f"Unknown MCP server: {name}"}
                out[name] = [
                    {
                        "name": str(t.get("name", "")),
                        "description": str(t.get("description", ""))[:200],
                    }
                    for t in self.clients[name].tools
                ]
            return {"ok": True, "tools": out}
        if action == "schema":
            srv = req.get("server")
            tool = req.get("tool")
            if srv not in self.clients:
                return {"ok": False, "error": f"Unknown MCP server: {srv}"}
            for t in self.clients[srv].tools:
                if t.get("name") == tool:
                    return {"ok": True, "schema": t}
            return {"ok": False, "error": f"Unknown tool '{tool}' on server '{srv}'"}
        if action == "call":
            srv = req.get("server")
            tool = req.get("tool")
            args = req.get("arguments") or {}
            if srv not in self.clients:
                return {"ok": False, "error": f"Unknown MCP server: {srv}"}
            result = self.clients[srv].call_tool(str(tool), args)
            return {"ok": True, "result": result}
        return {"ok": False, "error": f"Unknown action: {action}"}

    def close(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
        for client in self.clients.values():
            client.close()
        self.clients.clear()
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass


MCP_CLI_SCRIPT = """#!/usr/bin/env python3
import json
import os
import socket
import sys


def rpc(payload):
    sock_path = os.environ.get("KILN_MCP_SOCKET")
    if not sock_path:
        print("error: KILN_MCP_SOCKET is not configured", file=sys.stderr)
        sys.exit(2)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(60)
    s.connect(sock_path)
    s.sendall((json.dumps(payload) + "\\n").encode("utf-8"))
    chunks = []
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
        if chunk.endswith(b"\\n"):
            break
    s.close()
    resp = json.loads(b"".join(chunks).decode("utf-8", errors="replace"))
    if not resp.get("ok"):
        print("mcp error: " + str(resp.get("error", "unknown")), file=sys.stderr)
        sys.exit(1)
    return resp


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(
            "Usage:\\n"
            "  mcp servers\\n"
            "  mcp tools [server]\\n"
            "  mcp schema <server> <tool>\\n"
            "  mcp call <server> <tool> [json_args | stdin]"
        )
        return
    cmd = args[0]
    if cmd == "servers":
        res = rpc({"action": "servers"})
        for name in res.get("servers", []):
            print(name)
        for name, err in (res.get("errors") or {}).items():
            print(f"{name} (error: {err})", file=sys.stderr)
    elif cmd == "tools":
        srv = args[1] if len(args) > 1 else None
        res = rpc({"action": "tools", "server": srv})
        for sname, tlist in res.get("tools", {}).items():
            for t in tlist:
                desc = (t.get("description") or "").replace("\\n", " ")
                print(f"{sname}.{t['name']}: {desc}")
    elif cmd == "schema":
        if len(args) < 3:
            print("Usage: mcp schema <server> <tool>", file=sys.stderr)
            sys.exit(2)
        res = rpc({"action": "schema", "server": args[1], "tool": args[2]})
        print(json.dumps(res["schema"], indent=2))
    elif cmd == "call":
        if len(args) < 3:
            print("Usage: mcp call <server> <tool> [json_args]", file=sys.stderr)
            sys.exit(2)
        raw = args[3] if len(args) > 3 else (sys.stdin.read().strip() if not sys.stdin.isatty() else "{}")
        tool_args = json.loads(raw) if raw else {}
        res = rpc({"action": "call", "server": args[1], "tool": args[2], "arguments": tool_args})
        result = res.get("result") or {}
        content = result.get("content")
        if isinstance(content, list) and content:
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    print(item.get("text", ""))
                else:
                    print(json.dumps(item))
        else:
            print(json.dumps(result, indent=2))
        if result.get("isError"):
            sys.exit(1)
    else:
        print(f"Unknown mcp subcommand: {cmd}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
"""


def write_mcp_cli(bin_dir: Path) -> Path:
    """Install the tiny `mcp` CLI executable into a sandbox-visible bin/ directory."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    cli_path = bin_dir / "mcp"
    cli_path.write_text(MCP_CLI_SCRIPT, encoding="utf-8")
    cli_path.chmod(cli_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return cli_path
