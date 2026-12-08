//! Async Tokio Unix-socket MCP proxy (0% idle CPU via kqueue/epoll) + sandbox `mcp` CLI.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use reqwest::Client;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{oneshot, Mutex};

use crate::teach::MCPServerConfig;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

enum MCPClientKind {
    Stdio(StdioMCP),
    Http(HttpMCP),
}

struct StdioMCP {
    name: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    tools: Vec<Value>,
}

impl StdioMCP {
    async fn start(cfg: &MCPServerConfig) -> Result<Self> {
        let cmd_str = cfg.command.as_deref().ok_or_else(|| anyhow!("missing command"))?;
        let mut cmd = Command::new(cmd_str);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
        let stdout = BufReader::new(child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?);

        let mut s = Self {
            name: cfg.name.clone(),
            child,
            stdin,
            stdout,
            next_id: 0,
            tools: Vec::new(),
        };
        s.request(
            "initialize",
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "kiln", "version": "0.2.0"}
            }),
        )
        .await?;
        s.notify("notifications/initialized", json!({})).await?;
        let listed = s.request("tools/list", json!({})).await?;
        s.tools = listed
            .get("tools")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(s)
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let line = json!({"jsonrpc": "2.0", "method": method, "params": params}).to_string() + "\n";
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next_id += 1;
        let req_id = self.next_id;
        let line = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params
        })
        .to_string()
            + "\n";
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;

        let mut buf = String::new();
        loop {
            buf.clear();
            let n = tokio::time::timeout(Duration::from_secs(30), self.stdout.read_line(&mut buf))
                .await
                .map_err(|_| anyhow!("MCP server {} timed out", self.name))??;
            if n == 0 {
                bail!("MCP server {} closed stdout unexpectedly", self.name);
            }
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if msg.get("id").and_then(|v| v.as_u64()) != Some(req_id) {
                continue;
            }
            if let Some(err) = msg.get("error") {
                if !err.is_null() {
                    bail!("{} error: {}", self.name, err);
                }
            }
            return Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})));
        }
    }

    async fn shutdown(&mut self) {
        let _ = self.child.kill().await;
    }
}

struct HttpMCP {
    name: String,
    url: String,
    headers: BTreeMap<String, String>,
    http: Client,
    session_id: Option<String>,
    next_id: u64,
    tools: Vec<Value>,
}

impl HttpMCP {
    async fn start(cfg: &MCPServerConfig) -> Result<Self> {
        let url = cfg.url.clone().ok_or_else(|| anyhow!("missing url"))?;
        let http = Client::builder().timeout(Duration::from_secs(30)).build()?;
        let mut s = Self {
            name: cfg.name.clone(),
            url,
            headers: cfg.headers.clone(),
            http,
            session_id: None,
            next_id: 0,
            tools: Vec::new(),
        };
        s.request(
            "initialize",
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "kiln", "version": "0.2.0"}
            }),
        )
        .await?;
        let listed = s.request("tools/list", json!({})).await?;
        s.tools = listed
            .get("tools")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(s)
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next_id += 1;
        let req_id = self.next_id;
        let payload = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params
        });
        let mut rb = self
            .http
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .json(&payload);
        for (k, v) in &self.headers {
            rb = rb.header(k, v);
        }
        if let Some(sid) = &self.session_id {
            rb = rb.header("Mcp-Session-Id", sid);
        }
        let resp = rb.send().await?;
        if let Some(sid) = resp.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()) {
            self.session_id = Some(sid.to_string());
        }
        let status = resp.status();
        let ctype = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let raw_text = resp.text().await?;
        if !status.is_success() {
            bail!("HTTP {} from {}: {}", status, self.name, &raw_text[..raw_text.len().min(300)]);
        }

        let mut msg = Value::Null;
        if ctype.contains("text/event-stream") {
            for line in raw_text.lines() {
                if let Some(rest) = line.strip_prefix("data:") {
                    if let Ok(v) = serde_json::from_str::<Value>(rest.trim()) {
                        if v.get("id").and_then(|x| x.as_u64()) == Some(req_id)
                            || v.get("result").is_some()
                            || v.get("error").is_some()
                        {
                            msg = v;
                        }
                    }
                }
            }
        } else {
            msg = serde_json::from_str(&raw_text)?;
        }

        if let Some(err) = msg.get("error") {
            if !err.is_null() {
                bail!("{} error: {}", self.name, err);
            }
        }
        Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})))
    }
}

struct ProxyState {
    clients: BTreeMap<String, Mutex<MCPClientKind>>,
    tools_cache: BTreeMap<String, Vec<Value>>,
    errors: BTreeMap<String, String>,
}

pub struct MCPProxy {
    pub socket_path: PathBuf,
    state: Arc<ProxyState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl MCPProxy {
    pub async fn start(configs: &[MCPServerConfig], socket_path: PathBuf) -> Result<Self> {
        let mut clients = BTreeMap::new();
        let mut tools_cache = BTreeMap::new();
        let mut errors = BTreeMap::new();

        for cfg in configs {
            let res = if cfg.command.is_some() {
                StdioMCP::start(cfg).await.map(|c| {
                    let tools = c.tools.clone();
                    (MCPClientKind::Stdio(c), tools)
                })
            } else {
                HttpMCP::start(cfg).await.map(|c| {
                    let tools = c.tools.clone();
                    (MCPClientKind::Http(c), tools)
                })
            };
            match res {
                Ok((client, tools)) => {
                    tools_cache.insert(cfg.name.clone(), tools);
                    clients.insert(cfg.name.clone(), Mutex::new(client));
                }
                Err(e) => {
                    errors.insert(cfg.name.clone(), e.to_string());
                }
            }
        }

        if socket_path.exists() {
            let _ = fs::remove_file(&socket_path);
        }
        if let Some(parent) = socket_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let listener = UnixListener::bind(&socket_path)?;
        let state = Arc::new(ProxyState {
            clients,
            tools_cache,
            errors,
        });
        let (tx, mut rx) = oneshot::channel::<()>();
        let st_clone = state.clone();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut rx => break,
                    accept_res = listener.accept() => {
                        match accept_res {
                            Ok((stream, _)) => {
                                let st = st_clone.clone();
                                tokio::spawn(async move {
                                    let _ = handle_conn(stream, st).await;
                                });
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
        });

        Ok(Self {
            socket_path,
            state,
            shutdown_tx: Some(tx),
        })
    }

    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for (name, tools) in &self.state.tools_cache {
            let tnames: Vec<&str> = tools
                .iter()
                .filter_map(|t| t.get("name").and_then(|v| v.as_str()))
                .collect();
            let joined = if tnames.is_empty() {
                "(no tools)".to_string()
            } else {
                tnames.join(", ")
            };
            lines.push(format!("- {}: {}", name, joined));
        }
        for (name, err) in &self.state.errors {
            lines.push(format!("- {}: [unavailable: {}]", name, &err[..err.len().min(80)]));
        }
        lines
    }

    pub fn server_names(&self) -> Vec<String> {
        self.state.clients.keys().cloned().collect()
    }

    pub async fn close(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        for (_, m) in &self.state.clients {
            let mut guard = m.lock().await;
            if let MCPClientKind::Stdio(ref mut s) = *guard {
                s.shutdown().await;
            }
        }
        let _ = fs::remove_file(&self.socket_path);
    }
}

async fn handle_conn(stream: UnixStream, state: Arc<ProxyState>) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line = String::new();
    reader.read_line(&mut line).await?;
    if line.trim().is_empty() {
        return Ok(());
    }
    let resp = match serde_json::from_str::<Value>(&line) {
        Ok(req) => dispatch(req, &state).await,
        Err(e) => json!({"ok": false, "error": e.to_string()}),
    };
    let out = resp.to_string() + "\n";
    write_half.write_all(out.as_bytes()).await?;
    Ok(())
}

async fn dispatch(req: Value, state: &ProxyState) -> Value {
    let action = req.get("action").and_then(|v| v.as_str()).unwrap_or("");
    match action {
        "servers" => json!({
            "ok": true,
            "servers": state.clients.keys().collect::<Vec<_>>(),
            "errors": state.errors,
        }),
        "tools" => {
            let srv = req.get("server").and_then(|v| v.as_str());
            let mut out = serde_json::Map::new();
            let targets: Vec<String> = match srv {
                Some(s) => {
                    if !state.tools_cache.contains_key(s) {
                        return json!({"ok": false, "error": format!("Unknown MCP server: {}", s)});
                    }
                    vec![s.to_string()]
                }
                None => state.tools_cache.keys().cloned().collect(),
            };
            for t in targets {
                let list: Vec<Value> = state.tools_cache[&t]
                    .iter()
                    .map(|tool| {
                        let name = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let desc = tool
                            .get("description")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .chars()
                            .take(200)
                            .collect::<String>();
                        json!({"name": name, "description": desc})
                    })
                    .collect();
                out.insert(t, Value::Array(list));
            }
            json!({"ok": true, "tools": out})
        }
        "schema" => {
            let srv = req.get("server").and_then(|v| v.as_str()).unwrap_or("");
            let tool_name = req.get("tool").and_then(|v| v.as_str()).unwrap_or("");
            let Some(tools) = state.tools_cache.get(srv) else {
                return json!({"ok": false, "error": format!("Unknown MCP server: {}", srv)});
            };
            for t in tools {
                if t.get("name").and_then(|v| v.as_str()) == Some(tool_name) {
                    return json!({"ok": true, "schema": t});
                }
            }
            json!({"ok": false, "error": format!("Unknown tool '{}' on server '{}'", tool_name, srv)})
        }
        "call" => {
            let srv = req.get("server").and_then(|v| v.as_str()).unwrap_or("");
            let tool_name = req.get("tool").and_then(|v| v.as_str()).unwrap_or("");
            let args = req.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let Some(client_mutex) = state.clients.get(srv) else {
                return json!({"ok": false, "error": format!("Unknown MCP server: {}", srv)});
            };
            let mut guard = client_mutex.lock().await;
            let res = match &mut *guard {
                MCPClientKind::Stdio(s) => {
                    s.request("tools/call", json!({"name": tool_name, "arguments": args}))
                        .await
                }
                MCPClientKind::Http(h) => {
                    h.request("tools/call", json!({"name": tool_name, "arguments": args}))
                        .await
                }
            };
            match res {
                Ok(val) => json!({"ok": true, "result": val}),
                Err(e) => json!({"ok": false, "error": e.to_string()}),
            }
        }
        _ => json!({"ok": false, "error": format!("Unknown action: {}", action)}),
    }
}

const MCP_CLI_SCRIPT: &str = r#"#!/usr/bin/env python3
import json, os, socket, sys

def rpc(payload):
    sock_path = os.environ.get("KILN_MCP_SOCKET")
    if not sock_path:
        print("error: KILN_MCP_SOCKET is not configured", file=sys.stderr)
        sys.exit(2)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(60)
    s.connect(sock_path)
    s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
    chunks = []
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
        if chunk.endswith(b"\n"):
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
        print("Usage:\n  mcp servers\n  mcp tools [server]\n  mcp schema <server> <tool>\n  mcp call <server> <tool> [json_args | stdin]")
        return
    cmd = args[0]
    if cmd == "servers":
        res = rpc({"action": "servers"})
        for name in res.get("servers", []):
            print(name)
    elif cmd == "tools":
        srv = args[1] if len(args) > 1 else None
        res = rpc({"action": "tools", "server": srv})
        for sname, tlist in res.get("tools", {}).items():
            for t in tlist:
                desc = (t.get("description") or "").replace("\n", " ")
                print(f"{sname}.{t['name']}: {desc}")
    elif cmd == "schema":
        if len(args) < 3:
            sys.exit(2)
        res = rpc({"action": "schema", "server": args[1], "tool": args[2]})
        print(json.dumps(res["schema"], indent=2))
    elif cmd == "call":
        if len(args) < 3:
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
"#;

pub fn write_mcp_cli(bin_dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(bin_dir)?;
    let path = bin_dir.join("mcp");
    fs::write(&path, MCP_CLI_SCRIPT)?;
    let mut perms = fs::metadata(&path)?.permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms)?;
    Ok(path)
}
