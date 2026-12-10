//! Async OpenAI-compatible HTTP client with HTTP/2 connection pooling and Venice.ai defaults.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const DEFAULT_BASE_URL: &str = "https://api.venice.ai/api/v1";
pub const DEFAULT_MODEL: &str = "deepseek-v4-1-flash";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    pub raw_arguments: String,
}

#[derive(Debug, Clone)]
pub struct LLMResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub raw_message: Value,
}

#[derive(Clone)]
pub struct LLMClient {
    http: Client,
    pub model: String,
    pub base_url: String,
    api_key: Arc<String>,
    pub temperature: Option<f64>,
    max_retries: usize,
}

impl LLMClient {
    pub fn new(
        model: impl Into<String>,
        base_url: impl Into<String>,
        api_key: Option<String>,
        temperature: Option<f64>,
    ) -> Result<Self> {
        let http = Client::builder()
            .pool_max_idle_per_host(128)
            .tcp_keepalive(Duration::from_secs(30))
            .timeout(Duration::from_secs(180))
            .user_agent("kiln/0.7.0")
            .build()?;
        Ok(Self::with_http(http, model, base_url, api_key, temperature))
    }

    pub fn with_http(
        http: Client,
        model: impl Into<String>,
        base_url: impl Into<String>,
        api_key: Option<String>,
        temperature: Option<f64>,
    ) -> Self {
        let key = api_key
            .or_else(|| std::env::var("KILN_API_KEY").ok())
            .or_else(|| std::env::var("VENICE_API_KEY").ok())
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .unwrap_or_default();
        let base = base_url.into().trim_end_matches('/').to_string();
        Self {
            http,
            model: model.into(),
            base_url: base,
            api_key: Arc::new(key),
            temperature,
            max_retries: 5,
        }
    }

    pub fn clone_with_temp(&self, temperature: Option<f64>) -> Self {
        Self {
            http: self.http.clone(),
            model: self.model.clone(),
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            temperature,
            max_retries: self.max_retries,
        }
    }

    pub fn clone_with_model(&self, model: impl Into<String>, temperature: Option<f64>) -> Self {
        Self {
            http: self.http.clone(),
            model: model.into(),
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            temperature,
            max_retries: self.max_retries,
        }
    }

    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = format!("{}/models", self.base_url);
        let mut req = self.http.get(&url);
        if !self.api_key.is_empty() {
            req = req.bearer_auth(self.api_key.as_str());
        }
        let resp = req.send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            let preview: String = text.chars().take(400).collect();
            bail!("GET /models failed ({}): {}", status, preview);
        }
        let val: Value = serde_json::from_str(&text)?;
        let mut ids: Vec<String> = val
            .get("data")
            .and_then(|d| d.as_array())
            .into_iter()
            .flatten()
            .filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(String::from))
            .collect();
        ids.sort();
        Ok(ids)
    }

    pub async fn chat(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        temperature_override: Option<f64>,
    ) -> Result<LLMResponse> {
        let is_remote_cloud = self.base_url.contains("venice.ai")
            || self.base_url.contains("openai.com")
            || self.base_url.contains("anthropic.com");
        if self.api_key.is_empty() && is_remote_cloud {
            bail!("No API key found. Set VENICE_API_KEY (or KILN_API_KEY / OPENAI_API_KEY).");
        }

        let mut payload = json!({
            "model": self.model,
            "messages": messages,
            "stream": false,
        });
        if let Some(t) = tools {
            payload["tools"] = t.clone();
            payload["tool_choice"] = json!("auto");
        }
        if let Some(temp) = temperature_override.or(self.temperature) {
            payload["temperature"] = json!(temp);
        }
        if self.base_url.contains("venice.ai") {
            payload["venice_parameters"] = json!({
                "include_venice_system_prompt": false
            });
        }

        let url = format!("{}/chat/completions", self.base_url);
        let mut last_err: Option<anyhow::Error> = None;

        for attempt in 0..=self.max_retries {
            let mut req = self.http.post(&url).json(&payload);
            if !self.api_key.is_empty() {
                req = req.bearer_auth(self.api_key.as_str());
            }
            let res = req.send().await;

            match res {
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    if status.is_success() {
                        let raw: Value = serde_json::from_str(&body)
                            .map_err(|e| {
                                let p: String = body.chars().take(300).collect();
                                anyhow!("Invalid JSON from {}: {} ({})", url, e, p)
                            })?;
                        return parse_response(&raw, messages);
                    }
                    let code = status.as_u16();
                    let p: String = body.chars().take(600).collect();
                    let err = anyhow!("HTTP {} from {}: {}", code, url, p);
                    if matches!(code, 429 | 500 | 502 | 503 | 504) && attempt < self.max_retries {
                        last_err = Some(err);
                        backoff_sleep(attempt).await;
                        continue;
                    }
                    return Err(err);
                }
                Err(e) => {
                    last_err = Some(anyhow!("Request error to {}: {}", url, e));
                    if attempt < self.max_retries {
                        backoff_sleep(attempt).await;
                        continue;
                    }
                }
            }
        }

        Err(last_err.unwrap_or_else(|| anyhow!("Unknown LLM error")))
    }
}

async fn backoff_sleep(attempt: usize) {
    let base_ms = (1000u64 << attempt.min(4)).min(16_000);
    // Cheap deterministic-ish jitter from subsec nanos so 1,000 concurrent tasks don't retry in lockstep.
    let jitter = (std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0))
        % 750;
    tokio::time::sleep(Duration::from_millis(base_ms + jitter)).await;
}

pub fn parse_response(raw: &Value, messages: &[Value]) -> Result<LLMResponse> {
    let choice = raw
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .ok_or_else(|| anyhow!("Empty choices in API response"))?;
    let msg = choice.get("message").cloned().unwrap_or_else(|| json!({}));
    let content = msg
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();

    let mut tool_calls = Vec::new();
    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
        for (idx, tc) in tcs.iter().enumerate() {
            let fn_obj = tc.get("function").unwrap_or(&Value::Null);
            let name = fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("bash")
                .to_string();
            let raw_args = match fn_obj.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            let arguments = match serde_json::from_str::<Value>(&raw_args) {
                Ok(Value::Object(map)) => Value::Object(map),
                Ok(other) => json!({ "command": other.to_string() }),
                Err(_) => json!({ "command": raw_args }),
            };
            let id = tc
                .get("id")
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| format!("call_{}", idx));
            tool_calls.push(ToolCall {
                id,
                name,
                arguments,
                raw_arguments: raw_args,
            });
        }
    }

    let usage = raw.get("usage");
    let mut prompt_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let cached_tokens = usage
        .and_then(|u| {
            u.get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
                .or_else(|| u.get("cache_read_input_tokens").and_then(|v| v.as_u64()))
        })
        .unwrap_or(0);
    let mut completion_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let mut total_tokens = usage
        .and_then(|u| u.get("total_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(prompt_tokens + completion_tokens);

    if total_tokens == 0 {
        let p_chars: usize = messages.iter().map(|m| m.to_string().len()).sum();
        let c_chars: usize = content.len()
            + tool_calls.iter().map(|t| t.raw_arguments.len()).sum::<usize>();
        prompt_tokens = (p_chars / 4) as u64;
        completion_tokens = (c_chars / 4) as u64;
        total_tokens = prompt_tokens + completion_tokens;
    }

    // Preserve reasoning_content (interleaved thinking) across tool-call turns so reasoning models
    // (DeepSeek-V3.2/V4.1, etc.) retain working derivations AND preserve server KV-cache prefixes.
    let mut clean_msg = json!({
        "role": "assistant",
        "content": if content.is_empty() { Value::Null } else { Value::String(content.clone()) },
    });
    if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
        if !rc.is_empty() {
            clean_msg["reasoning_content"] = Value::String(rc.to_string());
        }
    }
    if let Some(tcs) = msg.get("tool_calls") {
        if tcs.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
            clean_msg["tool_calls"] = tcs.clone();
        }
    }

    Ok(LLMResponse {
        content,
        tool_calls,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        total_tokens,
        raw_message: clean_msg,
    })
}

/// Extract `(script, optional_timeout_sec)` from a `bash` tool call's arguments.
/// Accepts primary `script` as well as legacy `command` for compatibility.
pub fn extract_bash_args(args: &Value) -> (String, Option<u64>) {
    let script = args
        .get("script")
        .or_else(|| args.get("command"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let timeout_sec = args
        .get("timeout_sec")
        .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.round() as u64)))
        .map(|t| t.clamp(1, 600));
    (script, timeout_sec)
}

pub fn bash_tool_schema() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a multi-line bash script (or command) inside the sandbox. Prefer batching related inspections, edits, builds, and checks into a cohesive script rather than many tiny one-liners. Working directory persists between calls; large outputs spill to a log file inspectable with rg/sed/head/tail.",
            "parameters": {
                "type": "object",
                "properties": {
                    "script": {
                        "type": "string",
                        "description": "The bash script (multi-line supported, including python/node heredocs) to execute."
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Optional per-call timeout in seconds (1-600). Increase for long builds/benchmarks; omit for default."
                    }
                },
                "required": ["script"]
            }
        }
    }])
}

/// Full general-coding + Code Mode toolset (`kiln` v0.6):
/// - `bash`: Freehand multi-line bash scripts
/// - `read_file`: fast line-numbered bounded file read
/// - `edit_file`: atomic exact-match surgical edit (single or multi-edit)
/// - `js_eval`: Cloudflare Code Mode JS sandbox with global `kiln` SDK (`read`/`write`/`edit`/`files`/`grep`/`sh`/`check`/`mcp`)
pub fn worker_tool_schemas() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a multi-line bash script inside the sandbox. Working directory persists; large outputs spill to a log file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "script": {
                            "type": "string",
                            "description": "Multi-line bash script or command to execute."
                        },
                        "timeout_sec": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (1-600)."
                        }
                    },
                    "required": ["script"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file with line numbers (supports $KILN_ARTIFACTS, $KILN_WORK, $KILN_INPUTS, $KILN_CHAMPION). Faster and cleaner than cat/sed.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "File path (relative to $KILN_WORK or using $KILN_ARTIFACTS/...)."
                        },
                        "start_line": {
                            "type": "integer",
                            "description": "1-based start line (default 1)."
                        },
                        "end_line": {
                            "type": "integer",
                            "description": "1-based inclusive end line (default start_line + 300)."
                        }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Surgical exact-match search/replace in an existing file inside $KILN_ARTIFACTS or $KILN_WORK. Safer and far cheaper than rewriting whole files via heredoc. Provide either target+replacement OR an edits array.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Writable file path inside $KILN_ARTIFACTS or $KILN_WORK."
                        },
                        "target": {
                            "type": "string",
                            "description": "Exact verbatim substring to replace."
                        },
                        "replacement": {
                            "type": "string",
                            "description": "Replacement text."
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence (default false: requires target to match uniquely)."
                        },
                        "edits": {
                            "type": "array",
                            "description": "Optional list of {target, replacement} pairs applied atomically.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "target": { "type": "string" },
                                    "replacement": { "type": "string" }
                                },
                                "required": ["target", "replacement"]
                            }
                        }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "js_eval",
                "description": "Code Mode (Node.js) inside the sandbox with prewired global `kiln` SDK: `kiln.read(path,s,e)`, `kiln.write(path,txt)`, `kiln.edit(path,target,repl)`, `kiln.files(dir)`, `kiln.grep(regex,dir)`, `kiln.sh(cmd,timeout)`, `kiln.check()`, `kiln.mcp(srv,tool,args)`. Supports top-level `await` and `return`. Use to batch multi-file search, edits, filtering, and checks in ONE turn without flooding context.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "JavaScript body (async/await and return supported; global `kiln` SDK preloaded)."
                        },
                        "timeout_sec": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (1-600)."
                        }
                    },
                    "required": ["code"]
                }
            }
        }
    ])
}
