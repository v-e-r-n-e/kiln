//! Async OpenAI-compatible HTTP client with HTTP/2 connection pooling and Venice.ai defaults.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const DEFAULT_BASE_URL: &str = "https://api.venice.ai/api/v1";
pub const DEFAULT_MODEL: &str = "deepseek-v4-1-flash";
pub const FIREWORKS_BASE_URL: &str = "https://api.fireworks.ai/inference/v1";
pub const FIREWORKS_DEFAULT_MODEL: &str = "accounts/fireworks/models/deepseek-v4p1-flash-1017";
pub const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
pub const OPENROUTER_DEFAULT_MODEL: &str = "deepseek/deepseek-v4.1-flash-1017:nitro";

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

#[cfg(test)]
type MockChatFn = Arc<dyn Fn(&[Value]) -> Result<LLMResponse> + Send + Sync>;

#[derive(Clone)]
pub struct LLMClient {
    http: Client,
    pub model: String,
    pub base_url: String,
    api_key: Arc<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    pub reasoning_effort: Option<String>,
    max_retries: usize,
    #[cfg(test)]
    mock_fn: Option<MockChatFn>,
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
        let base = base_url.into().trim_end_matches('/').to_string();
        let key = resolve_api_key(&base, api_key);
        Self {
            http,
            model: model.into(),
            base_url: base,
            api_key: Arc::new(key),
            temperature,
            max_tokens: None,
            reasoning_effort: None,
            max_retries: 5,
            #[cfg(test)]
            mock_fn: None,
        }
    }

    pub fn with_generation_limits(
        mut self,
        max_tokens: Option<u64>,
        reasoning_effort: Option<String>,
    ) -> Self {
        self.max_tokens = max_tokens;
        self.reasoning_effort = reasoning_effort;
        self
    }

    #[cfg(test)]
    pub fn new_mock<F>(model: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&[Value]) -> (String, u64, u64) + Send + Sync + 'static,
    {
        Self::new_mock_result(model, move |msgs| Ok(handler(msgs)))
    }

    #[cfg(test)]
    pub fn new_mock_result<F>(model: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&[Value]) -> Result<(String, u64, u64)> + Send + Sync + 'static,
    {
        Self::new_mock_full(model, move |msgs| {
            let (content, prompt_t, comp_t) = handler(msgs)?;
            Ok(LLMResponse {
                raw_message: json!({"role": "assistant", "content": content}),
                content,
                tool_calls: Vec::new(),
                prompt_tokens: prompt_t,
                cached_tokens: 0,
                completion_tokens: comp_t,
                total_tokens: prompt_t + comp_t,
            })
        })
    }

    #[cfg(test)]
    pub fn new_mock_full<F>(model: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&[Value]) -> Result<LLMResponse> + Send + Sync + 'static,
    {
        Self {
            http: Client::new(),
            model: model.into(),
            base_url: "http://mock.local/v1".to_string(),
            api_key: Arc::new(String::new()),
            temperature: None,
            max_tokens: None,
            reasoning_effort: None,
            max_retries: 0,
            mock_fn: Some(Arc::new(handler)),
        }
    }

    pub fn clone_with_temp(&self, temperature: Option<f64>) -> Self {
        Self {
            http: self.http.clone(),
            model: self.model.clone(),
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            temperature,
            max_tokens: self.max_tokens,
            reasoning_effort: self.reasoning_effort.clone(),
            max_retries: self.max_retries,
            #[cfg(test)]
            mock_fn: self.mock_fn.clone(),
        }
    }

    pub fn clone_with_model(&self, model: impl Into<String>, temperature: Option<f64>) -> Self {
        Self {
            http: self.http.clone(),
            model: model.into(),
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            temperature,
            max_tokens: self.max_tokens,
            reasoning_effort: self.reasoning_effort.clone(),
            max_retries: self.max_retries,
            #[cfg(test)]
            mock_fn: self.mock_fn.clone(),
        }
    }

    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = format!("{}/models", self.base_url);
        let mut req = self.http.get(&url);
        if !self.api_key.is_empty() {
            req = req.bearer_auth(self.api_key.as_str());
        }
        if self.base_url.contains("openrouter.ai") {
            req = req
                .header("HTTP-Referer", "https://github.com/v-e-r-n-e/kiln")
                .header("X-Title", "kiln");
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
        #[cfg(test)]
        if let Some(ref f) = self.mock_fn {
            return f(messages);
        }
        let is_remote_cloud = self.base_url.contains("venice.ai")
            || self.base_url.contains("fireworks.ai")
            || self.base_url.contains("openrouter.ai")
            || self.base_url.contains("openai.com")
            || self.base_url.contains("anthropic.com");
        if self.api_key.is_empty() && is_remote_cloud {
            bail!("No API key found. Set FIREWORKS_API_KEY, OPENROUTER_API_KEY, KILN_API_KEY, VENICE_API_KEY, or OPENAI_API_KEY.");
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
        if let Some(mt) = self.max_tokens {
            if mt > 0 {
                payload["max_tokens"] = json!(mt);
            }
        }
        if let Some(ref eff) = self.reasoning_effort {
            let eff_l = eff.trim().to_ascii_lowercase();
            if !eff_l.is_empty() && eff_l != "default" {
                if self.base_url.contains("openrouter.ai") {
                    if eff_l == "none" || eff_l == "off" {
                        payload["reasoning"] = json!({"enabled": false});
                    } else if eff_l == "low" {
                        payload["reasoning"] = json!({"max_tokens": 2048});
                    } else {
                        payload["reasoning"] = json!({"effort": eff_l});
                    }
                } else if self.base_url.contains("fireworks.ai")
                    || self.base_url.contains("openai.com")
                {
                    payload["reasoning_effort"] = json!(eff_l);
                } else if eff_l == "none" || eff_l == "off" {
                    // Local vLLM / SGLang / Flare DeepSeek reasoning toggle
                    payload["chat_template_kwargs"] = json!({"enable_thinking": false});
                }
            }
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
            if self.base_url.contains("openrouter.ai") {
                req = req
                    .header("HTTP-Referer", "https://github.com/v-e-r-n-e/kiln")
                    .header("X-Title", "kiln");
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
                        // OpenRouter can return HTTP 200 with an embedded upstream error object instead of choices.
                        if raw.get("choices").is_none() && raw.get("error").is_some() {
                            let err_code = raw
                                .get("error")
                                .and_then(|e| e.get("code"))
                                .and_then(|c| c.as_u64())
                                .unwrap_or(502);
                            let p: String = body.chars().take(600).collect();
                            let err = anyhow!("API error ({}) from {}: {}", err_code, url, p);
                            if matches!(err_code, 429 | 500 | 502 | 503 | 504) && attempt < self.max_retries {
                                last_err = Some(err);
                                backoff_sleep(attempt).await;
                                continue;
                            }
                            return Err(err);
                        }
                        return parse_response(&raw, messages);
                    }
                    let code = status.as_u16();
                    let p: String = body.chars().take(600).collect();
                    let err = anyhow!("HTTP {} from {}: {}", code, url, p);
                    let transient_in_flight = code == 402 && body.contains("in_flight_budget_exhausted");
                    if (matches!(code, 429 | 500 | 502 | 503 | 504) || transient_in_flight)
                        && attempt < self.max_retries
                    {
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

fn lookup_env_or_dotenv(name: &str) -> Option<String> {
    if let Ok(v) = std::env::var(name) {
        let t = v.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    // Fallback: check $HOME/.kiln.env, $HOME/.config/secrets/env, and $HOME/.env for non-interactive shells
    if let Ok(home) = std::env::var("HOME") {
        for fname in [".kiln.env", ".config/secrets/env", ".env"] {
            let p = std::path::PathBuf::from(&home).join(fname);
            if let Ok(raw) = std::fs::read_to_string(p) {
                for line in raw.lines() {
                    let s = line.trim().strip_prefix("export ").unwrap_or(line.trim()).trim();
                    if let Some((k, v)) = s.split_once('=') {
                        if k.trim() == name {
                            let val = v.trim().trim_matches('"').trim_matches('\'').trim();
                            if !val.is_empty() {
                                return Some(val.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub fn resolve_api_key(base_url: &str, explicit: Option<String>) -> String {
    if let Some(k) = explicit.filter(|s| !s.trim().is_empty()) {
        return k;
    }
    if base_url.contains("fireworks.ai") {
        return lookup_env_or_dotenv("FIREWORKS_API_KEY")
            .or_else(|| lookup_env_or_dotenv("KILN_API_KEY"))
            .or_else(|| lookup_env_or_dotenv("OPENAI_API_KEY"))
            .unwrap_or_default();
    }
    if base_url.contains("openrouter.ai") {
        return lookup_env_or_dotenv("OPENROUTER_API_KEY")
            .or_else(|| lookup_env_or_dotenv("KILN_API_KEY"))
            .or_else(|| lookup_env_or_dotenv("OPENAI_API_KEY"))
            .unwrap_or_default();
    }
    if base_url.contains("venice.ai") {
        return lookup_env_or_dotenv("VENICE_API_KEY")
            .or_else(|| lookup_env_or_dotenv("KILN_API_KEY"))
            .or_else(|| lookup_env_or_dotenv("OPENAI_API_KEY"))
            .unwrap_or_default();
    }
    // Custom/local base URLs must NEVER inherit an unrelated cloud provider key (Fireworks/OpenRouter/Venice).
    lookup_env_or_dotenv("KILN_API_KEY")
        .or_else(|| lookup_env_or_dotenv("OPENAI_API_KEY"))
        .unwrap_or_default()
}

pub fn resolve_base_url(cli_base_url: Option<String>) -> String {
    cli_base_url
        .filter(|s| !s.trim().is_empty())
        .or_else(|| lookup_env_or_dotenv("KILN_BASE_URL"))
        .or_else(|| {
            if lookup_env_or_dotenv("FIREWORKS_API_KEY").is_some() {
                Some(FIREWORKS_BASE_URL.to_string())
            } else if lookup_env_or_dotenv("OPENROUTER_API_KEY").is_some()
                && lookup_env_or_dotenv("VENICE_API_KEY").is_none()
            {
                Some(OPENROUTER_BASE_URL.to_string())
            } else {
                None
            }
        })
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_string())
}

pub fn resolve_model(cli_model: Option<String>, resolved_base_url: &str) -> String {
    cli_model
        .filter(|s| !s.trim().is_empty())
        .or_else(|| lookup_env_or_dotenv("KILN_MODEL"))
        .unwrap_or_else(|| {
            if resolved_base_url.contains("fireworks.ai") {
                FIREWORKS_DEFAULT_MODEL.to_string()
            } else if resolved_base_url.contains("openrouter.ai") {
                OPENROUTER_DEFAULT_MODEL.to_string()
            } else {
                DEFAULT_MODEL.to_string()
            }
        })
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

    // Preserve reasoning fields across tool-call turns so reasoning models (DeepSeek-V4.1-Flash, etc.)
    // on both direct/local servers (`reasoning_content`) and OpenRouter (`reasoning` / `reasoning_details`)
    // retain working derivations AND preserve server KV-cache prefixes.
    let mut clean_msg = json!({
        "role": "assistant",
        "content": if content.is_empty() { Value::Null } else { Value::String(content.clone()) },
    });
    if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
        if !rc.is_empty() {
            clean_msg["reasoning_content"] = Value::String(rc.to_string());
        }
    }
    if let Some(r) = msg.get("reasoning").and_then(|v| v.as_str()) {
        if !r.is_empty() {
            clean_msg["reasoning"] = Value::String(r.to_string());
        }
    }
    if let Some(rd) = msg.get("reasoning_details") {
        if !rd.is_null() {
            clean_msg["reasoning_details"] = rd.clone();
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

/// Worker toolset (`kiln` v0.9):
/// Default exposes only `bash`, `read_file`, and `edit_file` (zero wasted prompt tokens on unused tools).
/// Pass `code_mode = true` (`--code-mode`) to also expose `js_eval` (Node.js sandbox with `kiln.*` SDK).
pub fn worker_tool_schemas(code_mode: bool) -> Value {
    let mut tools = vec![
        json!({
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
        }),
        json!({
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
        }),
        json!({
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
        }),
    ];
    if code_mode {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "js_eval",
                "description": "Code Mode (Node.js) inside the sandbox with prewired global `kiln` SDK: `kiln.read(path,s,e)`, `kiln.write(path,txt)`, `kiln.edit(path,target,repl)`, `kiln.files(dir)`, `kiln.grep(regex,dir)`, `kiln.sh(cmd,timeout)`, `kiln.check()`, `kiln.mcp(srv,tool,args)`. Supports top-level `await` and `return`.",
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
        }));
    }
    Value::Array(tools)
}
