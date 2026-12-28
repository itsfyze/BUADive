use crate::types::{TurnDelta, TurnRequest, TurnResponse};
use anyhow::{anyhow, Result};
use buadive_core::{ByokConfig, ProviderKind, ReasoningEffort};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Mutex, Notify};

const MAX_BYOK_HISTORY_TURNS: usize = 10;

#[derive(Debug, Clone, Default)]
struct ByokSession {
    model: String,
    system_prompt: String,
    /// Multi-turn `(user_text, assistant_text)` history (prior images omitted to keep payloads fast
    /// while preserving full step memory and prompt prefix KV-cache!).
    turns: Vec<(String, String)>,
}

/// Persistent HTTP/2 keep-alive BYOK client with multi-turn session history, Anthropic prompt
/// caching, live SSE streaming, effort forwarding, and instant cancellation across OpenAI,
/// Anthropic, and Gemini REST APIs.
pub struct WarmByokClient {
    http: reqwest::Client,
    sessions: Arc<Mutex<HashMap<ProviderKind, ByokSession>>>,
    cancel_notify: Arc<Notify>,
}

impl Default for WarmByokClient {
    fn default() -> Self {
        Self::new()
    }
}

impl WarmByokClient {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(4)
            .tcp_keepalive(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            http,
            sessions: Arc::new(Mutex::new(HashMap::new())),
            cancel_notify: Arc::new(Notify::new()),
        }
    }

    pub fn cancel_inflight(&self) {
        self.cancel_notify.notify_waiters();
    }

    pub async fn reset_session(&self, kind: &ProviderKind) {
        self.sessions.lock().await.remove(kind);
    }

    /// Runs a stateless, lock-free sidecar prompt over the existing HTTP/2 pool (used for
    /// background pre-compaction without touching the active session's history or cancel signal).
    pub async fn run_sidecar_prompt(
        &self,
        kind: &ProviderKind,
        byok: &ByokConfig,
        model: &str,
        effort: ReasoningEffort,
        system_prompt: &str,
        prompt: &str,
    ) -> Result<String> {
        let req = TurnRequest {
            system_prompt: system_prompt.to_string(),
            prompt: prompt.to_string(),
            images: Vec::new(),
            model: model.to_string(),
            effort,
            new_session: true,
        };
        let empty: Vec<(String, String)> = Vec::new();
        let (raw_text, _) = match kind {
            ProviderKind::OpenAiByok | ProviderKind::LmStudio | ProviderKind::Ollama | ProviderKind::LlamaCpp | ProviderKind::LocalOpenAi => {
                self.send_openai(kind, byok, &req, &empty, None).await?
            }
            ProviderKind::AnthropicByok => self.send_anthropic(byok, &req, &empty, None).await?,
            ProviderKind::GeminiByok => self.send_gemini(byok, &req, &empty, None).await?,
            _ => return Err(anyhow!("not a BYOK provider")),
        };
        Ok(raw_text.trim().to_string())
    }

    pub async fn send_turn(
        &self,
        kind: &ProviderKind,
        byok: &ByokConfig,
        req: &TurnRequest,
        delta_tx: Option<mpsc::UnboundedSender<TurnDelta>>,
    ) -> Result<TurnResponse> {
        let started = Instant::now();
        let history = {
            let mut guard = self.sessions.lock().await;
            let entry = guard.entry(kind.clone()).or_default();
            if req.new_session
                || entry.model != req.model
                || entry.system_prompt != req.system_prompt
            {
                entry.model = req.model.clone();
                entry.system_prompt = req.system_prompt.clone();
                entry.turns.clear();
            }
            entry.turns.clone()
        };

        let fut = async {
            match kind {
                ProviderKind::OpenAiByok | ProviderKind::LmStudio | ProviderKind::Ollama | ProviderKind::LlamaCpp | ProviderKind::LocalOpenAi => {
                    self.send_openai(kind, byok, req, &history, delta_tx.as_ref()).await
                }
                ProviderKind::AnthropicByok => {
                    self.send_anthropic(byok, req, &history, delta_tx.as_ref()).await
                }
                ProviderKind::GeminiByok => {
                    self.send_gemini(byok, req, &history, delta_tx.as_ref()).await
                }
                _ => Err(anyhow!("not a BYOK provider")),
            }
        };

        let cancel = self.cancel_notify.notified();
        let (raw_text, thoughts) = tokio::select! {
            biased;
            _ = cancel => return Err(anyhow!("BYOK request cancelled")),
            res = fut => res?,
        };

        // Persist compact multi-turn record for KV-cache & action memory on subsequent steps
        if !raw_text.trim().is_empty() {
            let mut guard = self.sessions.lock().await;
            let entry = guard.entry(kind.clone()).or_default();
            let compact_user = if req.images.is_empty() {
                req.prompt.clone()
            } else {
                format!("[{} screenshot(s) attached]\n{}", req.images.len(), req.prompt)
            };
            entry.turns.push((compact_user, raw_text.clone()));
            if entry.turns.len() > MAX_BYOK_HISTORY_TURNS {
                let drop_n = entry.turns.len() - MAX_BYOK_HISTORY_TURNS;
                entry.turns.drain(0..drop_n);
            }
        }

        Ok(TurnResponse {
            raw_text,
            thoughts,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }

    async fn send_openai(
        &self,
        kind: &ProviderKind,
        byok: &ByokConfig,
        req: &TurnRequest,
        history: &[(String, String)],
        delta_tx: Option<&mpsc::UnboundedSender<TurnDelta>>,
    ) -> Result<(String, String)> {
        let is_local = kind.is_local();
        let (key, base, max_tokens, timeout_secs, stream, send_reasoning) = if is_local {
            let local = &byok.local;
            let base = if local.base_url.trim().is_empty() {
                match kind {
                    ProviderKind::LmStudio => "http://127.0.0.1:1234/v1",
                    ProviderKind::Ollama => "http://127.0.0.1:11434/v1",
                    ProviderKind::LlamaCpp => "http://127.0.0.1:8080/v1",
                    _ => "http://127.0.0.1:1234/v1",
                }
            } else {
                local.base_url.trim().trim_end_matches('/')
            }.to_string();
            (local.api_key.trim().to_string(), base, local.max_tokens.max(256), local.timeout_secs.max(15), local.stream, local.send_reasoning)
        } else {
            let key = byok.openai_api_key.trim().to_string();
            if key.is_empty() {
                return Err(anyhow!("OpenAI API key is empty - set it in Settings"));
            }
            let base = if byok.openai_base_url.trim().is_empty() {
                "https://api.openai.com/v1".to_string()
            } else {
                byok.openai_base_url.trim_end_matches('/').to_string()
            };
            (key, base, 0u32, 60u64, true, true)
        };

        let mut system_prompt = req.system_prompt.clone();
        if is_local {
            let model_l = req.model.to_ascii_lowercase();
            let is_ui_tars = model_l.contains("ui-tars") || model_l.contains("uitars") || byok.local.action_format.eq_ignore_ascii_case("ui_tars");
            if is_ui_tars {
                system_prompt = "You are a GUI agent. You are given a task and a screenshot. Output a short Thought then one Action. Use this format:\nThought: ...\nAction: click(start_box='(x,y)') or left_double(start_box='(x,y)') or right_single(start_box='(x,y)') or drag(start_box='(x1,y1)', end_box='(x2,y2)') or type(content='text') or hotkey(key='ctrl+c') or scroll(start_box='(x,y)', direction='down') or finished(content='done'). Coordinates are pixel coordinates in the screenshot.".to_string();
            }
        }

        let mut messages: Vec<Value> = Vec::with_capacity(history.len() * 2 + 2);
        if !system_prompt.is_empty() {
            messages.push(json!({ "role": "system", "content": system_prompt }));
        }
        // For local models, keep history small to avoid context overflow.
        let history_to_use: Vec<(String, String)> = if is_local {
            let keep = if byok.local.context_length <= 8192 { 2 } else if byok.local.context_length <= 16384 { 4 } else { 6 };
            let n = history.len();
            history.iter().skip(n.saturating_sub(keep)).cloned().collect()
        } else {
            history.to_vec()
        };
        for (u, a) in history_to_use {
            messages.push(json!({ "role": "user", "content": u }));
            messages.push(json!({ "role": "assistant", "content": a }));
        }
        let mut prompt_text = req.prompt.clone();
        if is_local {
            // Rough budget: reserve output tokens + margin, then trim prompt text.
            let ctx = byok.local.context_length.max(2048) as usize;
            let reserve = (max_tokens as usize).saturating_add(512);
            let budget_chars = ctx.saturating_sub(reserve).saturating_mul(3); // conservative chars/token
            let sys_chars = system_prompt.chars().count();
            let hist_chars: usize = messages.iter().skip(1).map(|m| m.to_string().chars().count()).sum();
            let image_cost_chars = req.images.len() * 1200; // rough metadata/placeholder cost; actual image tokens are handled by server
            let used = sys_chars.saturating_add(hist_chars).saturating_add(image_cost_chars);
            let avail = budget_chars.saturating_sub(used).max(512);
            if prompt_text.chars().count() > avail {
                // Keep tail (most recent state) and a small head note.
                let tail: String = prompt_text.chars().rev().take(avail).collect::<String>().chars().rev().collect();
                prompt_text = format!("[prompt trimmed to fit local context]\n{}", tail);
            }
        }
        if req.images.is_empty() {
            messages.push(json!({ "role": "user", "content": prompt_text }));
        } else {
            let mut user_parts = vec![json!({ "type": "text", "text": prompt_text })];
            for img in &req.images {
                let detail = if img.base64_data.len() <= 24_000 { "low" } else { "auto" };
                user_parts.push(json!({
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:{};base64,{}", img.mime_type, img.base64_data),
                        "detail": detail
                    }
                }));
            }
            messages.push(json!({ "role": "user", "content": user_parts }));
        }

        let mut body = json!({
            "model": req.model,
            "messages": messages,
            "stream": stream
        });
        if is_local {
            if max_tokens > 0 { body["max_tokens"] = json!(max_tokens); }
            body["temperature"] = json!(0.1);
            if send_reasoning && is_openai_reasoning_model(&req.model) {
                body["reasoning_effort"] = json!(req.effort.as_str());
            }
        } else if is_openai_reasoning_model(&req.model) {
            body["reasoning_effort"] = json!(req.effort.as_str());
        } else {
            body["temperature"] = json!(0.1);
        }

        let mut req_builder = self.http.post(format!("{}/chat/completions", base));
        if !key.is_empty() {
            req_builder = req_builder.bearer_auth(&key);
        }
        let resp = req_builder
            .timeout(std::time::Duration::from_secs(timeout_secs))
            .json(&body)
            .send()
            .await
            .map_err(|e| anyhow!(redact_secret(&format!("Provider request failed: {e}"), &key)))?;
        let resp = ensure_success(resp, &key).await?;

        read_sse_or_json(resp, SseVendor::OpenAi, delta_tx).await
    }

    async fn send_anthropic(
        &self,
        byok: &ByokConfig,
        req: &TurnRequest,
        history: &[(String, String)],
        delta_tx: Option<&mpsc::UnboundedSender<TurnDelta>>,
    ) -> Result<(String, String)> {
        let key = byok.anthropic_api_key.trim();
        if key.is_empty() {
            return Err(anyhow!("Anthropic API key is empty — set it in Settings"));
        }
        let base = if byok.anthropic_base_url.trim().is_empty() {
            "https://api.anthropic.com"
        } else {
            byok.anthropic_base_url.trim_end_matches('/')
        };
        let endpoint = if base.ends_with("/v1") {
            format!("{}/messages", base)
        } else {
            format!("{}/v1/messages", base)
        };

        let mut messages: Vec<Value> = Vec::with_capacity(history.len() * 2 + 1);
        for (u, a) in history {
            messages.push(json!({ "role": "user", "content": u }));
            messages.push(json!({ "role": "assistant", "content": a }));
        }
        let mut content = Vec::with_capacity(req.images.len() + 1);
        for img in &req.images {
            content.push(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": img.mime_type,
                    "data": img.base64_data
                }
            }));
        }
        content.push(json!({ "type": "text", "text": req.prompt }));
        messages.push(json!({ "role": "user", "content": content }));

        // Mark system prompt with Anthropic ephemeral prompt caching for ~90% TTFT/token savings!
        let mut body = json!({
            "model": req.model,
            "max_tokens": 4096,
            "stream": true,
            "messages": messages
        });
        if !req.system_prompt.is_empty() {
            body["system"] = json!([{
                "type": "text",
                "text": req.system_prompt,
                "cache_control": { "type": "ephemeral" }
            }]);
        }

        let resp = self
            .http
            .post(endpoint)
            .header("x-api-key", key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await?;
        let resp = ensure_success(resp, key).await?;

        read_sse_or_json(resp, SseVendor::Anthropic, delta_tx).await
    }

    async fn send_gemini(
        &self,
        byok: &ByokConfig,
        req: &TurnRequest,
        history: &[(String, String)],
        delta_tx: Option<&mpsc::UnboundedSender<TurnDelta>>,
    ) -> Result<(String, String)> {
        let key = byok.gemini_api_key.trim();
        if key.is_empty() {
            return Err(anyhow!("Gemini API key is empty — set it in Settings"));
        }
        let base = if byok.gemini_base_url.trim().is_empty() {
            "https://generativelanguage.googleapis.com"
        } else {
            byok.gemini_base_url.trim_end_matches('/')
        };

        let mut contents: Vec<Value> = Vec::with_capacity(history.len() * 2 + 1);
        for (u, a) in history {
            contents.push(json!({ "role": "user", "parts": [{ "text": u }] }));
            contents.push(json!({ "role": "model", "parts": [{ "text": a }] }));
        }
        let mut parts = Vec::with_capacity(req.images.len() + 1);
        for img in &req.images {
            parts.push(json!({
                "inline_data": {
                    "mime_type": img.mime_type,
                    "data": img.base64_data
                }
            }));
        }
        parts.push(json!({ "text": req.prompt }));
        contents.push(json!({ "role": "user", "parts": parts }));

        let mut gen_cfg = json!({ "temperature": 0.1 });
        if let Some(budget) = gemini_thinking_budget(&req.model, req.effort) {
            gen_cfg["thinkingConfig"] = json!({ "thinkingBudget": budget });
        }

        let mut body = json!({
            "contents": contents,
            "generationConfig": gen_cfg
        });
        if !req.system_prompt.is_empty() {
            body["system_instruction"] = json!({ "parts": [{ "text": req.system_prompt }] });
        }

        let url = format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse",
            base, req.model
        );
        let resp = self
            .http
            .post(url)
            // reqwest errors include the URL, so the key must not be part of it.
            .header("x-goog-api-key", key)
            .json(&body)
            .send()
            .await?;
        let resp = ensure_success(resp, key).await?;

        read_sse_or_json(resp, SseVendor::Gemini, delta_tx).await
    }
}

const MAX_ERROR_BODY_BYTES: usize = 8192;
const MAX_ERROR_SNIPPET_CHARS: usize = 320;

/// Checks an HTTP response status without discarding the provider's error body,
/// and redacts the request secret if a gateway ever echoes it back.
pub(crate) async fn ensure_success(
    mut resp: reqwest::Response,
    secret: &str,
) -> Result<reqwest::Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let mut raw = Vec::new();
    while raw.len() < MAX_ERROR_BODY_BYTES {
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                let take = (MAX_ERROR_BODY_BYTES - raw.len()).min(chunk.len());
                raw.extend_from_slice(&chunk[..take]);
                if take < chunk.len() {
                    break;
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
    let body = String::from_utf8_lossy(&raw);
    let mut detail = extract_error_detail(&body);
    if !secret.is_empty() && detail.contains(secret) {
        detail = detail.replace(secret, "[REDACTED]");
    }
    let reason = status.canonical_reason().unwrap_or("Error");
    if detail.is_empty() {
        Err(anyhow!("HTTP {} {}", status.as_u16(), reason))
    } else {
        Err(anyhow!("HTTP {} {}: {}", status.as_u16(), reason, detail))
    }
}

fn extract_error_detail(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        // Gemini streaming endpoints may wrap errors in a 1-element JSON array: `[{"error": {...}}]`.
        let root = val
            .as_array()
            .and_then(|arr| arr.first())
            .unwrap_or(&val);
        if let Some(err_obj) = root.get("error").and_then(|v| v.as_object()) {
            let mut parts: Vec<String> = Vec::new();
            for field in ["code", "type", "status", "message"] {
                if let Some(s) = err_obj.get(field).and_then(|v| v.as_str()) {
                    let s = s.trim();
                    if !s.is_empty() && !parts.iter().any(|p| p.eq_ignore_ascii_case(s)) {
                        parts.push(s.to_string());
                    }
                }
            }
            if !parts.is_empty() {
                return truncate_snippet(&parts.join(": "));
            }
        }
        for key in ["error", "message", "detail"] {
            if let Some(s) = root.get(key).and_then(|v| v.as_str()) {
                let s = s.trim();
                if !s.is_empty() {
                    return truncate_snippet(s);
                }
            }
        }
    }
    let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_snippet(&collapsed)
}

fn redact_secret(s: &str, secret: &str) -> String {
    if secret.is_empty() { return s.to_string(); }
    s.replace(secret, "[REDACTED]")
}

fn truncate_snippet(s: &str) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= MAX_ERROR_SNIPPET_CHARS {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

#[derive(Clone, Copy)]
enum SseVendor {
    OpenAi,
    Anthropic,
    Gemini,
}

async fn read_sse_or_json(
    mut resp: reqwest::Response,
    vendor: SseVendor,
    delta_tx: Option<&mpsc::UnboundedSender<TurnDelta>>,
) -> Result<(String, String)> {
    let is_sse = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

    if !is_sse {
        let body: Value = resp.json().await?;
        if let Some(err) = extract_provider_error_value(&body) {
            return Err(anyhow!("{}", err));
        }
        let (text, thoughts) = extract_non_stream_text(&body, vendor);
        if text.trim().is_empty() {
            let finish = extract_finish_reason(&body);
            let diag = describe_empty_response(&body, vendor, finish.as_deref(), &thoughts);
            return Err(anyhow!("{}", diag));
        }
        return Ok((text, thoughts));
    }

    let mut text = String::new();
    let mut thoughts = String::new();
    let mut tool_call_buf: Vec<(String, String)> = Vec::new();
    let mut finish_reason: Option<String> = None;
    // Keep raw bytes until a line is complete: a chunk can end inside a multi-byte character.
    let mut buf: Vec<u8> = Vec::new();

    while let Some(chunk) = resp.chunk().await? {
        buf.extend_from_slice(&chunk);
        while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let line = String::from_utf8_lossy(&buf[..nl]).trim().to_string();
            buf.drain(..=nl);
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let Ok(evt) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(err) = extract_provider_error_value(&evt) {
                return Err(anyhow!("{}", err));
            }
            if let Some(fr) = evt.pointer("/choices/0/finish_reason").and_then(|v| v.as_str()) {
                if !fr.is_empty() && fr != "null" { finish_reason = Some(fr.to_string()); }
            }
            consume_sse_event(&evt, vendor, &mut text, &mut thoughts, &mut tool_call_buf, delta_tx);
        }
    }

    // Drain any final line without trailing newline
    let tail = String::from_utf8_lossy(&buf);
    if let Some(data) = tail.trim().strip_prefix("data:").map(str::trim) {
        if !data.is_empty() && data != "[DONE]" {
            if let Ok(evt) = serde_json::from_str::<Value>(data) {
                if let Some(err) = extract_provider_error_value(&evt) {
                    return Err(anyhow!("{}", err));
                }
                if let Some(fr) = evt.pointer("/choices/0/finish_reason").and_then(|v| v.as_str()) {
                    if !fr.is_empty() && fr != "null" { finish_reason = Some(fr.to_string()); }
                }
                consume_sse_event(&evt, vendor, &mut text, &mut thoughts, &mut tool_call_buf, delta_tx);
            }
        }
    }

    if text.trim().is_empty() {
        if let Some(tool_text) = tool_calls_to_text(&tool_call_buf) {
            return Ok((tool_text, thoughts));
        }
        let diag = describe_empty_stream_response(vendor, finish_reason.as_deref(), &thoughts);
        return Err(anyhow!("{}", diag));
    }

    Ok((text, thoughts))
}

fn consume_sse_event(
    evt: &Value,
    vendor: SseVendor,
    text: &mut String,
    thoughts: &mut String,
    tool_call_buf: &mut Vec<(String, String)>,
    delta_tx: Option<&mpsc::UnboundedSender<TurnDelta>>,
) {
    match vendor {
        SseVendor::OpenAi => {
            if let Some(delta) = evt.pointer("/choices/0/delta") {
                if let Some(th) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .or_else(|| delta.get("thought"))
                    .and_then(|v| v.as_str())
                {
                    if !th.is_empty() {
                        thoughts.push_str(th);
                        if let Some(tx) = delta_tx {
                            let _ = tx.send(TurnDelta::Thought(th.to_string()));
                        }
                    }
                }
                if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                    if !c.is_empty() {
                        text.push_str(c);
                        if let Some(tx) = delta_tx {
                            let _ = tx.send(TurnDelta::Text(c.to_string()));
                        }
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        if tool_call_buf.len() <= idx { tool_call_buf.resize(idx + 1, (String::new(), String::new())); }
                        if let Some(name) = tc.pointer("/function/name").and_then(|v| v.as_str()) { tool_call_buf[idx].0.push_str(name); }
                        if let Some(args) = tc.pointer("/function/arguments").and_then(|v| v.as_str()) { tool_call_buf[idx].1.push_str(args); }
                    }
                }
            }
        }
        SseVendor::Anthropic => {
            if evt.get("type").and_then(|v| v.as_str()) == Some("content_block_delta") {
                if let Some(delta) = evt.get("delta") {
                    let dtype = delta.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if dtype == "thinking_delta" {
                        if let Some(th) = delta.get("thinking").and_then(|v| v.as_str()) {
                            if !th.is_empty() {
                                thoughts.push_str(th);
                                if let Some(tx) = delta_tx { let _ = tx.send(TurnDelta::Thought(th.to_string())); }
                            }
                        }
                    } else if dtype == "text_delta" {
                        if let Some(c) = delta.get("text").and_then(|v| v.as_str()) {
                            if !c.is_empty() {
                                text.push_str(c);
                                if let Some(tx) = delta_tx { let _ = tx.send(TurnDelta::Text(c.to_string())); }
                            }
                        }
                    }
                }
            }
        }
        SseVendor::Gemini => {
            if let Some(parts) = evt.pointer("/candidates/0/content/parts").and_then(|v| v.as_array()) {
                for part in parts {
                    let Some(txt) = part.get("text").and_then(|v| v.as_str()) else { continue; };
                    if txt.is_empty() { continue; }
                    if part.get("thought").and_then(|v| v.as_bool()).unwrap_or(false) {
                        thoughts.push_str(txt);
                        if let Some(tx) = delta_tx { let _ = tx.send(TurnDelta::Thought(txt.to_string())); }
                    } else {
                        text.push_str(txt);
                        if let Some(tx) = delta_tx { let _ = tx.send(TurnDelta::Text(txt.to_string())); }
                    }
                }
            }
        }
    }
}

fn extract_non_stream_text(resp: &Value, vendor: SseVendor) -> (String, String) {
    match vendor {
        SseVendor::OpenAi => {
            let msg = resp.pointer("/choices/0/message").cloned().unwrap_or(Value::Null);
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let reasoning = msg.get("reasoning_content").or_else(|| msg.get("reasoning")).or_else(|| msg.get("thought")).and_then(|v| v.as_str()).unwrap_or("").to_string();
            if !content.trim().is_empty() { return (content, reasoning); }
            if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                let mut pairs: Vec<(String, String)> = Vec::new();
                for tc in tcs {
                    let name = tc.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let args = tc.pointer("/function/arguments").and_then(|v| v.as_str()).unwrap_or("{}").to_string();
                    if !name.is_empty() { pairs.push((name, args)); }
                }
                if let Some(text) = tool_calls_to_text(&pairs) { return (text, reasoning); }
            }
            (content, reasoning)
        }
        SseVendor::Anthropic => {
            let mut text = String::new();
            let mut thoughts = String::new();
            if let Some(parts) = resp.get("content").and_then(|v| v.as_array()) {
                for part in parts {
                    match part.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                        "text" => if let Some(t) = part.get("text").and_then(|v| v.as_str()) { text.push_str(t); },
                        "thinking" => if let Some(t) = part.get("thinking").and_then(|v| v.as_str()) { thoughts.push_str(t); },
                        _ => {}
                    }
                }
            }
            (text, thoughts)
        }
        SseVendor::Gemini => {
            let mut text = String::new();
            let mut thoughts = String::new();
            if let Some(parts) = resp.pointer("/candidates/0/content/parts").and_then(|v| v.as_array()) {
                for part in parts {
                    let Some(txt) = part.get("text").and_then(|v| v.as_str()) else { continue; };
                    if part.get("thought").and_then(|v| v.as_bool()).unwrap_or(false) { thoughts.push_str(txt); } else { text.push_str(txt); }
                }
            }
            (text, thoughts)
        }
    }
}

fn extract_provider_error_value(v: &Value) -> Option<String> {
    let root = v.as_array().and_then(|a| a.first()).unwrap_or(v);
    let err = root.get("error")?;
    if err.is_null() { return None; }
    if let Some(s) = err.as_str() { let t = s.trim(); if !t.is_empty() { return Some(t.to_string()); } }
    if let Some(obj) = err.as_object() {
        let msg = obj.get("message").and_then(|v| v.as_str()).unwrap_or("").trim();
        let code = obj.get("code").and_then(|v| v.as_str()).or_else(|| obj.get("type").and_then(|v| v.as_str())).unwrap_or("").trim();
        if !msg.is_empty() || !code.is_empty() { return Some(if code.is_empty() { msg.to_string() } else { format!("{code}: {msg}") }); }
    }
    None
}

fn extract_finish_reason(resp: &Value) -> Option<String> {
    resp.pointer("/choices/0/finish_reason").and_then(|v| v.as_str()).map(|s| s.to_string())
        .or_else(|| resp.pointer("/candidates/0/finishReason").and_then(|v| v.as_str()).map(|s| s.to_string()))
}

fn tool_calls_to_text(calls: &[(String, String)]) -> Option<String> {
    let mut steps: Vec<Value> = Vec::new();
    for (name, args_raw) in calls {
        let name = name.trim();
        if name.is_empty() { continue; }
        let args: Value = serde_json::from_str(args_raw).unwrap_or_else(|_| json!({"raw": args_raw}));
        steps.push(json!({"tool": name, "args": args}));
    }
    if steps.is_empty() { return None; }
    if steps.len() == 1 { return Some(steps[0].to_string()); }
    Some(json!({"steps": steps}).to_string())
}

fn describe_empty_response(body: &Value, _vendor: SseVendor, finish_reason: Option<&str>, thoughts: &str) -> String {
    let fr = finish_reason.unwrap_or("").to_ascii_lowercase();
    if fr.contains("length") { return "Model output was cut off (finish_reason=length). Increase context/max tokens or reduce prompt size.".into(); }
    if fr.contains("content_filter") || fr.contains("safety") { return format!("Model returned no actionable text (finish_reason={}).", finish_reason.unwrap_or("content_filter")); }
    if !thoughts.trim().is_empty() { return "Model returned reasoning but no actionable text. Use a model/preset that emits final content, or disable reasoning-only output.".into(); }
    let snippet = truncate_snippet(&body.to_string());
    format!("Model returned no actionable text{}.", if snippet.is_empty() { String::new() } else { format!(" Response: {snippet}") })
}

fn describe_empty_stream_response(_vendor: SseVendor, finish_reason: Option<&str>, thoughts: &str) -> String {
    let fr = finish_reason.unwrap_or("").to_ascii_lowercase();
    if fr.contains("length") { return "Model output was cut off (finish_reason=length). Increase context/max tokens or reduce prompt size.".into(); }
    if fr.contains("content_filter") || fr.contains("safety") { return format!("Model returned no actionable text (finish_reason={}).", finish_reason.unwrap_or("content_filter")); }
    if !thoughts.trim().is_empty() { return "Model returned reasoning but no actionable text. Use a model/preset that emits final content, or disable reasoning-only output.".into(); }
    format!("Model returned an empty response{}. Check the local model server logs and model compatibility.", finish_reason.map(|f| format!(" (finish_reason={f})")).unwrap_or_default())
}

fn is_openai_reasoning_model(model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    m.starts_with("o1")
        || m.starts_with("o3")
        || m.starts_with("o4")
        || m.starts_with("gpt-5")
        || m.starts_with("gpt-6")
}

fn gemini_thinking_budget(model: &str, effort: ReasoningEffort) -> Option<u32> {
    let m = model.trim().to_ascii_lowercase();
    if !(m.contains("2.5") || m.contains("gemini-3") || m.contains("gemini-4")) {
        return None;
    }
    let is_flash = m.contains("flash") || m.contains("lite");
    Some(match effort {
        ReasoningEffort::Low => if is_flash { 0 } else { 256 },
        ReasoningEffort::Medium => 1024,
        ReasoningEffort::High => 4096,
        ReasoningEffort::XHigh => 8192,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ChatImage;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_http(
        responses: Vec<(&'static str, String)>,
    ) -> (String, tokio::task::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let mut captured = Vec::new();
            for (content_type, body) in responses {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req_bytes = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len = 0usize;
                let mut header_end = None;
                loop {
                    let n = sock.read(&mut tmp).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.eq_ignore_ascii_case("content-length") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                captured.push(String::from_utf8_lossy(&req_bytes).to_string());
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
                let _ = sock.shutdown().await;
            }
            captured
        });
        (format!("http://{}", addr), handle)
    }

    #[tokio::test]
    async fn openai_byok_streams_sse_and_preserves_multiturn_history() {
        let sse1 = "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"done\\\":\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"\\\"step1\\\"}\"}}]}\n\ndata: [DONE]\n\n".to_string();
        let sse2 = "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"done\\\":\\\"step2\\\"}\"}}]}\n\ndata: [DONE]\n\n".to_string();
        let (base, srv) = spawn_mock_http(vec![
            ("text/event-stream", sse1),
            ("text/event-stream", sse2),
        ])
        .await;

        let client = WarmByokClient::new();
        let cfg = ByokConfig {
            openai_api_key: "sk-test".into(),
            openai_base_url: base,
            ..Default::default()
        };
        let r1 = client
            .send_turn(
                &ProviderKind::OpenAiByok,
                &cfg,
                &TurnRequest {
                    system_prompt: "SYS".into(),
                    prompt: "First turn".into(),
                    images: vec![],
                    model: "gpt-5.4-mini".into(),
                    effort: ReasoningEffort::Low,
                    new_session: true,
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(r1.raw_text, "{\"done\":\"step1\"}");

        let r2 = client
            .send_turn(
                &ProviderKind::OpenAiByok,
                &cfg,
                &TurnRequest {
                    system_prompt: "SYS".into(),
                    prompt: "Second turn".into(),
                    images: vec![],
                    model: "gpt-5.4-mini".into(),
                    effort: ReasoningEffort::Low,
                    new_session: false,
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(r2.raw_text, "{\"done\":\"step2\"}");

        let reqs = srv.await.unwrap();
        assert!(reqs[0].contains("\"reasoning_effort\":\"low\""));
        assert!(!reqs[0].contains("\"temperature\""));
        // Second turn MUST include Turn 1's user + assistant messages in history!
        assert!(reqs[1].contains("First turn"));
        assert!(reqs[1].contains("step1"));
        assert!(reqs[1].contains("Second turn"));
    }

    #[tokio::test]
    async fn anthropic_byok_enables_ephemeral_prompt_caching_and_streams_thinking() {
        let sse = concat!(
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"plan\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"{\\\"done\\\":\\\"ok\\\"}\"}}\n\n"
        )
        .to_string();
        let (base, srv) = spawn_mock_http(vec![("text/event-stream", sse)]).await;

        let client = WarmByokClient::new();
        let cfg = ByokConfig {
            anthropic_api_key: "sk-ant-test".into(),
            anthropic_base_url: base,
            ..Default::default()
        };
        let r = client
            .send_turn(
                &ProviderKind::AnthropicByok,
                &cfg,
                &TurnRequest {
                    system_prompt: "SYS_CACHED".into(),
                    prompt: "Check canvas".into(),
                    images: vec![ChatImage {
                        mime_type: "image/jpeg".into(),
                        base64_data: "XYZ".into(),
                    }],
                    model: "claude-sonnet-5-6".into(),
                    effort: ReasoningEffort::Low,
                    new_session: true,
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(r.thoughts, "plan");
        assert_eq!(r.raw_text, "{\"done\":\"ok\"}");

        let reqs = srv.await.unwrap();
        assert!(reqs[0].contains("\"cache_control\":{\"type\":\"ephemeral\"}"));
        assert!(reqs[0].contains("\"max_tokens\":4096"));
        assert!(reqs[0].contains("\"data\":\"XYZ\""));
    }

    #[tokio::test]
    async fn gemini_byok_streams_sse_thoughts_and_sets_low_thinking_budget() {
        let sse = concat!(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"fast\",\"thought\":true}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"{\\\"done\\\":\\\"gem\\\"}\"}]}}]}\n\n"
        )
        .to_string();
        let (base, srv) = spawn_mock_http(vec![("text/event-stream", sse)]).await;

        let client = WarmByokClient::new();
        let cfg = ByokConfig {
            gemini_api_key: "AIza-test".into(),
            gemini_base_url: base,
            ..Default::default()
        };
        let r = client
            .send_turn(
                &ProviderKind::GeminiByok,
                &cfg,
                &TurnRequest {
                    system_prompt: "SYS_GEM".into(),
                    prompt: "Go".into(),
                    images: vec![],
                    model: "gemini-2.5-flash".into(),
                    effort: ReasoningEffort::Low,
                    new_session: true,
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(r.thoughts, "fast");
        assert_eq!(r.raw_text, "{\"done\":\"gem\"}");

        let reqs = srv.await.unwrap();
        assert!(reqs[0].contains("streamGenerateContent?alt=sse"));
        assert!(reqs[0].contains("\"thinkingBudget\":0"));
    }

    /// "Test API" in Settings shows errors as they are, so they must never contain the key.
    #[tokio::test]
    async fn gemini_errors_do_not_contain_the_api_key() {
        const KEY: &str = "AIza-secret-key";
        let request = TurnRequest {
            system_prompt: String::new(),
            prompt: "Go".into(),
            images: vec![],
            model: "gemini-2.5-flash".into(),
            effort: ReasoningEffort::Low,
            new_session: true,
        };
        let config = |base: String| ByokConfig {
            gemini_api_key: KEY.into(),
            gemini_base_url: base,
            ..Default::default()
        };

        // The provider rejects the request.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut bytes = vec![0u8; 4096];
            let n = sock.read(&mut bytes).await.unwrap();
            sock.write_all(b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            let _ = sock.shutdown().await;
            // Closing with unread request bytes could reset the connection.
            let _ = sock.read_to_end(&mut Vec::new()).await;
            String::from_utf8_lossy(&bytes[..n]).to_string()
        });
        let err = WarmByokClient::new()
            .send_turn(&ProviderKind::GeminiByok, &config(base.clone()), &request, None)
            .await
            .unwrap_err();
        let sent = server.await.unwrap();
        let shown = format!("{err:#}");
        assert!(shown.contains("429"), "{shown}");
        assert!(!shown.contains(KEY), "{shown}");
        assert!(sent.contains(&format!("x-goog-api-key: {KEY}")), "{sent}");
        assert!(!sent.lines().next().unwrap().contains(KEY), "{sent}");

        // The server is gone, so the connection itself fails.
        let err = WarmByokClient::new()
            .send_turn(&ProviderKind::GeminiByok, &config(base.clone()), &request, None)
            .await
            .unwrap_err();
        assert!(!format!("{err:#} {err:?}").contains(KEY), "{err:#}");
        let err = crate::test_byok_connection(&ProviderKind::GeminiByok, &config(base), "")
            .await
            .unwrap_err();
        assert!(!format!("{err:#} {err:?}").contains(KEY), "{err:#}");
    }

    #[tokio::test]
    async fn gemini_connection_test_sends_the_key_as_a_header() {
        let body = r#"{"models":[{"name":"models/gemini-2.5-flash"}]}"#.to_string();
        let (base, srv) = spawn_mock_http(vec![("application/json", body)]).await;
        let cfg = ByokConfig {
            gemini_api_key: "AIza-test".into(),
            gemini_base_url: base,
            ..Default::default()
        };
        let status = crate::test_byok_connection(&ProviderKind::GeminiByok, &cfg, "").await.unwrap();
        assert!(status.contains("1 models visible"), "{status}");
        let reqs = srv.await.unwrap();
        assert!(reqs[0].starts_with("GET /v1beta/models HTTP/1.1"), "{}", reqs[0]);
        assert!(reqs[0].contains("x-goog-api-key: AIza-test"), "{}", reqs[0]);
    }

    /// Network chunks can end anywhere, including inside a multi-byte UTF-8 character.
    #[tokio::test]
    async fn sse_keeps_characters_split_across_network_chunks() {
        let expected = "café 日本語 🚀";
        let events = [
            (ProviderKind::OpenAiByok, json!({"choices": [{"delta": {"content": expected}}]})),
            (ProviderKind::AnthropicByok, json!({
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": expected}
            })),
            (ProviderKind::GeminiByok, json!({
                "candidates": [{"content": {"parts": [{"text": expected}]}}]
            })),
        ];
        for (kind, event) in events {
            // The second form has no trailing newline, so it covers the end-of-stream path.
            for sse in [format!("data: {event}\n\n"), format!("data: {event}")] {
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let base = format!("http://{}", listener.local_addr().unwrap());
                let server = tokio::spawn(async move {
                    let (mut sock, _) = listener.accept().await.unwrap();
                    let mut request = [0u8; 4096];
                    let _ = sock.read(&mut request).await.unwrap();
                    let mut resp = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
                    // One HTTP chunk per byte splits every multi-byte character.
                    for byte in sse.bytes() {
                        resp.extend_from_slice(b"1\r\n");
                        resp.push(byte);
                        resp.extend_from_slice(b"\r\n");
                    }
                    resp.extend_from_slice(b"0\r\n\r\n");
                    sock.write_all(&resp).await.unwrap();
                    let _ = sock.shutdown().await;
                    // Closing with unread request bytes could reset the connection.
                    let _ = sock.read_to_end(&mut Vec::new()).await;
                });
                let cfg = ByokConfig {
                    openai_api_key: "test".into(),
                    openai_base_url: base.clone(),
                    anthropic_api_key: "test".into(),
                    anthropic_base_url: base.clone(),
                    gemini_api_key: "test".into(),
                    gemini_base_url: base,
                    local: Default::default(),
                };
                let request = TurnRequest {
                    system_prompt: String::new(),
                    prompt: "Go".into(),
                    images: vec![],
                    model: "test-model".into(),
                    effort: ReasoningEffort::Low,
                    new_session: true,
                };
                let (delta_tx, mut delta_rx) = mpsc::unbounded_channel();
                let reply = WarmByokClient::new()
                    .send_turn(&kind, &cfg, &request, Some(delta_tx))
                    .await
                    .unwrap();
                server.await.unwrap();
                assert_eq!(reply.raw_text, expected, "{kind:?}");
                assert!(matches!(delta_rx.try_recv(), Ok(TurnDelta::Text(t)) if t == expected));
            }
        }
    }

    #[tokio::test]
    async fn byok_errors_preserve_provider_reason_for_diagnosis_and_redact_keys() {
        use buadive_core::{diagnose_provider_error, FailureDiagnosis, NetworkSnapshot, NetworkStatus};

        let healthy = NetworkSnapshot {
            status: NetworkStatus::Healthy { rtt_ms: 25 },
            ..Default::default()
        };

        let cases = [
            (
                ProviderKind::OpenAiByok,
                "OpenAI",
                "429 Too Many Requests",
                r#"{"error":{"message":"You exceeded your current quota, please check your plan.","type":"insufficient_quota","code":"insufficient_quota"}}"#,
                "sk-secret-openai",
                FailureDiagnosis::QuotaExceeded,
                "quota reached",
            ),
            (
                ProviderKind::AnthropicByok,
                "Anthropic",
                "400 Bad Request",
                r#"{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API."}}"#,
                "sk-ant-secret",
                FailureDiagnosis::QuotaExceeded,
                "quota reached",
            ),
            (
                ProviderKind::GeminiByok,
                "Gemini",
                "400 Bad Request",
                r#"[{"error":{"code":400,"message":"API key not valid. Please pass a valid API key. (AIza-secret-echo)","status":"INVALID_ARGUMENT"}}]"#,
                "AIza-secret-echo",
                FailureDiagnosis::AuthRequired,
                "Settings",
            ),
        ];

        for (kind, provider_name, status_line, body, secret, expected_diag, expected_hint) in cases {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let status_owned = status_line.to_string();
            let body_owned = body.to_string();
            let server = tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req_buf = vec![0u8; 4096];
                let _ = sock.read(&mut req_buf).await.unwrap();
                let resp = format!(
                    "HTTP/1.1 {status_owned}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_owned}",
                    body_owned.len()
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
                let _ = sock.shutdown().await;
                let _ = sock.read_to_end(&mut Vec::new()).await;
            });

            let cfg = ByokConfig {
                openai_api_key: secret.into(),
                openai_base_url: base.clone(),
                anthropic_api_key: secret.into(),
                anthropic_base_url: base.clone(),
                gemini_api_key: secret.into(),
                gemini_base_url: base,
                local: Default::default(),
            };
            let request = TurnRequest {
                system_prompt: String::new(),
                prompt: "Go".into(),
                images: vec![],
                model: "test-model".into(),
                effort: ReasoningEffort::Low,
                new_session: true,
            };

            let err = WarmByokClient::new()
                .send_turn(&kind, &cfg, &request, None)
                .await
                .unwrap_err();
            server.await.unwrap();

            let shown = format!("{err:#}");
            assert!(!shown.contains(secret), "secret leaked for {provider_name}: {shown}");
            let (diag, msg) = diagnose_provider_error(&shown, "test-model", provider_name, &healthy);
            assert_eq!(diag, expected_diag, "wrong diagnosis for {provider_name} raw={shown} msg={msg}");
            assert!(msg.contains(expected_hint), "unexpected msg for {provider_name}: {msg} (raw={shown})");
        }
    }
}
