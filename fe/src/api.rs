use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use crate::vision::Kind;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

pub type Result<T> = std::result::Result<T, ApiError>;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub message: String,
    pub param: Option<String>,
    pub status: StatusCode,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn bad(message: impl Into<String>, param: &str) -> Self {
        Self {
            message: message.into(),
            param: (!param.is_empty()).then(|| param.into()),
            status: StatusCode::BAD_REQUEST,
            code: None,
        }
    }
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            ..Self::bad(message, "")
        }
    }
    pub fn model(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            ..Self::bad(message, "")
        }
    }
    pub fn body(&self) -> Value {
        let kind = if self.status.is_client_error() {
            "invalid_request_error"
        } else {
            "server_error"
        };
        json!({"error": {
            "message": self.message,
            "type": kind,
            "param": self.param,
            "code": self.code
        }})
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

pub fn number(
    req: &Value,
    key: &str,
    default: f64,
    low: f64,
    high: f64,
    integer: bool,
) -> Result<f64> {
    let value = match req.get(key).filter(|v| !v.is_null()) {
        Some(v) => v
            .as_f64()
            .ok_or_else(|| ApiError::bad(format!("Invalid {key}"), key))?,
        None => default,
    };
    if !value.is_finite() || value < low || value > high || (integer && value.fract() != 0.) {
        return Err(ApiError::bad(format!("Invalid {key}"), key));
    }
    Ok(value)
}

#[derive(Debug, Clone)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u32,
    pub min_tokens: u32,
    pub min_p: f32,
    pub presence: f32,
    pub frequency: f32,
    pub repetition: f32,
    pub repeat_last_n: i32,
    pub bias: Vec<(u32, f32)>,
}

impl Sampling {
    // defaults: what a value the request leaves out (absent or null) is, where it names one (recommended)
    pub fn parse(req: &Value, vocab: usize, defaults: &Value) -> Result<Self> {
        let n = |k, d, l, h| number(req, k, defaults[k].as_f64().unwrap_or(d), l, h, false).map(|v| v as f32);
        let i = |k, d, l, h| number(req, k, defaults[k].as_f64().unwrap_or(d), l, h, true);
        let top_p = n("top_p", 0.95, 0., 1.)?;
        if top_p == 0. {
            return Err(ApiError::bad("top_p must be greater than zero", "top_p"));
        }
        let seed = i("seed", -1., -1., u32::MAX as f64)?;
        let mut bias = Vec::new();
        if let Some(b) = req.get("logit_bias").filter(|v| !v.is_null()) {
            for (key, value) in b
                .as_object()
                .ok_or_else(|| ApiError::bad("logit_bias must be an object", "logit_bias"))?
            {
                let token: u32 = key.parse().map_err(|_| {
                    ApiError::bad("logit_bias keys must be token IDs", "logit_bias")
                })?;
                if token as usize >= vocab {
                    return Err(ApiError::bad(
                        "logit_bias token outside the vocabulary",
                        "logit_bias",
                    ));
                }
                bias.push((
                    token,
                    number(
                        &json!({"logit_bias": value}),
                        "logit_bias",
                        0.,
                        -100.,
                        100.,
                        false,
                    )? as f32,
                ));
            }
        }
        Ok(Self {
            temperature: n("temperature", 1., 0., 2.)?,
            top_p,
            top_k: i("top_k", 20., -1., vocab as f64)?.max(0.) as u32,
            seed: if seed < 0. {
                (crate::unix_nanos() & 0x7fffffff) as u32
            } else {
                seed as u32
            },
            min_tokens: i("min_tokens", 0., 0., 1048576.)? as u32,
            min_p: n("min_p", 0., 0., 1.)?,
            presence: n("presence_penalty", 0., -2., 2.)?,
            frequency: n("frequency_penalty", 0., -2., 2.)?,
            repetition: n("repetition_penalty", 1., 0.000001, f64::MAX)?,
            repeat_last_n: i("repeat_last_n", 64., -1., 1048576.)? as i32,
            bias,
        })
    }
}

// A chat's sampling defaults by model id and whether its prompt opens the reasoning: the model card's recommendation
// (Qwen3.5 9B's for general tasks; DeepSeek's, GLM's and Mistral 5 Nano's one set, the last without top-k; Inkling's
// card states none: Sampling's own defaults), without the Qwen cards' presence penalty: one costs the engine its plain
// sampling path and MTP chains.
pub fn recommended(model: &str, thinking: bool) -> Value {
    let qwen = |temperature, top_p| {
        json!({"temperature":temperature,"top_p":top_p,"top_k":20,"min_p":0.0,"repetition_penalty":1.0})
    };
    match (model, thinking) {
        ("qfn" | "27b" | "35b" | "9b", true) => qwen(1.0, 0.95),
        ("qfn" | "27b" | "35b" | "9b", false) => qwen(0.7, 0.8),
        ("dsf", _) => json!({"temperature":1.0,"top_p":1.0}),
        ("glm", _) => json!({"temperature":1.0,"top_p":0.95}),
        ("m5n", _) => json!({"temperature":1.0,"top_p":1.0,"min_p":0.005,"top_k":0}),
        _ => json!({}),
    }
}

pub fn limits(req: &Value, prompt: usize, context: usize, default: usize) -> Result<usize> {
    let key = if !req["max_completion_tokens"].is_null() {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };
    let exceeded = |message: String, param| ApiError {
        code: Some("context_length_exceeded"),
        ..ApiError::bad(message, param)
    };
    if prompt >= context {
        return Err(exceeded(
            format!("The prompt has {prompt} tokens; maximum context length is {context}"),
            "messages",
        ));
    }
    // as llama.cpp: an output limit past the context's end stops there (finish_reason "length")
    let maximum = number(req, key, default as f64, 1., context as f64, true)? as usize;
    let maximum = maximum.min(context - prompt);
    if number(req, "min_tokens", 0., 0., context as f64, true)? as usize > maximum {
        return Err(ApiError::bad(
            "min_tokens exceeds the output limit",
            "min_tokens",
        ));
    }
    Ok(maximum)
}

// The reasoning budget: a safety net for runaway thinking. The template asks for the effort and the model normally
// ends its reasoning well within it; past the budget the engine ends it with thinking_close, so the turn still answers
// or acts. As llama.cpp, a request's reasoning_budget_tokens (or thinking_budget_tokens) is the budget in tokens (0:
// close at once; -1: the server's). The server's is the reasoning_budget setting (rt/config.h), a share of the output
// limit: off, auto (by the effort), percent (reasoning_budget_percent) or custom (reasoning_budget_levels, by the effort).
pub fn reasoning_budget(req: &Value, setting: [&str; 3], effort: &str, maximum: usize) -> Result<Option<usize>> {
    let key = if req.get("reasoning_budget_tokens").is_some_and(|v| !v.is_null()) {
        "reasoning_budget_tokens"
    } else {
        "thinking_budget_tokens"
    };
    let tokens = number(req, key, -1., -1., 1048576., true)?;
    if tokens >= 0. {
        return Ok(Some(tokens as usize));
    }
    let [mode, percent, levels] = setting;
    let level = match effort {
        "low" => 0,
        "medium" => 1,
        _ => 2,
    };
    let share = match mode {
        "off" => return Ok(None),
        "percent" => percent.parse().ok(),
        "custom" => levels.split(',').nth(level).and_then(|s| s.trim().parse().ok()),
        _ => None,
    };
    Ok(Some(maximum * share.unwrap_or(AUTO_BUDGET[level]) / 100))
}
// auto: percent of the output limit at low, medium and high reasoning effort (the template's low, medium and xhigh;
// Qwen4's low, and high or xhigh: a request's medium is its high; GLM's and Mistral's low, and high or max)
const AUTO_BUDGET: [usize; 3] = [25, 50, 75];

// In the model's own voice, after the phrase Qwen3 uses for its thinking budget; an agent's turn is told to act now
// and to grow a large deliverable over later turns, rather than to plan it all again. Qwen4's, GLM's and Mistral's
// turns are compact: no newlines around </think> (Mistral's [/THINK]).
pub fn thinking_close(tools: bool, kind: Kind) -> String {
    let words = if tools {
        "Considering the limited time by the user, I have to stop thinking and act on what I have now: \
         the next step, taken directly. For a large deliverable, I'll write a minimal working version first \
         and extend it in later steps."
    } else {
        "Considering the limited time by the user, I have to give the solution based on the thinking directly now."
    };
    let end = match kind {
        Kind::Qwen4 | Kind::Glm => "</think>",
        Kind::Mistral => "[/THINK]",
        _ => "\n</think>\n\n",
    };
    format!("\n\n{words}{end}")
}

pub fn stop_strings(req: &Value) -> Result<Vec<String>> {
    let values = match &req["stop"] {
        Value::Null => return Ok(Vec::new()),
        Value::String(s) => vec![Value::String(s.clone())],
        Value::Array(v) => v.clone(),
        _ => {
            return Err(ApiError::bad(
                "stop must be a string or a list of nonempty strings",
                "stop",
            ));
        }
    };
    values
        .iter()
        .map(|v| {
            v.as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    ApiError::bad(
                        "stop must be a string or a list of nonempty strings",
                        "stop",
                    )
                })
        })
        .collect()
}

pub fn token_stops(
    req: &Value,
    vocab: usize,
    eos: impl IntoIterator<Item = u32>,
) -> Result<Vec<u32>> {
    let mut ids = BTreeSet::new();
    if let Some(value) = req.get("stop_token_ids").filter(|v| !v.is_null()) {
        let invalid = || {
            ApiError::bad(
                "stop_token_ids must be vocabulary token IDs",
                "stop_token_ids",
            )
        };
        for id in value.as_array().ok_or_else(invalid)? {
            let id = id
                .as_u64()
                .filter(|n| *n < vocab as u64)
                .ok_or_else(invalid)?;
            ids.insert(id as u32);
        }
    }
    if req["ignore_eos"] != true {
        ids.extend(eos);
    }
    Ok(ids.into_iter().collect())
}

pub struct ChatOptions {
    pub messages: Value,
    pub template: Map<String, Value>,
    pub tools: Vec<Value>,
    pub required: bool,
}

pub fn chat_options(req: &Value, kind: Kind) -> Result<ChatOptions> {
    if req.get("n").is_some_and(|n| n != 1) {
        return Err(ApiError::bad("Only n=1 is supported", "n"));
    }
    if req["logprobs"] == true || req["top_logprobs"].as_u64().is_some_and(|n| n > 0) {
        return Err(ApiError::bad(
            "Log probabilities are not supported",
            "logprobs",
        ));
    }
    if let Some(fmt) = req.get("response_format").filter(|v| !v.is_null())
        && (!fmt.is_object() || fmt.get("type").is_some_and(|t| t != "text"))
    {
        return Err(ApiError::bad(
            "Constrained JSON output is not supported",
            "response_format",
        ));
    }
    let mut messages = req["messages"]
        .as_array()
        .filter(|m| !m.is_empty())
        .cloned()
        .ok_or_else(|| ApiError::bad("messages must be a nonempty list", "messages"))?;
    for message in &mut messages {
        if !matches!(
            message["role"].as_str(),
            Some("system" | "developer" | "user" | "assistant" | "tool")
        ) {
            return Err(ApiError::bad("Invalid message role", "messages"));
        }
        if message["role"] == "developer" {
            message["role"] = json!("system");
        }
        if message["content"].is_null() {
            message["content"] = json!("");
        }
        if !message["content"].is_string() && !message["content"].is_array() {
            return Err(ApiError::bad("Invalid message content", "messages"));
        }
        if message["role"] == "system"
            && let Some(parts) = message["content"].as_array()
        {
            let mut text = String::new();
            for part in parts {
                if part["type"] != "text" || !part["text"].is_string() {
                    return Err(ApiError::bad(
                        "System message content must be text",
                        "messages",
                    ));
                }
                text.push_str(part["text"].as_str().unwrap());
            }
            message["content"] = json!(text);
        }
        if let Some(calls) = message.get_mut("tool_calls").filter(|v| !v.is_null()) {
            for call in calls
                .as_array_mut()
                .ok_or_else(|| ApiError::bad("tool_calls must be a list", "messages"))?
            {
                let function = call
                    .get_mut("function")
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| ApiError::bad("Invalid tool-call history", "messages"))?;
                if let Some(args) = function.get("arguments").and_then(Value::as_str) {
                    let parsed = serde_json::from_str(args).map_err(|_| {
                        ApiError::bad("Tool-call history has invalid JSON arguments", "messages")
                    })?;
                    function.insert("arguments".into(), parsed);
                }
                if function.get("arguments").is_some_and(|v| !v.is_object()) {
                    return Err(ApiError::bad(
                        "Tool arguments must be an object",
                        "messages",
                    ));
                }
            }
        }
    }
    // the system messages as one at the start (Mistral's template keeps each where it stands, as mistral-common does)
    let systems = messages
        .iter()
        .filter(|m| m["role"] == "system")
        .map(|m| m["content"].as_str().unwrap())
        .collect::<Vec<_>>();
    if kind != Kind::Mistral && !systems.is_empty() && (systems.len() > 1 || messages[0]["role"] != "system") {
        let system = systems.join("\n\n");
        messages.retain(|m| m["role"] != "system");
        messages.insert(0, json!({"role":"system", "content":system}));
    }
    let mut tools = match req.get("tools").filter(|v| !v.is_null()) {
        None => Vec::new(),
        Some(v) => v
            .as_array()
            .cloned()
            .ok_or_else(|| ApiError::bad("tools must contain function definitions", "tools"))?,
    };
    for tool in &tools {
        let f = &tool["function"];
        if tool["type"] != "function"
            || f["name"].as_str().is_none_or(str::is_empty)
            || f.get("parameters").is_some_and(|p| !p.is_object())
        {
            return Err(ApiError::bad("Invalid function definition", "tools"));
        }
        if f["strict"] == true {
            return Err(ApiError::bad(
                "Strict JSON-schema tool constraints are not supported",
                "tools",
            ));
        }
    }
    let choice = req.get("tool_choice").cloned().unwrap_or(json!("auto"));
    let selected = choice["function"]["name"].as_str();
    if !matches!(choice.as_str(), Some("auto" | "none" | "required")) && selected.is_none() {
        return Err(ApiError::bad("Invalid tool_choice", "tool_choice"));
    }
    let required = choice != "auto" && choice != "none";
    if let Some(name) = selected {
        tools.retain(|t| t["function"]["name"] == name);
    }
    if required && tools.is_empty() {
        return Err(ApiError::bad(
            "tool_choice requires an available function",
            "tool_choice",
        ));
    }
    if choice == "none" {
        tools.clear();
    }
    let mut template = match req.get("chat_template_kwargs").filter(|v| !v.is_null()) {
        None => Map::new(),
        Some(v) => v.as_object().cloned().ok_or_else(|| {
            ApiError::bad(
                "chat_template_kwargs must be an object",
                "chat_template_kwargs",
            )
        })?,
    };
    if let Some(v) = req.get("enable_thinking") {
        template.insert("enable_thinking".into(), v.clone());
    }
    if template
        .get("enable_thinking")
        .is_some_and(|v| !v.is_boolean())
    {
        return Err(ApiError::bad(
            "enable_thinking must be boolean",
            "enable_thinking",
        ));
    }
    if req
        .get("stream_options")
        .is_some_and(|v| !v.is_null() && !v.is_object())
    {
        return Err(ApiError::bad(
            "stream_options must be an object",
            "stream_options",
        ));
    }
    let effort = req
        .get("reasoning_effort")
        .or_else(|| template.get("reasoning_effort"))
        .filter(|v| !v.is_null())
        .cloned();
    // Inkling's template takes the names (none: 0) and a number 0 - 0.99 as they are, and has no switch for thinking:
    // enable_thinking false is none, its least effort, which still thinks (its model card; kept from a thinking block,
    // or given an empty one, it writes its reasoning as the answer or opens another). The others get Qwen's low,
    // medium and xhigh (none also turns thinking off). Qwen4's template takes low, high, xhigh and off (also taken
    // here; none and minimal are off, medium is high) and raises when enable_thinking contradicts the effort, so the
    // effort sets both; without one, enable_thinking false alone is its off. GLM's takes low and high, anything else
    // is max (also taken here), and has no switch for thinking: none and minimal are low, medium is high, xhigh is
    // max, and enable_thinking false alone is low. Mistral's takes low, high and max (its default high) and has no
    // switch either (its model has no thinking off): mapped as GLM's.
    if kind == Kind::Glm || kind == Kind::Mistral {
        let names = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
        let effort = match &effort {
            Some(e) => Some(e.as_str().filter(|e| names.contains(e)).ok_or_else(|| {
                ApiError::bad("Invalid reasoning_effort", "reasoning_effort")
            })?),
            None => (template.get("enable_thinking") == Some(&json!(false))).then_some("low"),
        };
        if let Some(effort) = effort {
            let effort = match effort {
                "none" | "minimal" => "low",
                "medium" => "high",
                "xhigh" => "max",
                e => e,
            };
            template.insert("reasoning_effort".into(), json!(effort));
        }
        // GLM's model card's setting for chat (its template's default keeps every turn's reasoning): earlier turns'
        // reasoning is dropped, the turns since the last user message (an agent's tool loop) keep theirs; a client's
        // clear_thinking false keeps them all
        if kind == Kind::Glm {
            template.entry("clear_thinking").or_insert(json!(true));
        }
    } else if kind == Kind::Inkling {
        let names = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
        if let Some(effort) = &effort
            && !effort.as_str().is_some_and(|e| names.contains(&e))
            && !effort.as_f64().is_some_and(|n| (0.0..=0.99).contains(&n))
        {
            return Err(ApiError::bad("Invalid reasoning_effort", "reasoning_effort"));
        }
        let off = template.get("enable_thinking") == Some(&json!(false));
        if let Some(effort) = effort.or_else(|| off.then(|| json!("none"))) {
            template.insert("reasoning_effort".into(), effort);
        }
    } else if let Some(effort) = effort {
        let effort = effort
            .as_str()
            .ok_or_else(|| ApiError::bad("Invalid reasoning_effort", "reasoning_effort"))?;
        if !["none", "minimal", "low", "medium", "high", "xhigh"].contains(&effort)
            && !(kind == Kind::Qwen4 && effort == "off")
        {
            return Err(ApiError::bad(
                "Invalid reasoning_effort",
                "reasoning_effort",
            ));
        }
        if kind == Kind::Qwen4 {
            let effort = match effort {
                "none" | "minimal" => "off",
                "medium" => "high",
                e => e,
            };
            template.insert("enable_thinking".into(), json!(effort != "off"));
            template.insert("reasoning_effort".into(), json!(effort));
        } else {
            template.insert("enable_thinking".into(), json!(effort != "none"));
            template.insert(
                "reasoning_effort".into(),
                json!(match effort {
                    "none" | "minimal" => "low",
                    "high" => "xhigh",
                    e => e,
                }),
            );
        }
    }
    template.insert("tools".into(), json!(tools));
    let mut instructions = Vec::new();
    if required {
        instructions.push(format!(
            "You must call {} to answer this request.",
            selected.unwrap_or("one of the supplied tools")
        ));
    }
    if !tools.is_empty() && req["parallel_tool_calls"] == false {
        instructions.push("Call at most one tool in this turn.".into());
    }
    if !instructions.is_empty() {
        let instructions = instructions.join(" ");
        if messages[0]["role"] == "system" {
            messages[0]["content"] = json!(format!(
                "{instructions}\n\n{}",
                messages[0]["content"].as_str().unwrap()
            ));
        } else {
            messages.insert(0, json!({"role":"system", "content":instructions}));
        }
    }
    Ok(ChatOptions {
        messages: json!(messages),
        template,
        tools,
        required,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_budgets() {
        let budget = |req: Value, setting, effort| reasoning_budget(&req, setting, effort, 100_000).unwrap();
        let auto = ["auto", "50", "25,50,75"];
        assert_eq!(budget(json!({}), auto, "low"), Some(25_000));
        assert_eq!(budget(json!({}), auto, "medium"), Some(50_000));
        assert_eq!(budget(json!({}), auto, "xhigh"), Some(75_000));
        assert_eq!(budget(json!({}), ["", "", ""], "xhigh"), Some(75_000)); // no settings yet: auto
        assert_eq!(budget(json!({}), ["off", "50", ""], "low"), None);
        assert_eq!(budget(json!({}), ["percent", "40", ""], "low"), Some(40_000));
        assert_eq!(budget(json!({}), ["custom", "", "10, 20, 30"], "medium"), Some(20_000));
        assert_eq!(budget(json!({}), ["custom", "", "10"], "xhigh"), Some(75_000)); // a missing level: auto's
        assert_eq!(budget(json!({"reasoning_budget_tokens": 0}), auto, "low"), Some(0));
        assert_eq!(budget(json!({"thinking_budget_tokens": 900}), ["off", "", ""], "low"), Some(900));
        assert_eq!(budget(json!({"reasoning_budget_tokens": -1}), auto, "low"), Some(25_000)); // -1: the server's
        assert!(reasoning_budget(&json!({"reasoning_budget_tokens": "x"}), auto, "low", 1024).is_err());
        assert!(reasoning_budget(&json!({"reasoning_budget_tokens": -2}), auto, "low", 1024).is_err());
        assert_eq!(budget(json!({}), auto, "high"), Some(75_000)); // Qwen4's high (a request's medium or high)
        let close = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking \
                     directly now.";
        assert_eq!(thinking_close(false, Kind::Qwen), format!("{close}\n</think>\n\n"));
        assert_eq!(thinking_close(false, Kind::Qwen4), format!("{close}</think>"));
        assert!(thinking_close(true, Kind::DeepSeek).ends_with(" in later steps.\n</think>\n\n"));
        assert!(thinking_close(true, Kind::Qwen4).ends_with(" in later steps.</think>"));
        assert_eq!(thinking_close(false, Kind::Glm), format!("{close}</think>"));
        assert_eq!(thinking_close(false, Kind::Mistral), format!("{close}[/THINK]"));
    }

    #[test]
    fn recommended_sampling() {
        let parse = |req: Value, model, thinking| Sampling::parse(&req, 1000, &recommended(model, thinking)).unwrap();
        let s = parse(json!({}), "35b", false);
        assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p, s.presence, s.repetition), (0.7, 0.8, 20, 0., 0., 1.));
        let s = parse(json!({}), "qfn", true);
        assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p, s.presence, s.repetition), (1., 0.95, 20, 0., 0., 1.));
        assert_eq!((parse(json!({}), "9b", true).presence, parse(json!({}), "27b", false).top_p), (0., 0.8));
        let s = parse(json!({}), "dsf", false);
        assert_eq!((s.temperature, s.top_p, s.top_k, s.presence), (1., 1., 20, 0.));
        let s = parse(json!({}), "glm", true);
        assert_eq!((s.temperature, s.top_p, s.top_k, s.presence), (1., 0.95, 20, 0.));
        let s = parse(json!({}), "m5n", false);
        assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p, s.presence), (1., 1., 0, 0.005, 0.));
        // the request's values win; null leaves one out
        let s = parse(json!({"temperature":0.2,"presence_penalty":1.5,"top_p":null,"seed":7}), "35b", false);
        assert_eq!((s.temperature, s.presence, s.top_p, s.seed), (0.2, 1.5, 0.8, 7));
        // without a recommendation (Inkling's card, a completion): Sampling's own
        for s in [parse(json!({}), "ink", false), Sampling::parse(&json!({}), 1000, &Value::Null).unwrap()] {
            assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p, s.presence, s.repetition), (1., 0.95, 20, 0., 0., 1.));
        }
    }

    #[test]
    fn reasoning_efforts() {
        let options = |extra: Value, kind| {
            let mut req = json!({"messages":[{"role":"user","content":"Hi."}]});
            req.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            chat_options(&req, kind)
                .map(|o| ["reasoning_effort", "enable_thinking"].map(|k| o.template.get(k).cloned()))
        };
        let inkling = |extra| options(extra, Kind::Inkling).map(|[effort, _]| effort);
        assert_eq!(inkling(json!({"reasoning_effort":"none"})).unwrap(), Some(json!("none")));
        assert_eq!(inkling(json!({"reasoning_effort":"max"})).unwrap(), Some(json!("max")));
        assert_eq!(inkling(json!({"chat_template_kwargs":{"reasoning_effort":0.5}})).unwrap(), Some(json!(0.5)));
        assert_eq!(inkling(json!({"enable_thinking":false})).unwrap(), Some(json!("none")));
        assert_eq!(inkling(json!({"enable_thinking":false,"reasoning_effort":"high"})).unwrap(), Some(json!("high")));
        assert_eq!(inkling(json!({})).unwrap(), None);
        assert!(inkling(json!({"reasoning_effort":1})).is_err());
        assert!(inkling(json!({"reasoning_effort":"extreme"})).is_err());
        let qwen = |extra| options(extra, Kind::Qwen).unwrap();
        assert_eq!(qwen(json!({"reasoning_effort":"none"})), [Some(json!("low")), Some(json!(false))]);
        assert_eq!(qwen(json!({"reasoning_effort":"high"})), [Some(json!("xhigh")), Some(json!(true))]);
        assert!(options(json!({"reasoning_effort":"max"}), Kind::Qwen).is_err());
        assert!(options(json!({"reasoning_effort":"off"}), Kind::Qwen).is_err());
        assert!(options(json!({"reasoning_effort":0.5}), Kind::DeepSeek).is_err());
        // GLM's template takes low and high (else max) and has no thinking switch: every name is one of the three,
        // top level or in chat_template_kwargs, whatever enable_thinking says; enable_thinking false alone is low
        let glm = |extra| options(extra, Kind::Glm).map(|[effort, _]| effort);
        for (effort, want) in [("none", "low"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"),
                               ("xhigh", "max"), ("max", "max")] {
            assert_eq!(glm(json!({"reasoning_effort":effort})).unwrap(), Some(json!(want)));
            let kwargs = json!({"chat_template_kwargs":{"reasoning_effort":effort},"enable_thinking":false});
            assert_eq!(glm(kwargs).unwrap(), Some(json!(want)));
        }
        assert_eq!(glm(json!({})).unwrap(), None); // the template's: max
        assert_eq!(glm(json!({"enable_thinking":true})).unwrap(), None);
        assert_eq!(glm(json!({"enable_thinking":false})).unwrap(), Some(json!("low")));
        assert!(glm(json!({"reasoning_effort":"off"})).is_err());
        assert!(glm(json!({"reasoning_effort":0.5})).is_err());
        // Mistral's takes low, high and max (its default high) and has no thinking switch: as GLM's
        let mistral = |extra| options(extra, Kind::Mistral).map(|[effort, _]| effort);
        for (effort, want) in [("none", "low"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"),
                               ("xhigh", "max"), ("max", "max")] {
            assert_eq!(mistral(json!({"reasoning_effort":effort})).unwrap(), Some(json!(want)));
            let kwargs = json!({"chat_template_kwargs":{"reasoning_effort":effort},"enable_thinking":false});
            assert_eq!(mistral(kwargs).unwrap(), Some(json!(want)));
        }
        assert_eq!(mistral(json!({})).unwrap(), None); // the template's: high
        assert_eq!(mistral(json!({"enable_thinking":false})).unwrap(), Some(json!("low")));
        assert!(mistral(json!({"reasoning_effort":"off"})).is_err());
        assert!(mistral(json!({"reasoning_effort":0.5})).is_err());
        // clear_thinking: true unless the client sets it
        let clear = |kwargs: Value, kind| {
            let req = json!({"messages":[{"role":"user","content":"Hi."}],"chat_template_kwargs":kwargs});
            chat_options(&req, kind).unwrap().template.get("clear_thinking").cloned()
        };
        assert_eq!(clear(json!({}), Kind::Glm), Some(json!(true)));
        assert_eq!(clear(json!({"clear_thinking":false}), Kind::Glm), Some(json!(false)));
        assert_eq!(clear(json!({}), Kind::Qwen4), None);
        assert_eq!(clear(json!({}), Kind::Mistral), None);
        // Qwen4's template takes low, high, xhigh and off (its default high) and raises on enable_thinking against the
        // effort: whatever is taken here, top level or in chat_template_kwargs, is something it renders
        let renders = |[effort, thinking]: &[Option<Value>; 2]| {
            let effort = effort.as_ref().map(|e| e.as_str().unwrap());
            effort.is_none_or(|e| ["low", "high", "xhigh", "off"].contains(&e))
                && match thinking.as_ref().map(|t| t.as_bool().unwrap()) {
                    Some(true) => effort != Some("off"),
                    Some(false) => effort.is_none_or(|e| e == "off"),
                    None => true,
                }
        };
        let efforts = [None, Some("none"), Some("minimal"), Some("low"), Some("medium"), Some("high"), Some("xhigh"),
                       Some("off"), Some("max")];
        for effort in efforts {
            for thinking in [None, Some(true), Some(false)] {
                for kwargs in [false, true] {
                    let mut set = Map::new();
                    if let Some(e) = effort {
                        set.insert("reasoning_effort".into(), json!(e));
                    }
                    if let Some(t) = thinking {
                        set.insert("enable_thinking".into(), json!(t));
                    }
                    let extra = if kwargs { json!({"chat_template_kwargs":set}) } else { json!(set) };
                    let Ok(got) = options(extra, Kind::Qwen4) else {
                        assert_eq!(effort, Some("max"));
                        continue;
                    };
                    assert!(renders(&got), "{effort:?} {thinking:?}: {got:?}");
                    let want = match effort {
                        None => [None, thinking.map(|t| json!(t))], // the template's: high, or off
                        Some("none" | "minimal" | "off") => [Some(json!("off")), Some(json!(false))],
                        Some("medium") => [Some(json!("high")), Some(json!(true))],
                        Some(e) => [Some(json!(e)), Some(json!(true))],
                    };
                    assert_eq!(got, want);
                }
            }
        }
    }

    // system messages become one at the start, except Mistral's, which stay where they stand
    #[test]
    fn system_messages() {
        let req = json!({"messages":[{"role":"system","content":"a"},{"role":"user","content":"u"},
                                     {"role":"developer","content":[{"type":"text","text":"b"}]},{"role":"user","content":"v"}]});
        let roles = |kind| {
            let messages = chat_options(&req, kind).unwrap().messages;
            messages.as_array().unwrap().iter().map(|m| format!("{}:{}", m["role"].as_str().unwrap(), m["content"].as_str().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(roles(Kind::Qwen), ["system:a\n\nb", "user:u", "user:v"]);
        assert_eq!(roles(Kind::Mistral), ["system:a", "user:u", "system:b", "user:v"]);
    }
}
