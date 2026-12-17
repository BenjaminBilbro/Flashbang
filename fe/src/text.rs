use crate::{
    api::{ApiError, Result},
    tokenizer::Tokens,
    vision::Kind,
};
use serde_json::{Map, Value, json};
use std::sync::Arc;

fn suffix_overlap(text: &str, tag: &str) -> usize {
    tag.char_indices()
        .map(|(i, _)| i)
        .filter(|&i| i > 0 && text.ends_with(&tag[..i]))
        .max()
        .unwrap_or(0)
}

pub struct StopText {
    stops: Vec<String>,
    pending: String,
    pub hit: bool,
}
impl StopText {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            pending: String::new(),
            hit: false,
        }
    }
    pub fn push(&mut self, text: &str, final_piece: bool) -> String {
        if self.hit {
            return String::new();
        }
        self.pending.push_str(text);
        if let Some(end) = self.stops.iter().filter_map(|s| self.pending.find(s)).min() {
            self.hit = true;
            self.pending.truncate(end);
            return std::mem::take(&mut self.pending);
        }
        let hold = if final_piece {
            0
        } else {
            self.stops
                .iter()
                .map(|s| suffix_overlap(&self.pending, s))
                .max()
                .unwrap_or(0)
        };
        let tail = self.pending.split_off(self.pending.len() - hold);
        std::mem::replace(&mut self.pending, tail)
    }
}

// Inkling's message blocks (its chat template; llama.cpp's common/parsers/inkling.cpp)
const INK_MODEL: &str = "<|message_model|>";
const INK_THINK: &str = "<|content_thinking|>";
const INK_TEXT: &str = "<|content_text|>";
const INK_CALL: &str = "<|content_invoke_tool_json|>";
const INK_END: &str = "<|end_message|>";

// Inkling's turn, blocks of <|message_model|>[name]<|content_KIND|>...<|end_message|> (then the end of the turn's
// token): a thinking block's text is reasoning, a text block's content; a tool call's block goes on to ToolText as
// content from its content tag through its end tag
#[derive(Default)]
pub struct Blocks {
    tail: String,
    open: &'static str, // the open block's content tag, "" between blocks
}
impl Blocks {
    pub fn route(&mut self, text: &str, final_piece: bool) -> (String, String) {
        self.tail.push_str(text);
        let (mut reasoning, mut content) = (String::new(), String::new());
        loop {
            if self.open.is_empty() {
                // a header, held up to its first tag: a content tag opens a block, another special token is dropped;
                // text that cannot be a header (a space before the tag) is a text block
                let rest = self.tail.trim_start();
                let rest = rest.strip_prefix(INK_MODEL).unwrap_or(rest);
                let head = &rest[..rest.find("|>").map_or(rest.len(), |n| n + 2)];
                let blank = head.contains(char::is_whitespace);
                if !final_piece && !blank && !head.ends_with("|>") {
                    break;
                }
                match head.find("<|").filter(|_| !blank && head.ends_with("|>")) {
                    Some(at) if head[at..].starts_with("<|content_") => {
                        self.open = match &head[at..] {
                            INK_THINK => INK_THINK,
                            INK_CALL => INK_CALL,
                            _ => INK_TEXT,
                        };
                        if self.open == INK_CALL {
                            content.push_str(INK_CALL);
                        }
                        self.tail = rest[head.len()..].to_owned();
                    }
                    Some(at) => self.tail = format!("{}{}", &head[..at], &rest[head.len()..]),
                    None => {
                        self.open = INK_TEXT;
                        self.tail = rest.to_owned();
                    }
                }
                continue;
            }
            let end = self.tail.find(INK_END);
            let hold = if final_piece { 0 } else { suffix_overlap(&self.tail, INK_END) };
            let cut = end.unwrap_or(self.tail.len() - hold);
            if self.open == INK_THINK {
                reasoning.push_str(&self.tail[..cut]);
            } else {
                content.push_str(&self.tail[..cut]);
            }
            let Some(end) = end else {
                self.tail.drain(..cut);
                break;
            };
            if self.open == INK_CALL {
                content.push_str(INK_END);
            }
            self.tail.drain(..end + INK_END.len());
            self.open = "";
        }
        (reasoning, content)
    }
}

// Mistral 5's control tokens in a chat's text (Detokenizer::decode), as noncharacters its text does not hold: Marks and
// ToolText read them, so text that spells their names is text
const M_THINK: char = '\u{fdd0}';
const M_END: char = '\u{fdd1}';
const M_CALLS: char = '\u{fdd2}';
const M_ARGS: char = '\u{fdd3}';
pub const MISTRAL_MARKS: [(u32, char, &str); 4] =
    [(34, M_THINK, "[THINK]"), (35, M_END, "[/THINK]"), (9, M_CALLS, "[TOOL_CALLS]"), (32, M_ARGS, "[ARGS]")];

// Mistral 5's turn, [THINK]reasoning[/THINK]answer, by its marks (as vLLM's parser): [THINK] opens the reasoning (again:
// ignored), [/THINK] ends it (in the answer: ignored), and so does [TOOL_CALLS], which goes on to ToolText with [ARGS];
// the reasoning's trailing whitespace is dropped
#[derive(Default)]
pub struct Marks {
    pub thinking: bool,
    space: String, // the reasoning's trailing whitespace, held
}
impl Marks {
    pub fn route(&mut self, text: &str) -> (String, String) {
        let (mut reasoning, mut content) = (String::new(), String::new());
        for c in text.chars() {
            match c {
                M_THINK => self.thinking = true,
                M_END | M_CALLS if self.thinking => {
                    self.thinking = false;
                    self.space.clear();
                    if c == M_CALLS {
                        content.push(c);
                    }
                }
                M_END => {}
                _ if !self.thinking => content.push(c),
                M_ARGS => {}
                c if c.is_whitespace() => self.space.push(c),
                c => {
                    reasoning.push_str(&std::mem::take(&mut self.space));
                    reasoning.push(c);
                }
            }
        }
        (reasoning, content)
    }
}

pub struct Detokenizer {
    tokens: Arc<Tokens>,
    pending: Vec<u32>,
    tail: String,
    pub thinking: bool,
    after_think: bool,
    pub reasoning: String,
    blocks: Option<Blocks>, // Inkling's, rather than <think>
    marks: Option<Marks>,   // Mistral's chat: its control tokens decoded as MISTRAL_MARKS
}
impl Detokenizer {
    pub fn new(tokens: Arc<Tokens>, thinking: bool) -> Self {
        Self {
            blocks: (tokens.kind == Kind::Inkling).then(Blocks::default),
            marks: (tokens.kind == Kind::Mistral).then(Marks::default),
            tokens,
            thinking,
            pending: Vec::new(),
            tail: String::new(),
            after_think: false,
            reasoning: String::new(),
        }
    }
    // a completion's: special tokens by name
    pub fn raw(tokens: Arc<Tokens>) -> Self {
        Self { marks: None, ..Self::new(tokens, false) }
    }
    pub fn decode(&mut self, token: u32) -> String {
        if let Some((_, mark, _)) = MISTRAL_MARKS.iter().find(|(id, _, _)| *id == token).filter(|_| self.marks.is_some()) {
            return self.flush() + &mark.to_string();
        }
        self.pending.push(token);
        let text = self.tokens.decode(&self.pending);
        if text.ends_with('\u{fffd}') {
            return String::new();
        }
        self.pending.clear();
        text
    }
    pub fn flush(&mut self) -> String {
        let text = self.tokens.decode(&self.pending);
        self.pending.clear();
        text
    }
    pub fn route(&mut self, text: &str, final_piece: bool) -> (String, String) {
        let (reasoning, content) = if let Some(blocks) = &mut self.blocks {
            let routed = blocks.route(text, final_piece);
            self.thinking = blocks.open == INK_THINK;
            routed
        } else if let Some(marks) = &mut self.marks {
            let routed = marks.route(text);
            self.thinking = marks.thinking;
            routed
        } else if self.thinking {
            self.tail.push_str(text);
            if let Some(at) = self.tail.find("</think>") {
                let reasoning = self.tail[..at].to_owned();
                let content = self.tail[at + 8..].trim_start_matches('\n').to_owned();
                self.tail.clear();
                self.thinking = false;
                self.after_think = content.is_empty();
                (reasoning, content)
            } else {
                let hold = if final_piece {
                    0
                } else {
                    suffix_overlap(&self.tail, "</think>")
                };
                let pending = self.tail.split_off(self.tail.len() - hold);
                (std::mem::replace(&mut self.tail, pending), String::new())
            }
        } else {
            let content = if self.after_think {
                text.trim_start_matches('\n')
            } else {
                text
            }
            .to_owned();
            if !content.is_empty() {
                self.after_think = false;
            }
            (String::new(), content)
        };
        self.reasoning.push_str(&reasoning);
        (reasoning, content)
    }
}

pub struct ToolText {
    tools: Vec<Value>,
    pending: String,
    active: Option<Value>,
    pub content: String,
    pub calls: Vec<Value>,
    // DeepSeek's DSML: a <｜DSML｜ calls> block of invokes, each call's arguments streamed as they come;
    // Inkling's JSON blocks (Blocks::route); Mistral's [TOOL_CALLS] calls (in_block: in one)
    kind: Kind,
    in_block: bool,
}

// DSML's tags (encoding/encoding.py in DeepSeek's model repositories)
const DSML_START: &str = "<｜DSML｜ calls>";
const DSML_END: &str = "</｜DSML｜ calls>";
const DSML_INVOKE: &str = "<｜DSML｜ invoke name=\"";
const DSML_INVOKE_END: &str = "</｜DSML｜ invoke>";
const DSML_PARAM: &str = "<｜DSML｜ parameter name=\"";
const DSML_PARAM_END: &str = "</｜DSML｜ parameter>";
// the plain tags DeepSeek sometimes writes inside a calls block instead (a third of the Q2 quant's calls), often with
// no string="..." (the parameter's schema then decides); a plain parameter ends at either end tag
const PLAIN_INVOKE: &str = "<invoke name=\"";
const PLAIN_INVOKE_END: &str = "</invoke>";
const PLAIN_PARAM: &str = "<parameter name=\"";
const PLAIN_PARAM_END: &str = "</parameter>";

// a DSML parameter at the start of text: its name, its string="..." (None without one), its value and the text after
// its end tag; not ended yet, the value so far (short of a possible end tag) and None
fn dsml_param(text: &str) -> Option<(&str, Option<bool>, &str, Option<&str>)> {
    let text = text.trim_start();
    let (plain, p) = match text.strip_prefix(DSML_PARAM) {
        Some(p) => (false, p),
        None => (true, text.strip_prefix(PLAIN_PARAM)?),
    };
    let (key, p) = p.split_once('"')?;
    let (attributes, value) = p.split_once('>')?;
    let string = match attributes {
        "" => None,
        a => Some(a.strip_prefix(" string=\"")?.strip_suffix('"')? == "true"),
    };
    let ends: &[&str] = if plain { &[DSML_PARAM_END, PLAIN_PARAM_END] } else { &[DSML_PARAM_END] };
    match ends.iter().filter_map(|e| value.find(e).map(|i| (i, i + e.len()))).min() {
        Some((end, next)) => Some((key, string, &value[..end], Some(&value[next..]))),
        None => {
            let partial = ends.iter().map(|e| suffix_overlap(value, e)).max().unwrap_or(0);
            Some((key, string, &value[..value.len() - partial], None))
        }
    }
}

// GLM's calls (its chat template), <tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>:
// a string value as it is, others as JSON
const GLM_KEY: &str = "<arg_key>";
const GLM_KEY_END: &str = "</arg_key>";
const GLM_VALUE: &str = "<arg_value>";
const GLM_VALUE_END: &str = "</arg_value>";

// a GLM call, between <tool_call> and </tool_call>: its name and its arguments' keys and values as written (a value
// ends at the </arg_value> that the next <arg_key> or the call's end follows); None if it is not one
fn glm_call(body: &str) -> Option<(&str, Vec<(&str, &str)>)> {
    let at = body.find(GLM_KEY).unwrap_or(body.len());
    let name = body[..at].trim();
    if name.is_empty() || name.contains('<') {
        return None;
    }
    let (mut rest, mut args) = (&body[at..], Vec::new());
    while !rest.trim().is_empty() {
        let (key, value) = rest.trim_start().strip_prefix(GLM_KEY)?.split_once(GLM_KEY_END)?;
        let value = value.trim_start().strip_prefix(GLM_VALUE)?;
        let end = value.match_indices(GLM_VALUE_END).map(|(i, _)| i).find(|i| {
            let next = value[i + GLM_VALUE_END.len()..].trim_start();
            next.is_empty() || next.starts_with(GLM_KEY)
        })?;
        args.push((key.trim(), &value[..end]));
        rest = &value[end + GLM_VALUE_END.len()..];
    }
    Some((name, args))
}

// where an invoke's end tag starts and ends, from after `name="`: past its parameters, so a value may hold the tags;
// None while it may still come, an error once the text can no longer be parameters
fn dsml_end(body: &str) -> Result<Option<(usize, usize)>> {
    let Some((_, mut rest)) = body.split_once("\">") else {
        return Ok(None);
    };
    loop {
        let text = rest.trim_start();
        if let Some(end) = [DSML_INVOKE_END, PLAIN_INVOKE_END].iter().find(|e| text.starts_with(**e)) {
            let at = body.len() - text.len();
            return Ok(Some((at, at + end.len())));
        }
        match dsml_param(text) {
            Some((_, _, _, Some(next))) => rest = next,
            Some((_, _, _, None)) => return Ok(None),
            None => {
                let open = [DSML_PARAM, PLAIN_PARAM]
                    .iter()
                    .any(|t| t.starts_with(text) || (text.starts_with(t) && !text.contains('>')));
                let end = [DSML_INVOKE_END, PLAIN_INVOKE_END].iter().any(|t| t.starts_with(text));
                if open || end {
                    return Ok(None);
                }
                return Err(ApiError::model("Model emitted an invalid tool call"));
            }
        }
    }
}

impl ToolText {
    pub fn new(tools: Vec<Value>, kind: Kind) -> Self {
        Self {
            tools,
            pending: String::new(),
            active: None,
            content: String::new(),
            calls: Vec::new(),
            kind,
            in_block: false,
        }
    }

    // one DSML invoke, from after `name="` to before its end tag: the call (arguments: string="true" values as strings,
    // the others as their schema says)
    fn parse_dsml(&self, body: &str) -> Result<(String, String)> {
        let invalid = || ApiError::model("Model emitted an invalid tool call");
        let (name, mut rest) = body.split_once("\">").ok_or_else(invalid)?;
        let schema = self
            .tools
            .iter()
            .find(|t| t["function"]["name"] == name)
            .map(|t| &t["function"]["parameters"]["properties"]);
        let mut args = Map::new();
        while !rest.trim().is_empty() {
            let (key, string, raw, p) = dsml_param(rest).ok_or_else(invalid)?;
            let p = p.ok_or_else(invalid)?;
            let value = if string == Some(true) {
                json!(raw)
            } else {
                parameter_value(schema.map(|s| &s[key]).unwrap_or(&Value::Null), raw)
                    .map_err(|_| ApiError::model(format!("Invalid JSON for tool parameter {key}")))?
            };
            if args.insert(key.into(), value).is_some() {
                return Err(ApiError::model(format!("Duplicate tool parameter {key}")));
            }
            rest = p;
        }
        Ok((name.to_owned(), Value::Object(args).to_string()))
    }

    // an unfinished invoke's call so far, a prefix of parse_dsml's: its finished parameters, then an open string one
    // up to a possible end tag
    fn preview_dsml(&self, body: &str) -> Option<(String, String)> {
        let (name, mut rest) = body.split_once("\">")?;
        let schema = self
            .tools
            .iter()
            .find(|t| t["function"]["name"] == name)
            .map(|t| &t["function"]["parameters"]["properties"]);
        let mut args = "{".to_owned();
        let mut count = 0;
        while let Some((key, string, raw, next)) = dsml_param(rest) {
            let schema = schema.map(|s| &s[key]).unwrap_or(&Value::Null);
            let string = string.unwrap_or_else(|| string_parameter(schema));
            let value = match next {
                Some(_) if string => json!(raw).to_string(),
                Some(_) => parameter_value(schema, raw).ok()?.to_string(),
                None if string => {
                    let mut value = json!(raw).to_string();
                    value.pop();
                    value
                }
                None => break,
            };
            if count > 0 {
                args.push(',');
            }
            args.push_str(&json!(key).to_string());
            args.push(':');
            args.push_str(&value);
            count += 1;
            let Some(next) = next else {
                break;
            };
            rest = next;
        }
        Some((name.to_owned(), args))
    }

    fn push_dsml(&mut self, final_piece: bool) -> Result<(String, Vec<Value>)> {
        let mut content = String::new();
        let mut calls = Vec::new();
        loop {
            if !self.in_block {
                let Some(start) = self.pending.find(DSML_START).filter(|_| !self.tools.is_empty()) else {
                    // hold a possible start tag, and the newlines that come before it, until it is unambiguous
                    let hold = if final_piece || self.tools.is_empty() {
                        0
                    } else {
                        let tag = suffix_overlap(&self.pending, DSML_START);
                        let body = &self.pending[..self.pending.len() - tag];
                        tag + body.len() - body.trim_end_matches('\n').len()
                    };
                    let tail = self.pending.split_off(self.pending.len() - hold);
                    content.push_str(&std::mem::replace(&mut self.pending, tail));
                    break;
                };
                content.push_str(self.pending[..start].trim_end_matches('\n'));
                self.pending.drain(..start + DSML_START.len());
                self.in_block = true;
            }
            let body = self.pending.trim_start();
            if let Some(rest) = body.strip_prefix(DSML_END) {
                self.pending = rest.to_owned();
                self.in_block = false;
                continue;
            }
            if let Some(inner) = [DSML_INVOKE, PLAIN_INVOKE].iter().find_map(|t| body.strip_prefix(t)) {
                let Some((end, next)) = dsml_end(inner)? else {
                    if final_piece {
                        return Err(ApiError::model("Model emitted an incomplete tool call"));
                    }
                    // an unknown tool is not streamed: it fails once complete
                    if let Some((name, args)) = self
                        .preview_dsml(inner)
                        .filter(|(name, _)| self.tools.iter().any(|t| t["function"]["name"] == *name))
                    {
                        calls.extend(self.emit(&name, &args)?);
                    }
                    break;
                };
                let (name, args) = self.parse_dsml(&inner[..end])?;
                let rest = inner[next..].to_owned();
                calls.extend(self.emit(&name, &args)?);
                self.calls.push(self.active.take().unwrap());
                self.pending = rest;
                continue;
            }
            // not a tag yet: wait for one, unless the text can no longer become one
            let undecided = [DSML_END, DSML_INVOKE, PLAIN_INVOKE].iter().any(|t| t.starts_with(body));
            if final_piece || !undecided {
                return Err(ApiError::model("Model emitted an invalid tool call"));
            }
            break;
        }
        self.content.push_str(&content);
        Ok((content, calls))
    }

    // Inkling's calls, <|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>, their arguments streamed
    // as they come; the tags are its special tokens, so they are calls with or without tools
    fn push_inkling(&mut self, final_piece: bool) -> Result<(String, Vec<Value>)> {
        let mut content = String::new();
        let mut calls = Vec::new();
        loop {
            let Some(start) = self.pending.find(INK_CALL) else {
                let hold = if final_piece { 0 } else { suffix_overlap(&self.pending, INK_CALL) };
                let tail = self.pending.split_off(self.pending.len() - hold);
                content.push_str(&std::mem::replace(&mut self.pending, tail));
                break;
            };
            content.push_str(&self.pending[..start]);
            self.pending.drain(..start);
            let body = &self.pending[INK_CALL.len()..];
            let Some(end) = body.find(INK_END) else {
                if final_piece {
                    return Err(ApiError::model("Model emitted an incomplete tool call"));
                }
                // an unknown tool is not streamed: it fails once complete
                if let Some((name, args)) = json_arguments(body, "args")
                    .filter(|(name, _)| self.tools.iter().any(|t| t["function"]["name"] == *name))
                    .map(|(name, args)| (name, args.to_owned()))
                {
                    calls.extend(self.emit(&name, &args)?);
                }
                break;
            };
            let body = &body[..end];
            let invalid = || ApiError::model("Model emitted an invalid tool call");
            let call: Value = serde_json::from_str(body).map_err(|_| invalid())?;
            // the arguments' text, as streamed (a repeated key makes it differ from the parse)
            let (name, args) = json_arguments(body, "args").ok_or_else(invalid)?;
            if call["name"] != name || serde_json::from_str::<Value>(args).ok().as_ref() != Some(&call["args"]) {
                return Err(invalid());
            }
            let args = args.to_owned();
            calls.extend(self.emit(&name, &args)?);
            self.calls.push(self.active.take().unwrap());
            self.pending.drain(..INK_CALL.len() + end + INK_END.len());
        }
        self.content.push_str(&content);
        Ok((content, calls))
    }

    // Mistral's calls, [TOOL_CALLS]NAME[ARGS]{...} after the answer (if any), each to the next [TOOL_CALLS] or the turn's
    // end (no end tag), their arguments streamed as they come; whitespace before the calls is dropped. The tags are its
    // special tokens (Detokenizer's marks), so they are calls with or without tools; a { ends a name without [ARGS]
    fn push_mistral(&mut self, final_piece: bool) -> Result<(String, Vec<Value>)> {
        let mut content = String::new();
        let mut calls = Vec::new();
        let invalid = || ApiError::model("Model emitted an invalid tool call");
        loop {
            if !self.in_block {
                let Some(start) = self.pending.find(M_CALLS) else {
                    let text = self.pending.replace(M_ARGS, "");
                    let hold = if final_piece { 0 } else { text.len() - text.trim_end().len() };
                    content.push_str(&text[..text.len() - hold]);
                    self.pending = text[text.len() - hold..].to_owned();
                    break;
                };
                content.push_str(self.pending[..start].replace(M_ARGS, "").trim_end());
                self.pending.drain(..start + M_CALLS.len_utf8());
                self.in_block = true;
            }
            let end = self.pending.find(M_CALLS);
            let body = &self.pending[..end.unwrap_or(self.pending.len())];
            let split = body.find(M_ARGS).map(|at| (at, at + M_ARGS.len_utf8())).or_else(|| body.find('{').map(|at| (at, at)));
            let done = end.is_some() || final_piece;
            let Some((at, from)) = split else {
                if done {
                    return Err(ApiError::model("Model emitted an incomplete tool call"));
                }
                break;
            };
            let (name, args) = (body[..at].trim().to_owned(), body[from..].trim().to_owned());
            if !done {
                // a known tool's arguments so far, while they are JSON's start (an unknown tool fails once complete)
                let mut json = serde_json::Deserializer::from_str(&args).into_iter::<Value>();
                let start = args.starts_with('{')
                    && match json.next() {
                        Some(Ok(_)) => json.byte_offset() == args.len(),
                        Some(Err(e)) => e.is_eof(),
                        None => false,
                    };
                if start && self.tools.iter().any(|t| t["function"]["name"] == name) {
                    calls.extend(self.emit(&name, &args)?);
                }
                break;
            }
            if name.is_empty() || !serde_json::from_str::<Value>(&args).is_ok_and(|v| v.is_object()) {
                return Err(invalid());
            }
            calls.extend(self.emit(&name, &args)?);
            self.calls.push(self.active.take().unwrap());
            match end {
                Some(end) => {
                    self.pending.drain(..end + M_CALLS.len_utf8());
                }
                None => {
                    self.pending.clear();
                    self.in_block = false;
                    break;
                }
            }
        }
        self.content.push_str(&content);
        Ok((content, calls))
    }

    fn parse(&self, body: &str) -> Result<Value> {
        let invalid = || ApiError::model("Model emitted an invalid tool call");
        let (name, args) = if self.kind == Kind::Glm {
            let (name, values) = glm_call(body).ok_or_else(invalid)?;
            let schema = self
                .tools
                .iter()
                .find(|t| t["function"]["name"] == name)
                .map(|t| &t["function"]["parameters"]["properties"]);
            let mut args = Map::new();
            for (key, raw) in values {
                let value = parameter_value(schema.map(|s| &s[key]).unwrap_or(&Value::Null), raw)
                    .map_err(|_| ApiError::model(format!("Invalid JSON for tool parameter {key}")))?;
                if args.insert(key.into(), value).is_some() {
                    return Err(ApiError::model(format!("Duplicate tool parameter {key}")));
                }
            }
            (name.to_owned(), Value::Object(args))
        } else if body.trim_start().starts_with('{') {
            let call: Value = serde_json::from_str(body).map_err(|_| invalid())?;
            let name = call["name"].as_str().ok_or_else(invalid)?.to_owned();
            let args = match &call["arguments"] {
                Value::String(s) => serde_json::from_str(s).map_err(|_| invalid())?,
                value => value.clone(),
            };
            (name, args)
        } else {
            let body = body
                .trim()
                .strip_prefix("<function=")
                .and_then(|b| b.strip_suffix("</function>"))
                .ok_or_else(invalid)?;
            let (name, mut params) = body.split_once('>').ok_or_else(invalid)?;
            let schema = self
                .tools
                .iter()
                .find(|t| t["function"]["name"] == name)
                .map(|t| &t["function"]["parameters"]["properties"]);
            let mut args = Map::new();
            while !params.trim().is_empty() {
                let (key, rest) = params
                    .trim_start()
                    .strip_prefix("<parameter=")
                    .and_then(|s| s.split_once('>'))
                    .ok_or_else(invalid)?;
                let end = rest
                    .match_indices("</parameter>")
                    .find(|(at, tag)| {
                        let tail = rest[at + tag.len()..].trim_start();
                        tail.is_empty() || tail.starts_with("<parameter=")
                    })
                    .map(|(at, _)| at)
                    .ok_or_else(invalid)?;
                let raw = rest[..end].strip_prefix('\n').unwrap_or(&rest[..end]);
                let raw = raw.strip_suffix('\n').unwrap_or(raw);
                let value = parameter_value(schema.map(|s| &s[key]).unwrap_or(&Value::Null), raw)
                    .map_err(|_| {
                    ApiError::model(format!("Invalid JSON for tool parameter {key}"))
                })?;
                args.insert(key.into(), value);
                params = &rest[end + "</parameter>".len()..];
            }
            (name.to_owned(), Value::Object(args))
        };
        if !self.tools.iter().any(|t| t["function"]["name"] == name) {
            return Err(ApiError::model(format!("Model emitted an unknown tool: {name}")));
        }
        if !args.is_object() {
            return Err(ApiError::model(format!("Model emitted invalid arguments for {name}")));
        }
        Ok(json!({"type":"function",
                  "function":{"name":name,"arguments":args.to_string()}}))
    }

    // a failed call's raw text to local/flashbang/engine.log
    pub fn log(&self, error: ApiError) -> ApiError {
        let text = MISTRAL_MARKS.iter().fold(self.pending.clone(), |text, (_, mark, name)| text.replace(*mark, name));
        crate::note(&format!("tool call failed: {}\n{}\n(end of tool call)", error.message, text));
        error
    }

    pub fn push(&mut self, text: &str, final_piece: bool) -> Result<(String, Vec<Value>)> {
        const START: &str = "<tool_call>";
        const END: &str = "</tool_call>";
        self.pending.push_str(text);
        match self.kind {
            Kind::DeepSeek => return self.push_dsml(final_piece),
            Kind::Inkling => return self.push_inkling(final_piece),
            Kind::Mistral => return self.push_mistral(final_piece),
            Kind::Qwen | Kind::Qwen4 | Kind::Glm => {}
        }
        let mut content = String::new();
        let mut calls = Vec::new();
        while !self.pending.is_empty() {
            let start = if self.tools.is_empty() {
                None
            } else {
                self.pending.find(START)
            };
            let Some(start) = start else {
                let hold = if final_piece || self.tools.is_empty() {
                    0
                } else {
                    suffix_overlap(&self.pending, START)
                };
                let tail = self.pending.split_off(self.pending.len() - hold);
                content.push_str(&std::mem::replace(&mut self.pending, tail));
                break;
            };
            content.push_str(&self.pending[..start]);
            self.pending.drain(..start);
            let end = self
                .pending
                .match_indices(END)
                .find(|(at, _)| {
                    let body = &self.pending[START.len()..*at];
                    if self.kind == Kind::Glm {
                        glm_call(body).is_some()
                    } else if body.trim_start().starts_with('{') {
                        serde_json::from_str::<Value>(body).is_ok()
                    } else {
                        body.trim_end().ends_with("</function>")
                    }
                })
                .map(|(at, _)| at);
            let Some(end) = end else {
                // an unknown tool is not streamed: it fails once complete, so its whole text reaches the log
                if let Some((name, args)) = self.preview(&self.pending[START.len()..])
                    .filter(|(name, _)| self.tools.iter().any(|t| t["function"]["name"] == *name))
                {
                    calls.extend(self.emit(&name, &args)?);
                }
                if final_piece {
                    return Err(ApiError::model("Model emitted an incomplete tool call"));
                }
                break;
            };
            let body = &self.pending[START.len()..end];
            let call = self.parse(body)?;
            let args = json_arguments(body, "arguments")
                .map(|(_, args)| args.to_owned())
                .unwrap_or_else(|| call["function"]["arguments"].as_str().unwrap().to_owned());
            if serde_json::from_str::<Value>(&args)
                .map(|v| v.to_string())
                .ok()
                .as_deref()
                != call["function"]["arguments"].as_str()
            {
                return Err(ApiError::model("Model emitted inconsistent tool arguments"));
            }
            calls.extend(self.emit(call["function"]["name"].as_str().unwrap(), &args)?);
            self.calls.push(self.active.take().unwrap());
            self.pending.drain(..end + END.len());
        }
        self.content.push_str(&content);
        Ok((content, calls))
    }

    pub fn finish(&mut self, text: &str, truncated: bool) -> Result<(String, Vec<Value>)> {
        if !truncated {
            return self.push(text, true);
        }
        let result = self.push(text, false)?;
        if !self.pending.starts_with("<tool_call>") && !self.pending.starts_with(INK_CALL) && !self.in_block {
            let (tail, calls) = self.push("", true)?;
            return Ok((result.0 + &tail, [result.1, calls].concat()));
        }
        if let Some(call) = self.active.take() {
            self.calls.push(call);
        }
        // An output limit can leave arguments unfinished; the API reports finish_reason=length.
        self.pending.clear();
        Ok(result)
    }

    fn emit(&mut self, name: &str, args: &str) -> Result<Option<Value>> {
        if !self.tools.iter().any(|t| t["function"]["name"] == name) {
            return Err(ApiError::model(format!("Model emitted an unknown tool: {name}")));
        }
        let index = self.calls.len();
        if let Some(call) = &mut self.active {
            let old = call["function"]["arguments"].as_str().unwrap();
            let tail = args
                .strip_prefix(old)
                .filter(|_| call["function"]["name"] == name)
                .ok_or_else(|| ApiError::model("Model emitted inconsistent tool arguments"))?;
            if tail.is_empty() {
                return Ok(None);
            }
            let delta = json!({"index":index,"function":{"arguments":tail}});
            call["function"]["arguments"] = json!(args);
            Ok(Some(delta))
        } else {
            let call = json!({"id":format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
                "type":"function","function":{"name":name,"arguments":args}});
            self.active = Some(call.clone());
            let mut delta = call;
            delta["index"] = json!(index);
            Ok(Some(delta))
        }
    }

    // an unfinished GLM call so far, a prefix of parse's: its name once a tag follows it, its finished arguments, then
    // an open string one up to a possible end tag
    fn preview_glm(&self, body: &str) -> Option<(String, String)> {
        let at = body.find('<')?;
        let name = body[..at].trim();
        let schema = self
            .tools
            .iter()
            .find(|t| t["function"]["name"] == name)
            .map(|t| &t["function"]["parameters"]["properties"]);
        let (mut rest, mut args, mut count) = (&body[at..], "{".to_owned(), 0);
        loop {
            let Some((key, value)) = rest.trim_start().strip_prefix(GLM_KEY).and_then(|s| s.split_once(GLM_KEY_END))
            else {
                break;
            };
            let Some(value) = value.trim_start().strip_prefix(GLM_VALUE) else {
                break;
            };
            let key = key.trim();
            let end = value.match_indices(GLM_VALUE_END).map(|(i, _)| i).find(|i| {
                let next = value[i + GLM_VALUE_END.len()..].trim_start();
                next.starts_with(GLM_KEY) || next.starts_with("</tool_call>")
            });
            let spec = schema.map(|s| &s[key]).unwrap_or(&Value::Null);
            let text = if let Some(end) = end {
                parameter_value(spec, &value[..end]).ok()?.to_string()
            } else if string_parameter(spec) {
                let end = value.find(GLM_VALUE_END).unwrap_or(value.len() - suffix_overlap(value, GLM_VALUE_END));
                let mut text = json!(&value[..end]).to_string();
                text.pop();
                text
            } else {
                break;
            };
            if count > 0 {
                args.push(',');
            }
            args.push_str(&json!(key).to_string());
            args.push(':');
            args.push_str(&text);
            count += 1;
            let Some(end) = end else {
                break;
            };
            rest = &value[end + GLM_VALUE_END.len()..];
        }
        Some((name.to_owned(), args))
    }

    fn preview(&self, body: &str) -> Option<(String, String)> {
        if self.kind == Kind::Glm {
            return self.preview_glm(body);
        }
        if let Some((name, args)) = json_arguments(body, "arguments") {
            return Some((name, args.to_owned()));
        }
        let (name, mut params) = body
            .trim_start()
            .strip_prefix("<function=")?
            .split_once('>')?;
        let schema = self
            .tools
            .iter()
            .find(|t| t["function"]["name"] == name)
            .map(|t| &t["function"]["parameters"]["properties"]);
        let mut args = "{".to_owned();
        let mut count = 0;
        loop {
            let Some((key, rest)) = params
                .trim_start()
                .strip_prefix("<parameter=")
                .and_then(|s| s.split_once('>'))
            else {
                break;
            };
            let end = rest
                .match_indices("</parameter>")
                .find(|(at, tag)| {
                    let tail = rest[at + tag.len()..].trim_start();
                    tail.starts_with("<parameter=") || tail.starts_with("</function>")
                })
                .map(|(at, _)| at);
            let spec = schema.map(|s| &s[key]).unwrap_or(&Value::Null);
            let value = if let Some(end) = end {
                let raw = rest[..end].strip_prefix('\n').unwrap_or(&rest[..end]);
                let raw = raw.strip_suffix('\n').unwrap_or(raw);
                parameter_value(spec, raw).ok()?.to_string()
            } else if string_parameter(spec) {
                // Hold a possible closing tag and its surrounding whitespace until it is unambiguous.
                let end = rest
                    .find("</parameter>")
                    .unwrap_or(rest.len() - suffix_overlap(rest, "</parameter>"));
                let raw = rest[..end]
                    .strip_prefix('\n')
                    .unwrap_or(&rest[..end])
                    .trim_end_matches(['\n', '\r', ' ', '\t']);
                let mut value = json!(raw).to_string();
                value.pop();
                value
            } else {
                break;
            };
            if count > 0 {
                args.push(',');
            }
            args.push_str(&json!(key).to_string());
            args.push(':');
            args.push_str(&value);
            count += 1;
            let Some(end) = end else {
                break;
            };
            params = &rest[end + "</parameter>".len()..];
        }
        Some((name.to_owned(), args))
    }
}

fn string_parameter(schema: &Value) -> bool {
    schema["type"] == "string"
        || (schema.get("type").is_none()
            && schema.get("anyOf").is_none()
            && schema.get("oneOf").is_none())
}

fn parameter_value(schema: &Value, raw: &str) -> std::result::Result<Value, serde_json::Error> {
    if string_parameter(schema) {
        return Ok(json!(raw));
    }
    serde_json::from_str(raw).or_else(|error| {
        let string = schema["type"]
            .as_array()
            .is_some_and(|v| v.iter().any(|t| t == "string"))
            || ["anyOf", "oneOf"].iter().any(|k| {
                schema[*k]
                    .as_array()
                    .is_some_and(|v| v.iter().any(|s| s["type"] == "string"))
            });
        if string { Ok(json!(raw)) } else { Err(error) }
    })
}

// a JSON call's name and its arguments' text (under field), whole or so far
fn json_arguments<'a>(body: &'a str, field: &str) -> Option<(String, &'a str)> {
    let mut rest = body.trim_start().strip_prefix('{')?.trim_start();
    let mut name = None;
    loop {
        let mut key = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        let key_value = key.next()?.ok()?;
        rest = rest[key.byte_offset()..]
            .trim_start()
            .strip_prefix(':')?
            .trim_start();
        if key_value == field && rest.starts_with('{') && name.is_some() {
            let mut value = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
            return match value.next()? {
                Ok(_) => Some((name?, &rest[..value.byte_offset()])),
                Err(e) if e.is_eof() => Some((name?, rest)),
                Err(_) => None,
            };
        }
        let mut value = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let parsed = value.next()?.ok()?;
        if key_value == "name" {
            name = parsed.as_str().map(str::to_owned);
        }
        rest = rest[value.byte_offset()..]
            .trim_start()
            .strip_prefix(',')?
            .trim_start();
    }
}
