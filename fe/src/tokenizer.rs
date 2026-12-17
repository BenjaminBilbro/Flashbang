use anyhow::{Context, Result};
use minijinja::{
    Environment, Error, ErrorKind,
    value::{Kwargs, Value as TemplateValue},
};
use serde_json::{Map, Value, json};
use std::{collections::BTreeSet, fs::File, io::Read, path::Path};
use tokenizers::Tokenizer;

pub struct Tokens {
    pub tokenizer: Tokenizer,
    template: Environment<'static>,
    pub eos: BTreeSet<u32>,
    pub vocab: usize,
    // tokens that end inside a character (alone they decode to U+FFFD), ascending: a reasoning budget waits past them
    pub partial: Vec<u32>,
    // its chat format (Qwen's <think> and <tool_call> blocks, Qwen4's compact ones, DeepSeek's DSML tool calls,
    // Inkling's message blocks, GLM's <arg_key> tool calls, Mistral's special tokens) and image plan
    pub kind: crate::vision::Kind,
}

impl Tokens {
    pub fn load(model: &Path) -> Result<Self> {
        let (definition, generation, template) = if model.extension().is_some_and(|s| s == "zip") {
            let mut archive = zip::ZipArchive::new(File::open(model)?)?;
            let mut read = |name: &str| -> Result<String> {
                let mut text = String::new();
                archive.by_name(name)?.read_to_string(&mut text)?;
                Ok(text)
            };
            (
                read("tokenizer.json")?,
                read("generation_config.json").unwrap_or("{\"eos_token_id\":[]}".into()), // an image model's has none
                read("chat_template.jinja")?,
            )
        } else {
            // a loose manifest: the assets in FLASHBANG_DATA, or beside the manifest
            let data = std::env::var_os("FLASHBANG_DATA")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| model.parent().unwrap_or(Path::new(".")).to_owned());
            let sidecar = model.with_file_name(format!(
                "{}.chat_template.jinja",
                model
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .trim_end_matches(".manifest.txt")
            ));
            (
                std::fs::read_to_string(data.join("tokenizer.json"))?,
                std::fs::read_to_string(data.join("generation_config.json"))?,
                std::fs::read_to_string(if sidecar.is_file() {
                    sidecar
                } else {
                    data.join("chat_template.jinja")
                })?,
            )
        };
        let tokenizer = Tokenizer::from_bytes(definition).map_err(|e| anyhow::anyhow!(e))?;
        let generation: Value = serde_json::from_str(&generation)?;
        let eos = match &generation["eos_token_id"] {
            Value::Array(ids) => ids
                .iter()
                .filter_map(Value::as_u64)
                .map(|n| n as u32)
                .collect(),
            id => BTreeSet::from([id.as_u64().context("Missing EOS token")? as u32]),
        };
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_filter("tojson", to_json);
        env.add_template_owned("chat", strip_generation(&template))?;
        // Qwen4's generation prompt with thinking off closes its reasoning at once: "<think></think>"
        let off = json!({"messages":[{"role":"user","content":"Hi."}],"add_generation_prompt":true,
                         "enable_thinking":false});
        let kind = if template.contains("｜DSML｜") {
            crate::vision::Kind::DeepSeek
        } else if template.contains("<|content_image|>") {
            crate::vision::Kind::Inkling
        } else if template.contains("<arg_key>") {
            crate::vision::Kind::Glm
        } else if template.contains("[MODEL_SETTINGS]") {
            crate::vision::Kind::Mistral
        } else if env.get_template("chat")?.render(off).is_ok_and(|p| p.ends_with("<think></think>")) {
            crate::vision::Kind::Qwen4
        } else {
            crate::vision::Kind::Qwen
        };
        let vocab = tokenizer.get_vocab_size(true);
        let partial = (0..vocab as u32)
            .filter(|&id| tokenizer.decode(&[id], false).is_ok_and(|t| t.ends_with('\u{fffd}')))
            .collect();
        Ok(Self {
            tokenizer,
            template: env,
            eos,
            vocab,
            partial,
            kind,
        })
    }

    // the prompt opens the model's reasoning: its generation prompt ends "<think>\n" (Qwen) or "<think>" (Qwen4, DeepSeek,
    // GLM); Mistral's never does (the model opens [THINK] itself)
    pub fn opens_thinking(prompt: &str) -> bool {
        prompt.ends_with("<think>\n") || prompt.ends_with("<think>")
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| anyhow::anyhow!(e))
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, false).unwrap_or_default()
    }

    pub fn chat_keeps(&self, ids: &[u32]) -> Vec<u32> {
        let start = self
            .tokenizer
            .token_to_id("<|im_start|>")
            .or_else(|| self.tokenizer.token_to_id("<｜User｜>"))
            .or_else(|| self.tokenizer.token_to_id("<|assistant|>").filter(|_| self.kind == crate::vision::Kind::Glm))
            .or_else(|| self.tokenizer.token_to_id("[INST]").filter(|_| self.kind == crate::vision::Kind::Mistral));
        match ids.iter().rposition(|id| Some(*id) == start) {
            Some(n) if n >= 256 => vec![n as u32, ids.len() as u32],
            _ => Vec::new(),
        }
    }

    pub fn render(&self, messages: Value, mut options: Map<String, Value>) -> Result<String> {
        options.insert("messages".into(), messages);
        options
            .entry("add_generation_prompt")
            .or_insert(json!(true));
        Ok(self.template.get_template("chat")?.render(options)?)
    }
}

fn to_json(value: TemplateValue, kwargs: Kwargs) -> std::result::Result<TemplateValue, Error> {
    let value = serde_json::to_value(value)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let indent: Option<TemplateValue> = kwargs.get("indent")?;
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    let sort: Option<bool> = kwargs.get("sort_keys")?;
    let _: Option<bool> = kwargs.get("ensure_ascii")?; // python_json writes non-ASCII as it is: Hugging Face's default
    kwargs.assert_all_used()?;
    let indent = indent
        .filter(|v| !v.is_none() && !v.is_undefined())
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| " ".repeat(v.as_usize().unwrap_or(0).min(128)))
        });
    let item = separators
        .as_ref()
        .and_then(|v| v.first())
        .map(String::as_str)
        .unwrap_or(if indent.is_some() { "," } else { ", " });
    let key = separators
        .as_ref()
        .and_then(|v| v.get(1))
        .map(String::as_str)
        .unwrap_or(": ");
    Ok(TemplateValue::from_safe_string(python_json(
        &value,
        indent.as_deref(),
        item,
        key,
        sort.unwrap_or(false),
        0,
    )))
}

fn python_json(
    value: &Value,
    indent: Option<&str>,
    item: &str,
    key: &str,
    sort: bool,
    depth: usize,
) -> String {
    let (open, close, pieces) = match value {
        Value::Array(values) => (
            "[",
            "]",
            values
                .iter()
                .map(|v| python_json(v, indent, item, key, sort, depth + 1))
                .collect::<Vec<_>>(),
        ),
        Value::Object(values) => {
            let mut entries = values.iter().collect::<Vec<_>>();
            if sort {
                entries.sort_by_key(|(k, _)| *k);
            }
            (
                "{",
                "}",
                entries
                    .into_iter()
                    .map(|(k, v)| {
                        format!(
                            "{}{key}{}",
                            serde_json::to_string(k).unwrap(),
                            python_json(v, indent, item, key, sort, depth + 1)
                        )
                    })
                    .collect(),
            )
        }
        _ => return value.to_string(),
    };
    if pieces.is_empty() {
        return format!("{open}{close}");
    }
    match indent {
        Some(spaces) => {
            let pad = spaces.repeat(depth + 1);
            format!(
                "{open}\n{pad}{}\n{}{close}",
                pieces.join(&format!("{item}\n{pad}")),
                spaces.repeat(depth)
            )
        }
        None => format!("{open}{}{close}", pieces.join(item)),
    }
}

// a template without Hugging Face's {% generation %} / {% endgeneration %} tags (they mark the assistant's text for
// training masks and render nothing; minijinja does not know them)
fn strip_generation(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(a) = rest.find("{%") {
        let Some(b) = rest[a..].find("%}") else { break };
        let tag = rest[a + 2..a + b].trim_matches(|c: char| c == '-' || c.is_whitespace());
        out.push_str(&rest[..a]);
        if tag != "generation" && tag != "endgeneration" {
            out.push_str(&rest[a..a + b + 2]);
        }
        rest = &rest[a + b + 2..];
    }
    out.push_str(rest);
    out
}
