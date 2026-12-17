use crate::{
    api::{ApiError, Result},
    tokenizer::Tokens,
    vision::Kind,
};
use serde_json::Value;
use std::collections::BTreeSet;

pub const PREFIX: u32 = 248060;
pub const MIDDLE: u32 = 248061;
pub const SUFFIX: u32 = 248062;
pub const STOPS: [u32; 6] = [248060, 248061, 248062, 248063, 248064, 248065];

// Qwen's FIM tokens: Mistral's vocabulary holds text at their ids, and its model's FIM format
// (<s>[SUFFIX]suffix[PREFIX]prefix, mistral-common's) is not known to be trained, so it has none here
pub fn on(tokens: &Tokens) -> bool {
    tokens.kind != Kind::Mistral
}
pub fn stops(tokens: &Tokens) -> &'static [u32] {
    if on(tokens) { &STOPS } else { &[] }
}

pub fn prompt(
    tokens: &Tokens,
    prefix: &str,
    room: usize,
    extra: &[Value],
    prompt: &str,
) -> Result<Vec<u32>> {
    if !on(tokens) {
        return Err(ApiError::bad("This model has no fill-in-the-middle format", ""));
    }
    let encode = |s: &str| {
        tokens
            .encode(s)
            .map_err(|e| ApiError::bad(e.to_string(), "prompt"))
    };
    let mut before = encode(prefix)?;
    let middle = encode(prompt)?;
    let room = room.saturating_sub(3 + middle.len());
    let drop = (before.len() - before.len().min(1536).min(room)).div_ceil(256) * 256;
    before.drain(..drop.min(before.len()));
    let mut external = Vec::new();
    if !extra.is_empty() {
        external.push(248064);
        external.extend(encode("myproject\n")?);
        for file in extra {
            external.push(248065);
            external.extend(encode(&format!(
                "{}\n",
                file["filename"].as_str().unwrap_or("tmp")
            ))?);
            external.extend(encode(file["text"].as_str().unwrap_or(""))?);
        }
        external.push(248065);
        external.extend(encode("filename\n")?);
        let keep = external.len().min(room.saturating_sub(before.len()));
        external.drain(..external.len() - keep);
    }
    external.push(PREFIX);
    external.extend(before);
    external.extend(middle);
    external.extend([SUFFIX, MIDDLE]);
    Ok(external)
}

pub fn unsuffix(tokens: &Tokens, ids: &mut Vec<u32>) -> Option<(String, String)> {
    if !on(tokens) {
        return None;
    }
    let prefix = ids.iter().position(|&n| n == PREFIX)?;
    let suffix = ids.iter().position(|&n| n == SUFFIX)?;
    if ids.last() != Some(&MIDDLE) || prefix >= suffix {
        return None;
    }
    let before = tokens.decode(&ids[prefix + 1..suffix]);
    let after = tokens.decode(&ids[suffix + 1..ids.len() - 1]);
    ids.truncate(suffix + 1);
    ids.push(MIDDLE);
    Some((before, after))
}

pub fn keeps(tokens: &Tokens, ids: &[u32]) -> Vec<u32> {
    let Some(end) = ids.iter().position(|&n| n == SUFFIX).filter(|_| on(tokens)) else {
        return Vec::new();
    };
    let newlines = ids[..end]
        .iter()
        .enumerate()
        .filter(|(_, id)| {
            tokens
                .tokenizer
                .id_to_token(**id)
                .is_some_and(|s| s.contains('Ċ'))
        })
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    let mut points = BTreeSet::new();
    if let Some(&last) = newlines.last() {
        points.insert(last);
    }
    if let Some(prefix) = ids[..end].iter().position(|&n| n == PREFIX) {
        points.insert(prefix);
    }
    for point in (512..end).step_by(512) {
        if let Some(&newline) = newlines.iter().rev().find(|&&n| n <= point) {
            points.insert(newline);
        }
    }
    points
        .into_iter()
        .filter(|&n| n >= 16)
        .map(|n| n as u32)
        .collect()
}

pub struct Cut {
    inline: bool,
    rest: String,
    next: String,
    keep_newline: bool,
}
impl Cut {
    pub fn new(prefix: &str, suffix: &str) -> Self {
        let rest = suffix
            .split('\n')
            .next()
            .unwrap_or("")
            .trim_end()
            .to_owned();
        Self {
            inline: !prefix.rsplit('\n').next().unwrap_or("").trim().is_empty(),
            next: suffix
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("")
                .trim()
                .into(),
            keep_newline: !rest.trim().is_empty(),
            rest,
        }
    }
    pub fn end(&self, text: &str) -> Option<usize> {
        if self.inline {
            return [
                if self.rest.trim().is_empty() {
                    None
                } else {
                    text.find(&self.rest)
                },
                text.find('\n'),
            ]
            .into_iter()
            .flatten()
            .min();
        }
        if self.next.is_empty() {
            return None;
        }
        for start in std::iter::once(0).chain(text.match_indices('\n').map(|(i, _)| i + 1)) {
            if text[start..].split('\n').next().unwrap_or("").trim() == self.next {
                return Some(if self.keep_newline {
                    start
                } else {
                    start.saturating_sub(1)
                });
            }
        }
        None
    }
}
