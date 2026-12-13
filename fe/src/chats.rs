// The Chat page's saved chats: a JSON file each (<id>.json) in the chats folder (chats_dir in desktop.json, else chats
// in the data folder), read and written only while chat_history is on (off by default). A chat is the page's own
// record, its attachments inside it (images as data URLs, text files as text); a file without a messages list is not
// a chat, so a folder shared with other JSON files lists and deletes only the chats.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, de::IgnoredAny};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};

static WRITING: Mutex<()> = Mutex::new(()); // one save or delete at a time: two pages may have the same chat open

pub fn enabled() -> bool {
    crate::paths::setting("chat_history").and_then(|v| v.as_bool()).unwrap_or(false)
}

// (without the \\?\ a checkout's canonical folder has on Windows: the page shows it)
pub fn dir() -> PathBuf {
    let dir = crate::paths::setting("chats_dir")
        .and_then(|v| v.as_str().map(PathBuf::from))
        .unwrap_or_else(|| crate::paths::data().join("chats"));
    match dir.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(s) if !s.starts_with(r"UNC\") => PathBuf::from(s),
        _ => dir,
    }
}

// ids are the page's: letters, digits, - and _ (never a path)
fn file(dir: &Path, id: &str) -> Result<PathBuf> {
    ensure!(
        !id.is_empty() && id.len() <= 80 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
        "Invalid chat id"
    );
    Ok(dir.join(format!("{id}.json")))
}

// what the list shows, without keeping the rest of the file
#[derive(Deserialize)]
struct Head {
    #[serde(default)]
    title: String,
    #[serde(default)]
    updated: f64,
    messages: Vec<IgnoredAny>,
}

fn head(path: &Path) -> Result<(Head, usize)> {
    let bytes = std::fs::read(path)?;
    Ok((serde_json::from_slice(&bytes)?, bytes.len()))
}

// newest first
pub fn list(dir: &Path) -> Vec<Value> {
    let mut chats: Vec<Value> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let id = path.file_stem()?.to_str()?.to_owned();
            if path.extension()? != "json" || file(dir, &id).is_err() {
                return None;
            }
            let (head, bytes) = head(&path).ok()?;
            Some(json!({"id":id, "title":head.title, "updated":head.updated, "messages":head.messages.len(), "bytes":bytes}))
        })
        .collect();
    chats.sort_by(|a, b| b["updated"].as_f64().unwrap_or(0.).total_cmp(&a["updated"].as_f64().unwrap_or(0.)));
    chats
}

pub fn read(dir: &Path, id: &str) -> Result<Vec<u8>> {
    let path = file(dir, id)?;
    std::fs::read(&path).with_context(|| format!("No chat {id} in {}", dir.display()))
}

// the whole chat again, through a .part file so a failed write keeps the old one
pub fn write(dir: &Path, id: &str, mut chat: Value) -> Result<usize> {
    let path = file(dir, id)?;
    ensure!(chat["messages"].is_array(), "A chat needs a messages list");
    chat["id"] = json!(id);
    std::fs::create_dir_all(dir).with_context(|| format!("Cannot use {}", dir.display()))?;
    let bytes = serde_json::to_vec_pretty(&chat)?;
    let _one = WRITING.lock().unwrap();
    let part = path.with_extension("json.part");
    std::fs::write(&part, &bytes).with_context(|| format!("Cannot write {}", part.display()))?;
    std::fs::rename(&part, &path)?;
    Ok(bytes.len())
}

pub fn delete(dir: &Path, id: &str) -> Result<()> {
    let path = file(dir, id)?;
    let _one = WRITING.lock().unwrap();
    head(&path).with_context(|| format!("No chat {id} in {}", dir.display()))?;
    Ok(std::fs::remove_file(&path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chats_round_trip() {
        let dir = std::env::temp_dir().join(format!("flashbang-chats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for id in ["", "../up", "a/b", "a.b", "c:"] {
            assert!(write(&dir, id, json!({"messages":[]})).is_err(), "{id}");
        }
        assert!(write(&dir, "a", json!({"title":"no messages"})).is_err());
        write(&dir, "a", json!({"title":"First", "updated":1, "messages":[{"role":"user", "content":"hi"}]})).unwrap();
        write(&dir, "b-2_x", json!({"title":"Second", "updated":2, "messages":[]})).unwrap();
        std::fs::write(dir.join("settings.json"), r#"{"port":1}"#).unwrap();
        let chats = list(&dir);
        assert_eq!(chats.iter().map(|c| c["id"].as_str().unwrap()).collect::<Vec<_>>(), ["b-2_x", "a"]);
        assert_eq!((chats[1]["title"].as_str(), chats[1]["messages"].as_u64()), (Some("First"), Some(1)));
        let chat: Value = serde_json::from_slice(&read(&dir, "a").unwrap()).unwrap();
        assert_eq!((chat["id"].as_str(), chat["messages"][0]["content"].as_str()), (Some("a"), Some("hi")));
        assert!(delete(&dir, "settings").is_err() && dir.join("settings.json").is_file());
        delete(&dir, "a").unwrap();
        assert!(read(&dir, "a").is_err() && list(&dir).len() == 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
