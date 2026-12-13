// The app's folders: the install folder (the executables, which an update replaces), the data folder (settings,
// logs, the desktop's own settings), which updates leave alone, and the models folder. A checkout of the repository
// is its own install and data folder.
use serde_json::{Map, Value};
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

struct Paths {
    install: PathBuf,
    data: PathBuf,
}
static PATHS: OnceLock<Paths> = OnceLock::new();
static SETTINGS: Mutex<Option<Map<String, Value>>> = Mutex::new(None);

pub fn init(install: PathBuf) {
    let data = if install.join("rt/main.cpp").is_file() {
        install.clone()
    } else {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
            .unwrap_or_else(|| install.clone())
            .join("Flashbang")
    };
    let _ = std::fs::create_dir_all(&data);
    let _ = PATHS.set(Paths { install, data });
}

pub fn install() -> &'static Path {
    &PATHS.get().expect("paths::init").install
}

pub fn data() -> &'static Path {
    &PATHS.get().expect("paths::init").data
}

// local/flashbang/<name>: the engine's and the front end's logs
pub fn log(name: &str) -> PathBuf {
    let dir = PATHS.get().map(|p| p.data.clone()).unwrap_or_default().join("local/flashbang");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(name)
}

// The desktop's own settings (desktop.json in the data folder): models_dir, kv_dir, port, model_alias, image_alias, ...
pub fn setting(key: &str) -> Option<Value> {
    let mut s = SETTINGS.lock().unwrap();
    let map = s.get_or_insert_with(|| {
        std::fs::read(data().join("desktop.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    });
    map.get(key).cloned()
}

pub fn set(key: &str, value: Value) -> std::io::Result<()> {
    setting(key);
    let mut s = SETTINGS.lock().unwrap();
    let mut map = s.clone().unwrap_or_default();
    if value.is_null() {
        map.remove(key);
    } else {
        map.insert(key.into(), value);
    }
    // the file first, whole or not at all: the settings in force are the ones it has
    let (file, part) = (data().join("desktop.json"), data().join("desktop.json.part"));
    std::fs::write(&part, serde_json::to_vec_pretty(&map)?)?;
    std::fs::rename(part, file)?;
    *s = Some(map);
    Ok(())
}

pub const PORT: u16 = 11434;

// The port the API and dashboard are served on: the port setting, else 11434 (--port overrides it for a run)
pub fn port() -> u16 {
    setting("port").and_then(|v| v.as_u64()).and_then(|n| u16::try_from(n).ok()).filter(|&n| n > 0).unwrap_or(PORT)
}

// The settings with the names /v1/models also lists for the loaded language model and image model, whichever they are,
// and their defaults; empty: none
pub const ALIASES: [(&str, &str); 2] = [("model_alias", "local-model"), ("image_alias", "local-diffusion")];

pub fn alias((key, default): (&str, &str)) -> Option<String> {
    let alias = setting(key).map_or(default.into(), |v| v.as_str().unwrap_or("").trim().to_owned());
    (!alias.is_empty()).then_some(alias)
}

// Where model packages are: the models_dir setting, else the default
pub fn models() -> PathBuf {
    setting("models_dir")
        .and_then(|v| v.as_str().map(PathBuf::from))
        .unwrap_or_else(default_models)
}

// FLASHBANG_MODEL_PATH, else .cache/flashbang/models in the user's home folder (as the engine and tools)
pub fn default_models() -> PathBuf {
    if let Some(dir) = std::env::var_os("FLASHBANG_MODEL_PATH").filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    home.unwrap_or_default().join(".cache").join("flashbang").join("models")
}
