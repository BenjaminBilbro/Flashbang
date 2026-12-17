use crate::{
    api::{ApiError, Result},
    backend::Backend,
    desktop::Child,
    ipc::{self, SharedMemory},
    tokenizer::Tokens,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

// A model the engine supports (model/models.h)
#[derive(Deserialize)]
pub struct Model {
    pub id: String,   // short name: --model, the tray menu
    pub name: String, // display name
    pub stem: String, // its packages' names: <stem>-<quant>.flashbang.zip in the models folder
    #[serde(default)]
    pub image: bool, // it makes images, beside a language model or alone
    #[serde(default)]
    pub was: String, // the stem of an older release's packages, if it has one
}

pub const QUANTS: [&str; 5] = ["Q2", "Q3", "Q4", "Q6", "Q8"];

static MODELS: OnceLock<Vec<Model>> = OnceLock::new();

// A package of a model in the models folder, by its key <model>-<quant> (qfn-q3)
pub struct Package {
    pub key: String,
    pub model: &'static Model,
    pub quant: &'static str,
    pub path: PathBuf,
    pub new: PathBuf, // where an update puts it: path, unless that is the older release's package
    pub old: Option<PathBuf>, // the older release's, installed or not
}

impl Package {
    pub fn name(&self) -> String {
        format!("{} {}", self.model.name, self.quant)
    }

    pub fn outdated(&self) -> bool {
        self.path != self.new
    }
}

// (the older release's package stays in use until the newer one is there)
fn package_of(model: &'static Model, quant: &'static str) -> Package {
    let file = |stem: &str| crate::paths::models().join(format!("{stem}-{quant}.flashbang.zip"));
    let (new, old) = (file(&model.stem), (!model.was.is_empty()).then(|| file(&model.was)));
    let path = old.clone().filter(|o| o.is_file() && !new.is_file()).unwrap_or(new.clone());
    Package { key: format!("{}-{}", model.id, quant.to_lowercase()), model, quant, path, new, old }
}

// An update downloaded and checked: the older release's package is to go (the replaced setting in desktop.json, by key)
pub fn replaced(key: &str) {
    if package(key).is_some_and(|p| p.key == key && p.old.is_some_and(|o| o.is_file())) {
        let mut keys = replacing();
        keys.retain(|k| k != key);
        keys.push(key.to_owned());
        let _ = crate::paths::set("replaced", json!(keys));
    }
}

fn replacing() -> Vec<String> {
    crate::paths::setting("replaced").and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default()
}

// Every package of every model, installed or not
pub fn packages() -> Vec<Package> {
    models()
        .iter()
        .flat_map(|m| QUANTS.iter().map(move |q| package_of(m, q)))
        .collect()
}

// The package a key names: <model>-<quant>, or a model id for an installed package of it (Q3, Q4, Q2, Q6, then Q8)
pub fn package(key: &str) -> Option<Package> {
    let all = packages();
    if let Some(p) = all.iter().position(|p| p.key == key) {
        return all.into_iter().nth(p);
    }
    ["Q3", "Q4", "Q2", "Q6", "Q8"]
        .iter()
        .filter_map(|q| all.iter().position(|p| p.model.id == key && p.quant == *q))
        .find(|&i| all[i].path.is_file())
        .and_then(|i| all.into_iter().nth(i))
}

// The packages that have loaded here, by key (the tray's menus offer them; the loaded setting in desktop.json)
pub fn loaded_before() -> Vec<String> {
    crate::paths::setting("loaded").and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default()
}

// The engine's model list, from `flashbang --mode models`; read once at startup
pub fn load_models(executable: &Path) -> anyhow::Result<()> {
    let mut command = std::process::Command::new(executable);
    command.args(["--mode", "models"]);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000); // CREATE_NO_WINDOW
    let output = command.output()?;
    let list: Vec<Model> = serde_json::from_slice(&output.stdout)?;
    let _ = MODELS.set(list);
    Ok(())
}

pub fn models() -> &'static [Model] {
    MODELS.get().map(|m| m.as_slice()).unwrap_or(&[])
}

// what the engine is to run: packages loaded beside the other kind's, the language model (or the image model) unloaded, or
// the same again
pub enum Change {
    Load(Vec<String>),
    Unload { image: bool },
    Restart,
}

// the packages of a run: a language model's, an image model's
type Pair = (Option<String>, Option<String>);

// the packages that ran last, for the auto_load setting
pub fn last() -> Vec<String> {
    let keys: Vec<String> = crate::paths::setting("last").and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default();
    keys.into_iter().filter(|k| package(k).is_some_and(|p| p.path.is_file())).collect()
}

pub struct Engine {
    pub closed: bool,
    pub root: PathBuf,
    pub config: PathBuf,
    pub executable: PathBuf,
    pub args: Vec<String>,
    pub model: Option<String>, // the packages selected: running, loading, or stopped with an error
    pub image: Option<String>, // (the image model's)
    pub error: String,
    pending: Vec<String>, // settings changed while no engine ran: the next start applies them
    ran: Option<(Pair, BTreeMap<String, String>)>, // the settings in force when these packages last ran
    log_at: u64,          // where the engine's output starts in engine.log
    up: bool,             // it got ready (else it stopped while starting: its last line is why)
    child: Option<Child>,
    pub files: Vec<PathBuf>, // the packages it runs
    backend: Arc<Backend>,
}

impl Engine {
    pub fn new(
        root: PathBuf,
        config: PathBuf,
        executable: PathBuf,
        args: Vec<String>,
        backend: Arc<Backend>,
    ) -> Self {
        Self {
            closed: false,
            root,
            config,
            executable,
            args,
            model: None,
            image: None,
            error: String::new(),
            pending: Vec::new(),
            ran: None,
            log_at: 0,
            up: false,
            child: None,
            files: Vec::new(),
            backend,
        }
    }

    pub fn running(&self) -> bool {
        self.child.is_some()
    }

    // the engine's arguments before its mode: the settings file and the settings the front end gives it
    fn settings_args(&self) -> Vec<String> {
        let mut args = vec!["--config".into(), self.config.to_string_lossy().into_owned()];
        args.extend(self.args.clone());
        if let Some(dir) = crate::paths::setting("kv_dir").and_then(|v| v.as_str().map(str::to_owned))
            && !self.args.iter().any(|a| a == "--kv-dir")
        {
            args.extend(["--kv-dir".into(), dir]); // the Model page's KV disk cache folder
        }
        args
    }

    fn pair(&self) -> Pair {
        (self.model.clone(), self.image.clone())
    }

    // the engine's arguments that name the packages, and the image model's LoRAs
    fn model_args(&self) -> Vec<String> {
        let path = |key: &Option<String>| key.as_deref().and_then(package).map(|p| p.path.to_string_lossy().into_owned());
        let image = path(&self.image).unwrap_or_default();
        let none = if image.is_empty() { "" } else { "none" };
        let id = self.image.as_deref().and_then(package).map(|p| p.model.id.clone()).unwrap_or_default();
        let loras = if image.is_empty() { String::new() } else { crate::loras::file(&id).to_string_lossy().into_owned() };
        vec!["--model".into(), path(&self.model).unwrap_or(none.into()), "--image-model".into(), image, "--image-loras".into(), loras]
    }

    // While no engine runs, the engine executable's settings mode reads the file (and saves changes to it): the
    // Settings page keeps working, and the next start applies what changed
    pub async fn offline(&mut self, changes: Option<&Value>) -> anyhow::Result<()> {
        let mut command = std::process::Command::new(&self.executable);
        command.args(self.settings_args()).args(self.model_args()).args(["--mode", "settings"]);
        if let Some(changes) = changes {
            command.args(["--set", &changes.to_string()]);
            if let Some(keys) = changes.as_object() {
                // a value from the UI replaces the front end's command-line one
                self.args = self
                    .args
                    .chunks_exact(2)
                    .filter(|pair| !keys.contains_key(&pair[0].trim_start_matches("--").replace('-', "_")))
                    .flatten()
                    .cloned()
                    .collect();
            }
        }
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000); // CREATE_NO_WINDOW
        let output = tokio::task::spawn_blocking(move || command.output()).await??;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let json = stdout.lines().rfind(|l| l.starts_with('{')).unwrap_or_default(); // the last line, after the CPU's
        let mut config: Value = serde_json::from_str(json)?;
        for key in config["restart"].as_array().into_iter().flatten().filter_map(|k| k.as_str()) {
            if !self.pending.iter().any(|p| p == key) {
                self.pending.push(key.to_owned());
            }
        }
        config["restart"] = json!(self.pending);
        config["offline"] = json!(true);
        self.backend.config(&config);
        Ok(())
    }

    // the settings the stopped engine's packages last ran with, where they differ from the file's now
    fn undo(&self) -> BTreeMap<String, String> {
        let (Some((pair, ran)), Some(config)) = (&self.ran, self.config_frame()) else {
            return BTreeMap::new();
        };
        if self.running() || self.pair() != *pair {
            return BTreeMap::new();
        }
        config["items"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|i| i["src"] != "cli")
            .filter_map(|i| {
                let old = ran.get(i["key"].as_str()?)?;
                (i["value"].as_str() != Some(old.as_str())).then(|| (i["key"].as_str().unwrap().to_owned(), old.clone()))
            })
            .collect()
    }

    // put back the settings the model last ran with (the engine is stopped)
    pub async fn restore(&mut self) -> anyhow::Result<()> {
        let undo = self.undo();
        if !undo.is_empty() {
            self.offline(Some(&json!(undo))).await?;
        }
        Ok(())
    }

    fn config_frame(&self) -> Option<Value> {
        let state = self.backend.lock();
        state.frames.get(&ipc::CONFIG).and_then(|f| serde_json::from_slice(&f.body).ok())
    }

    // the last line the engine wrote (its reason, when it refuses to start), less its stats lines
    fn last_words(&self) -> String {
        use std::io::{Read, Seek, SeekFrom};
        let Ok(mut file) = std::fs::File::open(crate::paths::log("engine.log")) else {
            return String::new();
        };
        let len = file.metadata().map(|m| m.len()).unwrap_or(0);
        let mut tail = Vec::new();
        let _ = file.seek(SeekFrom::Start(self.log_at.max(len.saturating_sub(65536))));
        let _ = file.read_to_end(&mut tail);
        let tail = String::from_utf8_lossy(&tail);
        let line = tail.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('{')).last();
        line.unwrap_or_default().chars().take(600).collect()
    }

    // what the engine's start is doing, from its stats ("" once requests run; None before the first)
    fn phase(&self) -> Option<String> {
        let state = self.backend.lock();
        state.meta.as_ref()?;
        let stats: Value = serde_json::from_slice(&state.frames.get(&ipc::STATS)?.body).ok()?;
        Some(stats["loading"].as_str().unwrap_or_default().to_owned())
    }

    fn ready(&self) -> bool {
        self.child.is_some() && self.phase().is_some_and(|p| p.is_empty())
    }

    pub fn state(&self) -> Value {
        let phase = self.phase();
        let ready = self.child.is_some() && phase.as_deref() == Some("");
        let status = if !self.error.is_empty() {
            "error"
        } else if ready {
            "ready"
        } else if self.child.is_some() {
            "loading"
        } else {
            "unloaded"
        };
        let label = [&self.model, &self.image]
            .into_iter()
            .filter_map(|key| key.as_deref().and_then(package).map(|p| p.name()))
            .collect::<Vec<_>>()
            .join(" + ");
        let list = packages()
            .iter()
            .map(|p| json!({"id":p.key, "model":p.model.id, "quant":p.quant, "name":p.name(), "image":p.model.image, "available":p.path.is_file()}))
            .collect::<Vec<_>>();
        // stopped with an error: the settings it last ran with that differ now (what Undo puts back)
        let undo = if status == "error" { self.undo() } else { BTreeMap::new() };
        json!({"model":self.model, "image":self.image, "label":label, "status":status, "phase":phase, "pid":self.child.as_ref().map(|c| c.pid),
               "error":self.error, "undo":undo, "models":list})
    }

    pub fn publish(&self) {
        let state = self.state();
        self.backend.lock().engine = state;
    }

    pub fn stop(&mut self) {
        self.backend.detach();
        self.child.take();
        (self.model, self.image) = (None, None);
        self.publish();
    }

    pub async fn select(&mut self, change: Change) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let (mut model, mut image) = self.pair();
        let restart = matches!(change, Change::Restart);
        match change {
            Change::Load(keys) => {
                for key in keys {
                    let p = package(&key)
                        .ok_or_else(|| ApiError::bad(format!("Unknown model or no installed package of it: {key}"), "model"))?;
                    if !p.path.is_file() {
                        return Err(ApiError::bad(format!("Model package missing: {}", p.path.display()), "model"));
                    }
                    *(if p.model.image { &mut image } else { &mut model }) = Some(p.key);
                }
            }
            Change::Unload { image: true } => image = None,
            Change::Unload { image: false } => model = None,
            Change::Restart => {}
        }
        if self.pair() == (model.clone(), image.clone()) && self.child.is_some() && !restart {
            return Ok(());
        }
        if restart {
            let state = self.backend.lock();
            if let Some(config) = state
                .frames
                .get(&ipc::CONFIG)
                .and_then(|f| serde_json::from_slice::<Value>(&f.body).ok())
            {
                let changed = config["items"]
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .filter(|i| i["src"] != "cli")
                            .filter_map(|i| i["key"].as_str())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                self.args = self
                    .args
                    .chunks_exact(2)
                    .filter(|pair| {
                        !changed
                            .contains(&pair[0].trim_start_matches("--").replace('-', "_").as_str())
                    })
                    .flatten()
                    .cloned()
                    .collect();
            }
        }
        let was = self.pair();
        self.stop();
        self.error.clear();
        (self.model, self.image) = (model.clone(), image.clone()); // kept after an error: Restart tries them again
        if was.0.is_some() && model.is_none() || was.1.is_some() && image.is_none() {
            self.keep(); // unloaded by hand: not loaded at the next start
        }
        let path = |key: &Option<String>| key.as_deref().and_then(package).map(|p| p.path);
        let (package, image_package) = (path(&model), path(&image));
        if package.is_none() && image_package.is_none() {
            let _ = self.offline(None).await; // the Settings page without a model: the shared values
            self.publish();
            return Ok(());
        }
        // the expert routing statistics (the engine keeps them next to the package: QFN's expert-stats.bin, the others'
        // expert-stats-<id>.bin): an installed app's seed the first time, so its expert cache starts from known hot experts
        let name = match model.as_deref().and_then(|k| k.split('-').next()) {
            Some("qfn") => Some("expert-stats.bin"),
            Some("35b") => Some("expert-stats-35b.bin"),
            Some("dsf") => Some("expert-stats-dsf.bin"),
            Some("glm") => Some("expert-stats-glm.bin"),
            Some("m5n") => Some("expert-stats-m5n.bin"),
            _ => None,
        };
        if let (Some(name), Some(package)) = (name, &package) {
            let (seed, stats) = (crate::paths::install().join(name), package.with_file_name(name));
            if seed.is_file() && !stats.exists() {
                let _ = std::fs::copy(&seed, &stats);
            }
        }
        let assets = [package.clone(), image_package.clone()];
        let loaded = tokio::task::spawn_blocking(move || {
            assets.map(|path| path.map(|p| Tokens::load(&p).map(Arc::new)).transpose())
        })
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))?;
        let [tokens, image_tokens] =
            loaded.map(|t| t.map_err(|e| ApiError::unavailable(format!("Cannot load frontend model assets: {e}"))));
        let (tokens, image_tokens) = (tokens?, image_tokens?);
        let start = || -> anyhow::Result<(Child, SharedMemory, u64)> {
            let memory = SharedMemory::create()?;
            let mut command = vec![self.executable.to_string_lossy().into_owned()];
            command.extend(self.settings_args());
            command.extend(self.model_args());
            command.extend(["--mode".into(), "serve".into(), "--ipc".into(), memory.name.clone()]);
            let path = crate::paths::log("engine.log");
            let mut log = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(log, "\nStarting {command:?}")?;
            let at = log.metadata()?.len();
            let child = Child::spawn(&command, &self.root, &log)?;
            Ok((child, memory, at))
        };
        match start() {
            Ok((child, memory, at)) => {
                self.child = Some(child);
                self.files = [&package, &image_package].into_iter().flatten().cloned().collect();
                self.log_at = at;
                self.up = false;
                self.pending.clear();
                let name = |p: &PathBuf| p.file_name().unwrap().to_string_lossy().trim_end_matches(".flashbang.zip").to_owned();
                let id = model.as_deref().and_then(|k| k.split('-').next()).unwrap_or("").to_owned();
                let own = tokens.or(image_tokens.clone()).unwrap();
                let image = image_package.as_ref().map(&name).zip(image_tokens);
                self.backend.attach(memory, own, package.as_ref().map(&name).unwrap_or_default(), id, image);
            }
            Err(error) => {
                self.error = error.to_string();
                let _ = self.offline(None).await;
                self.publish();
                return Err(ApiError::unavailable(self.error.clone()));
            }
        }
        self.publish();
        Ok(())
    }

    // the packages that updates replaced, deleted once the engine does not read them (again at the next check if one is in use)
    fn tidy(&self) {
        let keys = replacing();
        let left: Vec<&String> = keys
            .iter()
            .filter(|k| {
                let Some(p) = package(k) else { return false };
                let Some(old) = p.old.as_ref().filter(|o| o.is_file() && !p.outdated()) else { return false };
                self.running() && self.files.contains(old) || std::fs::remove_file(old).is_err()
            })
            .collect();
        if left.len() < keys.len() {
            let _ = crate::paths::set("replaced", if left.is_empty() { Value::Null } else { json!(left) });
        }
    }

    pub async fn check(&mut self) {
        self.tidy();
        let exited = self
            .child
            .as_mut()
            .and_then(|child| child.poll().ok().flatten());
        let fault = self
            .backend
            .lock()
            .session
            .as_ref()
            .map(|s| s.memory.fault())
            .unwrap_or(0);
        if exited.is_some() || fault != 0 {
            // the model stays selected (Restart or Load starts it again) and its settings stay editable
            self.backend.detach();
            self.child.take();
            let words = self.last_words();
            let log = crate::paths::log("engine.log");
            self.error = match exited {
                Some(code) if !self.up && !words.is_empty() => format!("{words} (engine exit code {code})"),
                Some(code) if !words.is_empty() => format!("Engine exited ({code}); its last line: {words}"),
                Some(code) => format!("Engine exited ({code}); see {}", log.display()),
                None => format!("Shared-memory session failed ({fault})"),
            };
            let _ = self.offline(None).await;
        } else if self.ready() {
            if !self.up {
                let mut known = loaded_before();
                known.extend([&self.model, &self.image].into_iter().flatten().filter(|k| !loaded_before().contains(k)).cloned());
                let _ = crate::paths::set("loaded", json!(known));
                self.keep();
                crate::loras::send(&self.backend); // changed while it started
            }
            self.up = true;
            self.remember();
        }
        self.publish();
    }

    // the packages for the next start, when auto_load is on
    fn keep(&self) {
        let keys: Vec<&String> = [&self.model, &self.image].into_iter().flatten().collect();
        let _ = crate::paths::set("last", json!(keys));
    }

    // the settings in force while the engine runs: a restart setting changed since it started keeps its old value
    fn remember(&mut self) {
        let Some(config) = self.config_frame() else {
            return;
        };
        let pair = self.pair();
        if self.ran.as_ref().is_none_or(|(p, _)| *p != pair) {
            self.ran = Some((pair, BTreeMap::new()));
        }
        let ran = &mut self.ran.as_mut().unwrap().1;
        let restart: Vec<&str> = config["restart"].as_array().into_iter().flatten().filter_map(|k| k.as_str()).collect();
        for i in config["items"].as_array().into_iter().flatten().filter(|i| i["src"] != "cli") {
            let (Some(key), Some(value)) = (i["key"].as_str(), i["value"].as_str()) else {
                continue;
            };
            if !restart.contains(&key) || !ran.contains_key(key) {
                ran.insert(key.to_owned(), value.to_owned());
            }
        }
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        self.stop();
    }
}
