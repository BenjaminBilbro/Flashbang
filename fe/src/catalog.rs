// Model packages to download: the catalog (fe/catalog.json, written by tool/model_publish.py), their state in the
// models folder, the package this machine should start with, and downloads: many HTTP range requests at once into a
// preallocated .part file, resumable from its .part.json, checked against the catalog's SHA-256 before the package
// takes its name. LoRAs download the same way (loras.rs).
use crate::engine;
use anyhow::{Context, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Deserialize, Clone)]
pub struct Entry {
    pub key: String,    // <model>-<quant>
    pub file: String,   // <stem>-<quant>.flashbang.zip
    pub url: String,    // at a pinned revision
    pub size: u64,
    pub sha256: String,
    pub core: u64,      // the weights that want RAM or VRAM for full speed (QFN's: without its n-gram table)
    pub source: String, // the GGUF it repackages
    #[serde(default)]
    pub release: String, // the checkpoint it is of
}

#[derive(Deserialize)]
struct Catalog {
    packages: Vec<Entry>,
    #[serde(default)]
    residual_views: Vec<Entry>, // Residual view's projections: residual-view-<language model>-<image model>
}

// the built-in catalog, or one in the data folder (to try a catalog without building the app)
static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    let local = std::fs::read(crate::paths::data().join("catalog.json")).ok();
    serde_json::from_slice(local.as_deref().unwrap_or(include_bytes!("../catalog.json"))).expect("catalog.json")
});

pub fn entry(key: &str) -> Option<&'static Entry> {
    CATALOG.packages.iter().chain(&CATALOG.residual_views).find(|e| e.key == key)
}

// RAM and VRAM in bytes, read once
pub fn machine() -> (u64, u64) {
    static M: LazyLock<(u64, u64)> = LazyLock::new(|| {
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        let vram = nvml_wrapper::Nvml::init()
            .ok()
            .map(|nvml| {
                (0..nvml.device_count().unwrap_or(0))
                    .filter_map(|i| nvml.device_by_index(i).ok()?.memory_info().ok().map(|m| m.total))
                    .sum()
            })
            .unwrap_or(0);
        (system.total_memory(), vram)
    });
    *M
}

const GIB: u64 = 1 << 30;

// an MoE's experts that miss VRAM run from RAM; a dense model's weights must fit in VRAM
fn moe(key: &str) -> bool {
    key.starts_with("qfn-") || key.starts_with("dsf-") || key.starts_with("35b-") || key.starts_with("glm-") || key.starts_with("m5n-")
}

// A package runs at full speed here: an MoE's weights in RAM and VRAM with room for the system, a dense model's in
// VRAM
pub fn fits(e: &Entry) -> bool {
    let (ram, vram) = machine();
    if moe(&e.key) {
        e.core + 16 * GIB <= ram + vram
    } else {
        e.core + 4 * GIB <= vram
    }
}

// The QFN package to start with: the largest published quant that fits, else the smallest
pub fn recommend() -> Option<&'static Entry> {
    let qfn: Vec<_> = CATALOG.packages.iter().filter(|e| e.key.starts_with("qfn-") && !e.url.is_empty()).collect();
    qfn.iter().rev().find(|e| fits(e)).or(qfn.first()).copied()
}

// free bytes on the volume of a folder
pub fn free(dir: &Path) -> u64 {
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let dir = dir.ancestors().find(|p| p.exists()).unwrap_or(dir);
    let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_owned());
    let path = dir.to_string_lossy().trim_start_matches(r"\\?\").to_lowercase();
    disks
        .list()
        .iter()
        .filter(|d| path.starts_with(&d.mount_point().to_string_lossy().to_lowercase()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
        .unwrap_or(0)
}

const CHUNK: u64 = 32 << 20; // bytes a range request
const STREAMS: usize = 32; // range requests at once (the Hub's CDN gives a connection 2 - 3 MB/s)

// a site that files come from: the client named to it, and the Authorization header for its own address (the one it redirects
// to is signed)
pub struct Site {
    pub agent: &'static str,
    pub auth: Option<String>,
}

pub struct Job {
    pub name: String, // the file's
    pub total: u64,
    pub done: AtomicU64,      // bytes downloaded, then checked
    pub state: Mutex<String>, // downloading, verifying, done, cancelled, or the error
    cancel: AtomicBool,
    rate: Mutex<(Instant, u64, f64)>, // the last sample's time and bytes, bytes / s
}

impl Job {
    pub fn state(&self) -> String {
        self.state.lock().unwrap().clone()
    }

    fn set(&self, s: impl Into<String>) {
        *self.state.lock().unwrap() = s.into();
    }

    fn json(&self) -> Value {
        json!({"name":self.name, "state":self.state(), "done":self.done.load(Ordering::Relaxed), "total":self.total, "rate":self.rate()})
    }

    // bytes / s, smoothed over 10 s or so
    pub fn rate(&self) -> f64 {
        let mut r = self.rate.lock().unwrap();
        let (now, done) = (Instant::now(), self.done.load(Ordering::Relaxed));
        let dt = now.duration_since(r.0).as_secs_f64();
        if dt >= 1.0 {
            let fresh = done.saturating_sub(r.1) as f64 / dt;
            let a = if r.2 == 0. { 1. } else { 1. - (-dt / 10.).exp() };
            *r = (now, done, r.2 + a * (fresh - r.2));
        }
        r.2
    }
}

#[derive(Default)]
pub struct Downloads {
    jobs: Mutex<HashMap<String, Arc<Job>>>,
}

impl Downloads {
    pub fn job(&self, key: &str) -> Option<Arc<Job>> {
        self.jobs.lock().unwrap().get(key).cloned()
    }

    // the download in flight, if any: (key, job)
    pub fn active(&self) -> Option<(String, Arc<Job>)> {
        self.jobs
            .lock()
            .unwrap()
            .iter()
            .find(|(_, j)| matches!(j.state().as_str(), "downloading" | "verifying"))
            .map(|(k, j)| (k.clone(), j.clone()))
    }

    // the latest download that failed: (key, why)
    pub fn failed(&self) -> Option<(String, String)> {
        self.jobs
            .lock()
            .unwrap()
            .iter()
            .map(|(k, j)| (k.clone(), j.state()))
            .find(|(_, s)| !matches!(s.as_str(), "downloading" | "verifying" | "done" | "cancelled"))
    }

    // how each goes, by key
    pub fn all(&self) -> Value {
        let jobs = self.jobs.lock().unwrap();
        jobs.iter().map(|(k, j)| (k.clone(), j.json())).collect::<serde_json::Map<_, _>>().into()
    }

    pub fn start(self: &Arc<Self>, key: &str) -> anyhow::Result<()> {
        let e = entry(key).with_context(|| format!("no package {key} in the catalog"))?.clone();
        if e.url.is_empty() {
            bail!("{key} is not published yet");
        }
        if let Some(old) = engine::package(key).and_then(|p| p.old) {
            remove_parts(&old); // of the older release: not to be finished
        }
        self.file(e, crate::paths::models(), Site { agent: "flashbang", auth: None })
    }

    // a file into a folder
    pub fn file(self: &Arc<Self>, e: Entry, dir: PathBuf, site: Site) -> anyhow::Result<()> {
        if dir.join(&e.file).is_file() {
            bail!("{} is already installed", e.file);
        }
        if let Some(j) = self.job(&e.key)
            && matches!(j.state().as_str(), "downloading" | "verifying")
        {
            return Ok(());
        }
        std::fs::create_dir_all(&dir)?;
        let part = dir.join(format!("{}.part", e.file));
        let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if free(&dir) + have < e.size + GIB {
            bail!("{} needs {:.1} GB free in {}", e.file, e.size as f64 / 1e9, dir.display());
        }
        let job = Arc::new(Job {
            name: e.file.clone(),
            total: e.size,
            done: AtomicU64::new(0),
            state: Mutex::new("downloading".into()),
            cancel: AtomicBool::new(false),
            rate: Mutex::new((Instant::now(), 0, 0.)),
        });
        let mut jobs = self.jobs.lock().unwrap();
        jobs.retain(|_, j| matches!(j.state().as_str(), "downloading" | "verifying"));   // only the latest outcome
        jobs.insert(e.key.clone(), job.clone());
        drop(jobs);
        // on threads of its own: its file writes don't hold up the app, and the app doesn't hold up the download
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build();
            match runtime.map_err(anyhow::Error::from).and_then(|r| r.block_on(download(&job, &e, &dir, site))) {
                Ok(true) => {
                    engine::replaced(&e.key);
                    job.set("done");
                }
                Ok(false) => job.set("cancelled"),
                Err(error) => job.set(format!("{error:#}")),
            }
        });
        Ok(())
    }

    pub fn cancel(&self, key: &str) {
        if let Some(j) = self.job(key) {
            j.cancel.store(true, Ordering::Relaxed);
        }
    }

    // its partial file discarded: nothing to resume
    pub fn forget(&self, key: &str) {
        self.jobs.lock().unwrap().retain(|k, j| k != key || matches!(j.state().as_str(), "downloading" | "verifying"));
    }
}

// the chunks a .part file has, from its .part.json (for this size and checksum)
fn progress(meta: &Path, e: &Entry, n: usize) -> Vec<bool> {
    std::fs::read(meta)
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .filter(|v| v["size"] == e.size && v["sha256"] == e.sha256.as_str())
        .and_then(|v| v["chunks"].as_str().map(|s| s.bytes().map(|c| c == b'1').collect::<Vec<_>>()))
        .filter(|c| c.len() == n)
        .unwrap_or_else(|| vec![false; n])
}

fn write_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            done += file.seek_write(&buf[done..], offset + done as u64)?;
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
}

// The file's address on its site's CDN, where the site redirects: the Hub allows 3000 redirects in 5 minutes, the
// address is signed for an hour
struct Cdn {
    hub: String,
    auth: Option<String>,
    url: Mutex<Option<(String, Instant)>>,
}

impl Cdn {
    async fn url(&self, client: &reqwest::Client) -> anyhow::Result<String> {
        if let Some((url, t)) = self.url.lock().unwrap().clone()
            && t.elapsed() < Duration::from_secs(1800)
        {
            return Ok(url);
        }
        let mut r = client.get(&self.hub).header("Range", "bytes=0-0");
        if let Some(auth) = &self.auth {
            r = r.header("Authorization", auth); // (reqwest keeps it from another host)
        }
        let r = r.send().await?.error_for_status()?;
        let url = r.url().to_string();
        *self.url.lock().unwrap() = Some((url.clone(), Instant::now()));
        Ok(url)
    }

    fn forget(&self) {
        *self.url.lock().unwrap() = None;
    }
}

// (false: cancelled before it was installed)
async fn download(job: &Arc<Job>, e: &Entry, dir: &Path, site: Site) -> anyhow::Result<bool> {
    let (out, part) = (dir.join(&e.file), dir.join(format!("{}.part", e.file)));
    let meta = dir.join(format!("{}.part.json", e.file));
    let n = e.size.div_ceil(CHUNK) as usize;
    let chunks = Arc::new(Mutex::new(progress(&meta, e, n)));
    let file = Arc::new(std::fs::OpenOptions::new().create(true).write(true).read(true).open(&part)?);
    file.set_len(e.size)?;
    let have = chunks.lock().unwrap().iter().filter(|&&c| c).count() as u64;
    job.done.store((have * CHUNK).min(e.size), Ordering::Relaxed);
    *job.rate.lock().unwrap() = (Instant::now(), job.done.load(Ordering::Relaxed), 0.);
    let todo: Vec<_> = (0..n).rev().filter(|&i| !chunks.lock().unwrap()[i]).collect(); // taken from the end: in file order
    let todo = Arc::new(Mutex::new(todo));
    // a connection that sends nothing for 30 s is dropped and its chunk asked for again
    let client = reqwest::Client::builder()
        .user_agent(site.agent)
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(30))
        .build()?;
    let cdn = Arc::new(Cdn { hub: e.url.clone(), auth: site.auth, url: Mutex::new(None) });
    let save = |chunks: &[bool]| {
        let s: String = chunks.iter().map(|&c| if c { '1' } else { '0' }).collect();
        std::fs::write(&meta, json!({"size":e.size, "sha256":e.sha256, "chunks":s}).to_string())
    };

    // the streams: each takes the next chunk, asking again for one that fails (the first to give up stops them all)
    let mut tasks = Vec::new();
    for _ in 0..STREAMS {
        let (job, file, chunks, todo, client, cdn) = (job.clone(), file.clone(), chunks.clone(), todo.clone(), client.clone(), cdn.clone());
        let size = e.size;
        tasks.push(tokio::spawn(async move {
            loop {
                if job.cancel.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let Some(i) = todo.lock().unwrap().pop() else {
                    return Ok(());
                };
                let (start, end) = (i as u64 * CHUNK, ((i as u64 + 1) * CHUNK).min(size));
                let mut tries = 0;
                loop {
                    match fetch(&client, &cdn, &file, start, end, &job).await {
                        Ok(()) => {
                            chunks.lock().unwrap()[i] = true;
                            break;
                        }
                        Err(_) if job.cancel.load(Ordering::Relaxed) => return Ok(()),
                        Err(error) => {
                            tries += 1;
                            if tries >= 20 {
                                job.cancel.store(true, Ordering::Relaxed);
                                return Err(error);
                            }
                            tokio::time::sleep(Duration::from_secs((3 * tries).min(30))).await;
                        }
                    }
                }
            }
        }));
    }
    let mut tick = tokio::time::interval(Duration::from_secs(2));
    while !tasks.iter().all(|t| t.is_finished()) {
        tick.tick().await;
        let c = chunks.lock().unwrap().clone();
        let _ = save(&c);
    }
    let mut result = Ok(());
    for t in tasks {
        result = result.and(t.await?);
    }
    let c = chunks.lock().unwrap().clone();
    save(&c)?;
    drop(file);
    result?;
    if job.cancel.load(Ordering::Relaxed) {
        return Ok(false);
    }

    // the whole file against the catalog's checksum, then its name
    job.set("verifying");
    job.done.store(0, Ordering::Relaxed);
    let (j, p) = (job.clone(), part.clone());
    let sum = tokio::task::spawn_blocking(move || -> std::io::Result<String> {
        let mut f = File::open(p)?;
        let (mut h, mut buf) = (Sha256::new(), vec![0u8; 8 << 20]);
        loop {
            let k = f.read(&mut buf)?;
            if k == 0 || j.cancel.load(Ordering::Relaxed) {
                return Ok(format!("{:x}", h.finalize()));
            }
            h.update(&buf[..k]);
            j.done.fetch_add(k as u64, Ordering::Relaxed);
        }
    })
    .await??;
    if job.cancel.load(Ordering::Relaxed) {
        return Ok(false);
    }
    if sum != e.sha256 {
        let _ = std::fs::remove_file(&meta);
        let _ = std::fs::remove_file(&part);
        bail!("{} did not download intact (checksum mismatch); try again", e.file);
    }
    std::fs::rename(&part, &out)?;
    let _ = std::fs::remove_file(&meta);
    Ok(true)
}

// one chunk into the file, written and counted as it arrives
async fn fetch(client: &reqwest::Client, cdn: &Cdn, file: &File, start: u64, end: u64, job: &Job) -> anyhow::Result<()> {
    let url = cdn.url(client).await?;
    let mut r = client.get(&url).header("Range", format!("bytes={start}-{}", end - 1)).send().await?;
    if r.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        cdn.forget(); // expired, or moved: the Hub redirects again
        bail!("{}: HTTP {}", cdn.hub, r.status());
    }
    let (mut at, mut buf) = (start, Vec::with_capacity(1 << 20));
    let read: anyhow::Result<()> = async {
        while let Some(piece) = r.chunk().await? {
            if job.cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            job.done.fetch_add(piece.len() as u64, Ordering::Relaxed);
            buf.extend_from_slice(&piece);
            if buf.len() >= 1 << 20 {
                write_at(file, &buf, at)?;
                at += buf.len() as u64;
                buf.clear();
            }
        }
        write_at(file, &buf, at)?;
        at += buf.len() as u64;
        buf.clear();
        if at != end {
            bail!("{}: short range", cdn.hub);
        }
        Ok(())
    }
    .await;
    if let Err(error) = read {
        job.done.fetch_sub(at - start + buf.len() as u64, Ordering::Relaxed); // counted again by the retry
        return Err(error);
    }
    Ok(())
}

// the catalog with each package's state here, for the dashboard's Model and Diffusion pages and the status window (running:
// the files the engine has open)
pub fn status(downloads: &Downloads, loaded: &[Option<String>], running: &[PathBuf]) -> Value {
    let dir = crate::paths::models();
    let (ram, vram) = machine();
    let rec = recommend().map(|e| e.key.clone());
    let list: Vec<Value> = engine::packages()
        .iter()
        .map(|p| {
            let e = entry(&p.key);
            let job = downloads.job(&p.key);
            let installed = p.path.is_file();
            let loaded = loaded.iter().flatten().any(|k| *k == p.key);
            let partial = [Some(&p.new), p.old.as_ref()].into_iter().flatten().any(|f| part(f, "").exists());
            let published = e.is_some_and(|e| !e.url.is_empty());
            // the older release's package is installed, or still runs beside the newer one
            let outdated = p.outdated() && published;
            let replaced = loaded && !p.outdated() && p.old.as_ref().is_some_and(|o| running.contains(o));
            let size = if p.outdated() { std::fs::metadata(&p.path).ok().map(|m| m.len()) } else { e.map(|e| e.size) };
            json!({"key":p.key, "model":p.model.id, "model_name":p.model.name, "quant":p.quant, "name":p.name(), "image":p.model.image,
                "file":p.path.file_name().map(|f| f.to_string_lossy().into_owned()), "installed":installed, "loaded":loaded,
                "size":size, "core":e.map(|e| e.core), "source":e.filter(|_| !p.outdated()).map(|e| e.source.clone()),
                "outdated":outdated, "replaced":replaced, "release":e.map(|e| e.release.clone()), "new_size":e.map(|e| e.size),
                "published":published, "fits":e.map(fits), "moe":moe(&p.key), "recommended":rec.as_deref() == Some(p.key.as_str()),
                "partial":partial && job.is_none(),
                "job":job.map(|j| j.json())})
        })
        .collect();
    let views: Vec<Value> = CATALOG
        .residual_views
        .iter()
        .map(|e| json!({"key":e.key, "size":e.size, "installed":dir.join(&e.file).is_file(), "job":downloads.job(&e.key).map(|j| j.json())}))
        .collect();
    let kv = crate::paths::setting("kv_dir").and_then(|v| v.as_str().map(PathBuf::from));
    let kv_shown = kv.clone().unwrap_or_else(|| std::env::temp_dir().join("flashbang-kv"));
    json!({"models_dir":dir, "free":free(&dir), "models_default":crate::paths::setting("models_dir").is_none(),
        "kv_dir":kv_shown, "kv_free":free(&kv_shown), "kv_default":kv.is_none(),
        "ram":ram, "vram":vram, "recommended":rec, "packages":list, "residual_views":views})
}

// a package's partial download, or its record
fn part(file: &Path, more: &str) -> PathBuf {
    file.with_file_name(format!("{}.part{more}", file.file_name().unwrap().to_string_lossy()))
}

fn remove_parts(file: &Path) {
    for more in ["", ".json"] {
        let _ = std::fs::remove_file(part(file, more));
    }
}

// a package's partial download out of the models folder
pub fn discard(key: &str) -> anyhow::Result<engine::Package> {
    let p = engine::package(key).filter(|p| p.key == key).with_context(|| format!("unknown package {key}"))?;
    remove_parts(&p.new);
    if let Some(old) = &p.old {
        remove_parts(old);
    }
    Ok(p)
}

// the package too
pub fn delete(key: &str) -> anyhow::Result<()> {
    let p = discard(key)?;
    if p.path.is_file() {
        std::fs::remove_file(&p.path)?;
    }
    Ok(())
}
