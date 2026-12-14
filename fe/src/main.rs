#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod api;
mod backend;
mod catalog;
mod chats;
#[cfg(test)]
mod checks;
mod desktop;
mod engine;
mod fim;
mod http;
mod images;
mod ipc;
mod loras;
mod metrics;
mod paths;
mod responses;
mod snapshot;
mod speed;
mod text;
mod tokenizer;
mod update;
mod vision;

use anyhow::{Context, Result, ensure};
use axum::serve::ListenerExt;
use clap::Parser;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU16, AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{Mutex, mpsc, oneshot};

pub enum Action {
    Load(String), // a package, beside the other kind's
    Unload { image: bool },
    Update,           // install the newer release
    Cancel,           // the download in flight
    Open,
    Dashboard,
    Models, // the dashboard's Model page
    Serve(tokio::net::TcpListener), // the API and dashboard move to this listener (the port setting)
    Quit,
}
pub struct App {
    root: PathBuf,
    backend: Arc<backend::Backend>,
    downloads: Arc<catalog::Downloads>,
    lora_downloads: Arc<catalog::Downloads>,
    actions: mpsc::UnboundedSender<Action>, // to the main loop
    engine: Mutex<engine::Engine>,
    test_number: AtomicUsize,
    speed: Arc<speed::Test>,
    port: AtomicU16, // the port served now
    port_flag: bool, // --port holds it for this run
}

#[derive(Parser)]
#[command(about = "Flashbang tray host, dashboard and OpenAI-compatible API")]
struct Options {
    #[arg(long, help = "Serve on this port instead of the port setting (11434 by default)")]
    port: Option<u16>,
    #[arg(long, help = "Load this model at the start, e.g. qfn-q3 (once more for an image model)")]
    model: Vec<String>,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    no_tray: bool,
    #[arg(long, hide = true)]
    engine_exe: Option<PathBuf>,
    #[arg(last = true)]
    engine_args: Vec<String>,
}

pub fn unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}

fn root() -> PathBuf {
    let executable = std::env::current_exe().unwrap();
    executable
        .ancestors()
        .find(|p| p.join("rt").is_dir())
        .unwrap_or(executable.parent().unwrap())
        .to_owned()
}

// a note in local/flashbang/engine.log, beside the engine's output
fn note(text: &str) {
    use std::io::Write;
    let path = paths::log("engine.log");
    if let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(log, "{text}");
    }
}

// the status window's bar for the download in flight: its title, the share done, and how far it has to go
fn download_bar(downloads: &catalog::Downloads) -> Option<(String, f32, String)> {
    let (key, job) = downloads.active()?;
    let name = engine::package(&key).map(|p| p.name()).unwrap_or(key);
    let (done, total, rate) = (job.done.load(std::sync::atomic::Ordering::Relaxed) as f64, job.total as f64, job.rate());
    let f = (done / total.max(1.)) as f32;
    if job.state() == "verifying" {
        return Some((format!("Checking {name}"), f, format!("{:.0}% of {:.1} GB read", 100. * f, total / 1e9)));
    }
    let left = (rate > 0.).then(|| (total - done) / rate).map(|s| {
        if s >= 3600. { format!(" · {} h {} min left", (s / 3600.) as u64, (s % 3600. / 60.) as u64) } else { format!(" · {} min left", (s / 60.).ceil() as u64) }
    });
    Some((format!("Downloading {name}"), f,
        format!("{:.1} of {:.1} GB · {:.0} MB/s{}", done / 1e9, total / 1e9, rate / 1e6, left.unwrap_or_default())))
}

// with nothing to show: why a download stopped, or with nothing installed the package to start with
fn hint(downloads: &catalog::Downloads) -> String {
    if downloads.active().is_some() {
        return String::new();
    }
    if let Some((key, why)) = downloads.failed() {
        return format!("The download of {key} stopped: {why}");
    }
    if engine::packages().iter().any(|p| p.path.is_file()) {
        return String::new();
    }
    match catalog::recommend().and_then(|e| Some((e, engine::package(&e.key)?))) {
        Some((e, p)) => format!("Recommended for this PC: {} · {:.0} GB. Download it from Model.", p.name(), e.size as f64 / 1e9),
        None => "No models installed yet.".into(),
    }
}

// the API and dashboard on a listener until stop, which lets the requests in flight finish
fn serve(
    listener: tokio::net::TcpListener,
    router: axum::Router,
) -> (oneshot::Sender<()>, tokio::task::JoinHandle<std::io::Result<()>>) {
    let (stop, stopped) = oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(
            listener.tap_io(|stream| {
                let _ = stream.set_nodelay(true);
            }),
            router,
        )
        .with_graceful_shutdown(async {
            let _ = stopped.await;
        })
        .await
    });
    (stop, server)
}

// a change of models from the tray or at the start; its error is the engine's
async fn select(app: Arc<App>, change: engine::Change) {
    let mut engine = app.engine.lock().await;
    if let Err(error) = engine.select(change).await {
        engine.error = error.message;
        engine.publish();
    }
}

#[tokio::main(worker_threads = 2)]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("Flashbang: {error:#}");
        let path = paths::log("frontend.log");
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            use std::io::Write;
            let _ = writeln!(file, "Flashbang: {error:#}");
        }
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let options = Options::parse();
    ensure!(
        options.engine_args.len() % 2 == 0
            && options
                .engine_args
                .chunks_exact(2)
                .all(|p| p[0].starts_with("--")
                    && !["model", "image_model", "image_loras", "ipc", "config", "mode"]
                        .contains(&p[0][2..].replace('-', "_").as_str())),
        "Engine settings must be --key value pairs; the frontend owns the models, transport, config and mode"
    );
    let root = options.root.unwrap_or_else(root).canonicalize()?;
    paths::init(root.clone());
    let instance = desktop::Instance::acquire()?;
    if !instance.first {
        instance.activate();
        return Ok(());
    }
    let config = options
        .config
        .unwrap_or_else(|| paths::data().join("flashbang.yaml"));
    let executable = options.engine_exe.unwrap_or_else(|| {
        root.join(if cfg!(windows) {
            "rt/flashbang.exe"
        } else {
            "rt/flashbang"
        })
    });
    engine::load_models(&executable)
        .with_context(|| format!("Cannot read the model list from {}", executable.display()))?;
    for model in &options.model {
        ensure!(
            engine::package(model).is_some(),
            "Unknown model {model}, or no installed package of it; packages: {}",
            engine::packages()
                .iter()
                .map(|p| p.key.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    loras::start();
    let backend = Arc::new(backend::Backend::default());
    let mut engine = engine::Engine::new(
        root.clone(),
        config,
        executable,
        options.engine_args,
        backend.clone(),
    );
    let _ = engine.offline(None).await; // the Settings page before a model loads
    engine.publish();
    let (actions, mut requests) = mpsc::unbounded_channel();
    let port = options.port.unwrap_or_else(paths::port);
    let app = Arc::new(App {
        actions: actions.clone(),
        root,
        backend: backend.clone(),
        downloads: Arc::new(catalog::Downloads::default()),
        lora_downloads: Arc::new(catalog::Downloads::default()),
        engine: Mutex::new(engine),
        test_number: AtomicUsize::new(unix_nanos() as usize / 1000), // (each run starts elsewhere in them)
        speed: Arc::new(speed::Test::default()),
        port: AtomicU16::new(port),
        port_flag: options.port.is_some(),
    });
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port))
        .await
        .with_context(|| format!("Cannot serve on port {port}"))?;
    tokio::spawn(async {
        loop {
            if let Err(e) = update::check().await {
                note(&format!("update check: {e:#}"));
            }
            tokio::time::sleep(Duration::from_secs(24 * 3600)).await;
        }
    });
    let tray = if cfg!(windows) && !options.no_tray {
        Some(desktop::Tray::new(actions.clone())?)
    } else {
        None
    };
    if let Some(tray) = &tray
        && !engine::packages().iter().any(|p| p.path.is_file())
    {
        tray.show(); // the first run: the status window suggests a package
    }
    let router = http::router(app.clone());
    let (mut stop, mut server) = serve(listener, router.clone());
    let metrics = tokio::spawn(metrics::run(backend.clone()));
    let text_backend = backend.clone();
    let text = tokio::spawn(async move {
        let mut clock = tokio::time::interval(Duration::from_millis(100));
        loop {
            clock.tick().await;
            text_backend.texts();
        }
    });
    let url = || format!("http://127.0.0.1:{}/", app.port.load(Ordering::Relaxed));
    println!("Flashbang on {} — select a model from the tray menu", url());
    let start = if options.model.is_empty() && paths::setting("auto_load") == Some(true.into()) {
        engine::last()
    } else {
        options.model
    };
    if !start.is_empty() {
        tokio::spawn(select(app.clone(), engine::Change::Load(start)));
    }
    let mut clock = tokio::time::interval(Duration::from_millis(250));
    let mut browser = None::<tokio::task::JoinHandle<()>>;
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = clock.tick() => {
                let mut engine = app.engine.lock().await;
                engine.check().await;
                let state = engine.state();
                if let Some(tray) = &tray {
                    let label = match state["status"].as_str().unwrap_or("") {
                        "ready" => state["label"].as_str().unwrap_or("").to_owned(),
                        "loading" => format!("Loading {}", state["label"].as_str().unwrap_or("")),
                        "error" => format!("{} stopped", state["label"].as_str().filter(|l| !l.is_empty()).unwrap_or("The engine")),
                        _ => "No model loaded".into(),
                    };
                    let (stats, experts, drawing) = {
                        let b = backend.lock();
                        (b.frames.get(&ipc::STATS).and_then(|r| serde_json::from_slice::<serde_json::Value>(&r.body).ok()).unwrap_or_default(),
                         b.meta.as_ref().is_some_and(|m| m["memory"]["expert_bytes"].as_u64().unwrap_or(0) > 0), b.drawing())
                    };
                    let ready = state["status"] == "ready";
                    let images = format!("{drawing} image{}", if drawing == 1 { "" } else { "s" });
                    let detail = if ready && state["model"].is_null() {
                        if drawing > 0 { images } else { "Waiting for an image request".into() }
                    } else if ready {
                        let streams = format!("{} active · {} queued · {:.1} ms per step", stats["active"].as_u64().unwrap_or(0),
                            stats["queued"].as_u64().unwrap_or(0), stats["step_ms"].as_f64().unwrap_or(0.));
                        if drawing > 0 { format!("{images} · {streams}") } else { streams }
                    } else if state["status"] == "loading" {
                        match state["phase"].as_str() { Some(p) if !p.is_empty() => format!("Loading the model: {p}…"), _ => "Loading the model…".into() }
                    }
                    else if state["status"] == "error" { state["error"].as_str().unwrap_or("").to_owned() }   // the engine's reason
                    else { "Select a model from the tray menu".into() };
                    // the graph's sample: tokens / s, expert cache hits and MTP drafts kept (NaN while they mean nothing)
                    let f = |k: &str| stats[k].as_f64().unwrap_or(0.) as f32;
                    let sample = ready.then(|| [f("gen_s"), if experts && f("steps_s") > 0. { f("expert_hit") } else { f32::NAN },
                        if f("drafts_s") > 0. { f("mtp_accept") } else { f32::NAN }]);
                    let loaded = ["model", "image"].iter().filter_map(|k| state[*k].as_str().map(str::to_owned)).collect();
                    tray.update(loaded, &label, &detail, sample);
                    tray.progress(download_bar(&app.downloads), hint(&app.downloads));
                    if browser.as_ref().is_some_and(|t| t.is_finished()) { browser = None; tray.dashboard_ready(); }
                }
                if instance.requested() { let _ = actions.send(Action::Open); }
            }
            action = requests.recv() => match action {
                Some(Action::Quit) | None => break,
                Some(Action::Update) => {
                    let actions = actions.clone();
                    tokio::spawn(async move {
                        match update::install().await {
                            Ok(()) => { let _ = actions.send(Action::Quit); }   // the installer replaces the program
                            Err(e) => note(&format!("update: {e:#}")),
                        }
                    });
                }
                Some(Action::Open) => if let Some(tray) = &tray { tray.show(); } else { let _ = actions.send(Action::Dashboard); },
                Some(Action::Dashboard) => if browser.as_ref().is_none_or(|t| t.is_finished()) {
                    let url = url(); browser = Some(tokio::task::spawn_blocking(move || desktop::open_dashboard(&url)));
                }
                Some(Action::Cancel) => if let Some((key, _)) = app.downloads.active() { app.downloads.cancel(&key); },
                Some(Action::Models) => {
                    let url = format!("{}#model", url());
                    tokio::task::spawn_blocking(move || desktop::open_dashboard(&url));
                }
                // the old listener closes; its requests in flight finish
                Some(Action::Serve(listener)) => {
                    let _ = stop.send(());
                    (stop, server) = serve(listener, router.clone());
                }
                Some(Action::Load(key)) => { tokio::spawn(select(app.clone(), engine::Change::Load(vec![key]))); }
                Some(Action::Unload { image }) => { tokio::spawn(select(app.clone(), engine::Change::Unload { image })); }
            }
        }
    }
    {
        let mut engine = app.engine.lock().await;
        engine.closed = true;
        engine.stop();
    }
    metrics.abort();
    text.abort();
    drop(tray);
    let _ = stop.send(());
    if tokio::time::timeout(Duration::from_secs(2), server)
        .await
        .is_err()
    {
        backend.detach();
    }
    Ok(())
}
