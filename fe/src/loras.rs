// Community LoRAs for the image model (RUNTIME.md 2.8): the .safetensors files in the models folder and its loras folder; the
// set in force, which of them and how strongly (desktop.json), as the list the engine loads (rt/lora.h); and Civitai's
// search, descriptions and downloads. What Civitai says of a file is beside it, in <its name>.civitai.info, where other
// apps keep it too.
use crate::{
    backend::Backend,
    catalog::{Downloads, Entry, Site},
    ipc,
};
use anyhow::{Context, Result, bail, ensure};
use futures_util::future::join_all;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, HashSet},
    fmt::Write,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, SystemTime},
};

const CIVITAI: &str = "https://civitai.com";
const PICTURES: &str = "https://image.civitai.com/";
const AGENT: &str = "reqwest";
// in a name, hidden without nsfw even where its creator did not mark the model so
const CRUDE: &str = "ass anal bdsm blowjob boob boobs breast breasts cock cum dick erotic fetish fuck hentai lewd milf naked nipple nipples \
nsfw nude nudes nudity penis piss porn porno pussy sex shit slut tits topless uncensored undress vagina";

// the image models whose LoRAs run here (model/models.h's ids, names), and the base models on Civitai whose LoRAs are theirs
// with the strength to start with: a LoRA made on FLUX 3 Klein's undistilled model is too strong for the distilled one
type Bases = &'static [(&'static str, f64)];
const KINDS: [(&str, &str, Bases); 2] =
    [("flux3k", "FLUX 3 Image Klein", &[("Flux.3 Klein", 1.), ("Flux.3 Klein-base", 0.75)]), ("moss", "MOSS-Image", &[("MOSS Image", 1.)])];
static IMAGE: Mutex<String> = Mutex::new(String::new()); // the id of the image model the engine runs, or is about to

fn image() -> String {
    let id = IMAGE.lock().unwrap().clone();
    if id.is_empty() { KINDS[0].0.into() } else { id }
}

fn bases() -> Bases {
    KINDS.iter().find(|k| k.0 == image()).map_or(&[], |k| k.2)
}

// the distillation LoRAs of an image model: known by their size and the checksum of their first MiB, they make a picture in
// their steps without guidance in place of the model's (rt/moss.h). The first time a package of the model is downloaded,
// the first of them comes with it, in force; never again (`distilled` in desktop.json: the models it came with).
// MOSS-Image's first is akhaliq's turbo LoRA cut to rank 8 (tool/lora_cut.py, RUNTIME.md 2.8), its second the original
// that 0.14.2 downloaded
struct Distilled {
    model: &'static str,
    steps: u32,
    title: &'static str,  // its name on the Diffusion page
    file: &'static str,   // its name in the loras folder
    url: &'static str,    // at a pinned revision
    size: u64,
    sha256: &'static str, // of the file, and of its first MiB
    head: &'static str,
    civitai: (u64, u64), // the model and version Civitai has it (or the original it was cut from) as
}
const DISTILLED: [Distilled; 2] = [
    Distilled {
        model: "moss",
        steps: 4,
        title: "MOSS-Image Turbo",
        file: "moss_image_sft_4step_v2.0_rank8.safetensors",
        url: "https://huggingface.co/StuartRiffle/MOSS-Image-Flashbang/resolve/2bc98fed32a69f0453fc0bef552ea44f7ee7d55b/moss_image_sft_4step_v2.0_rank8.safetensors",
        size: 37248152,
        sha256: "c530c8ddbb8185273ddcf87e14d1702b690504533c2315a5ec4e2e69174c7313",
        head: "62451307d01cce9bcb54fbe39f850205f58c3770cd433d25780deaa5f6f44591",
        civitai: (3006599, 3414934),
    },
    Distilled {
        model: "moss",
        steps: 4,
        title: "MOSS-Image Turbo (the 1.19 GB original)",
        file: "moss_image_sft_4step_v2.0.safetensors",
        url: "https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps/resolve/2ded95c37a029360245926fe72e475e30039bbfb/moss_image_sft_4step_v2.0.safetensors",
        size: 1189176752,
        sha256: "154c7f1455c3bf9925945c2f1ea2e4f09d0d0c67256081384a094b2b585f913f",
        head: "852cecb2cda75463f94480e6894890a9bdb22ff2bcd2fcd23c63d8a578f6770d",
        civitai: (3006599, 3414934),
    },
];

// a file of the model's, if it is one of its distillation LoRAs
fn distilled(path: &Path, size: u64, model: &str) -> Option<&'static Distilled> {
    let head = || -> std::io::Result<String> {
        let mut h = Sha256::new();
        std::io::copy(&mut File::open(path)?.take(1 << 20), &mut h)?;
        Ok(format!("{:x}", h.finalize()))
    };
    DISTILLED.iter().find(|d| d.model == model && d.size == size && head().is_ok_and(|h| h == d.head))
}

// ---- the files

// the product B A of one of the model's matrices, [n][rank] [rank][k]: the parts' types and places in the file
#[derive(Debug, PartialEq)]
struct Pair {
    matrix: String,
    k: u64,
    n: u64,
    rank: u64,
    scale: f64,
    a: (&'static str, u64),
    b: (&'static str, u64),
}

#[derive(Debug, Default)]
struct Lora {
    pairs: Vec<Pair>,
    model: &'static str, // the image model whose matrices they are
    why: String,         // it cannot be used
    steps: u32,          // of a distillation LoRA (DISTILLED), else 0
    title: &'static str, // a distillation LoRA's name
}

type Target = (&'static str, String, u64, u64); // a matrix [n][k] of an image model

// the image models' matrices by the names LoRA files have for them, with underscores for dots (as kohya's have). FLUX 3
// Klein's: the checkpoint's own, Diffusers', and a block's q, k and v as one; MOSS-Image's: the checkpoint's own, and a
// block's q, k and v as one
static MATRICES: LazyLock<HashMap<String, Vec<Target>>> = LazyLock::new(|| {
    const D: u64 = 3072;
    let mut map: HashMap<String, Vec<Target>> = HashMap::new();
    let mut add = |model, alias: String, name: &str, n, k| map.entry(alias.replace('.', "_")).or_default().push((model, name.to_owned(), n, k));
    let parts = [
        ("q_proj", "attn.to_q", D, D),
        ("k_proj", "attn.to_k", D, D),
        ("v_proj", "attn.to_v", D, D),
        ("attn_out", "attn.to_out.0", D, D),
        ("mlp_in", "ff.linear_in", 6 * D, D),
        ("mlp_out", "ff.linear_out", D, 3 * D),
    ];
    for (blocks, theirs, count) in [
        ("content_mode_blocks.image", "mode_blocks.image", 5),
        ("txt_mode_blocks", "txt_mode_blocks", 5),
        ("single_blocks", "single_transformer_blocks", 28),
    ] {
        for i in 0..count {
            for (p, (part, other, n, k)) in parts.into_iter().enumerate() {
                let name = format!("{blocks}.{i}.{part}");
                add("flux3k", name.clone(), &name, n, k);
                add("flux3k", format!("{theirs}.{i}.{other}"), &name, n, k);
                if p < 3 {
                    add("flux3k", format!("{blocks}.{i}.qkv"), &name, n, k);
                }
            }
        }
    }
    for (name, other, n, k) in [
        ("emb_in.image", "x_embedders.image", D, 128),
        ("txt_in", "context_embedder", D, 20480),
        ("time_in.in_layer", "timestep_embedder.linear_1", D, 256),
        ("time_in.out_layer", "timestep_embedder.linear_2", D, D),
        ("ref_time_in.in_layer", "target_timestep_embedder.linear_1", D, 256),
        ("ref_time_in.out_layer", "target_timestep_embedder.linear_2", D, D),
        ("early_stream_modulations.image.lin", "early_stream_modulations.image.linear", 3 * D, D),
        ("early_stream_modulations.txt.lin", "early_stream_modulations.txt.linear", 3 * D, D),
        ("single_stream_modulations.image.lin", "single_stream_modulations.image.linear", 3 * D, D),
        ("single_stream_modulations.txt.lin", "single_stream_modulations.txt.linear", 3 * D, D),
        ("final_layer.image.linear", "proj_out", 128, D),
    ] {
        add("flux3k", name.into(), name, n, k);
        add("flux3k", other.into(), name, n, k);
    }
    add("flux3k", "final_layer.image.adaLN_modulation.1".into(), "final_layer.image.adaLN_modulation.1", 2 * D, D);

    const F: u64 = 8192;
    for i in 0..42 {
        for (p, (part, n, k)) in [("q", D, D), ("k", D, D), ("v", D, D), ("o", D, D), ("ffn_up_gate", 2 * F, D), ("ffn_down", D, F)].into_iter().enumerate() {
            let name = format!("layers.{i}.proj.{part}");
            add("moss", name.clone(), &name, n, k);
            if p < 3 {
                add("moss", format!("layers.{i}.proj.qkv"), &name, n, k);
            }
        }
    }
    for i in 0..2 {
        for (part, n, k) in [("qkv", 3 * D, D), ("proj", D, D), ("ffn_gate", F, D), ("ffn_up", F, D), ("ffn_down", D, F)] {
            let name = format!("text_embedder.blocks.{i}.{part}");
            add("moss", name.clone(), &name, n, k);
        }
    }
    for (name, n, k) in [
        ("video_embedder", D, 128),
        ("text_embedder.proj", D, 4096),
        ("time_embedding.0", D, 256),
        ("time_embedding.2", D, D),
        ("shared_block_modulation", 6 * D, D),
        ("video_head_modulation", 2 * D, D),
        ("final_linear_video", 128, D),
    ] {
        add("moss", name.into(), name, n, k);
    }
    map
});

// the parts a LoRA file's tensors are, by the ends of their names
const ENDS: [(&str, usize); 9] = [
    (".lora_A.weight", 0),
    (".lora_A.default.weight", 0),
    (".lora_down.weight", 0),
    (".lora.down.weight", 0),
    (".lora_B.weight", 1),
    (".lora_B.default.weight", 1),
    (".lora_up.weight", 1),
    (".lora.up.weight", 1),
    (".alpha", 2),
];

// a module's name in a file, as MATRICES has it
fn module(name: &str) -> String {
    let mut name = name;
    for prefix in ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "lora_unet_", "lora_transformer_"] {
        name = name.strip_prefix(prefix).unwrap_or(name);
    }
    name.replace('.', "_")
}

// a tensor of a file: its type, shape and place, if the place is in the file and holds it
fn tensor(t: &Value, base: u64, len: u64) -> Option<(&'static str, Vec<u64>, u64)> {
    let (dtype, size) = match t["dtype"].as_str()? {
        "F32" => ("f32", 4),
        "F16" => ("f16", 2),
        "BF16" => ("bf16", 2),
        _ => return None,
    };
    let shape = t["shape"].as_array()?.iter().map(Value::as_u64).collect::<Option<Vec<_>>>()?;
    let (from, to) = (t["data_offsets"][0].as_u64()?, t["data_offsets"][1].as_u64()?);
    let bytes = shape.iter().try_fold(size, |n: u64, d| n.checked_mul(*d))?;
    (to.checked_sub(from)? == bytes && base.checked_add(to)? <= len).then_some((dtype, shape, base + from))
}

fn scalar(file: &mut File, (dtype, shape, at): &(&'static str, Vec<u64>, u64)) -> Option<f64> {
    let (mut b, bf16) = ([0u8; 4], *dtype == "bf16"); // a bf16 is an f32's upper half
    if *dtype == "f16" || shape.iter().product::<u64>() != 1 {
        return None;
    }
    file.seek(SeekFrom::Start(*at)).ok()?;
    file.read_exact(&mut b[if bf16 { 2 } else { 0 }..]).ok()?;
    Some(f32::from_le_bytes(b) as f64).filter(|x| x.is_finite())
}

// what a file has for the model, from its header. None: it is no LoRA
fn inspect(path: &Path) -> Result<Option<Lora>> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut size = [0u8; 8];
    file.read_exact(&mut size)?;
    let size = u64::from_le_bytes(size);
    ensure!(size <= 64 << 20 && size + 8 <= len, "no safetensors file");
    let mut text = vec![0; size as usize];
    file.read_exact(&mut text)?;
    let header: Map<String, Value> = serde_json::from_slice(&text).context("no safetensors file")?;
    let tensor = |t: Option<&Value>| tensor(t?, 8 + size, len);

    let mut modules: BTreeMap<&str, [Option<&Value>; 3]> = BTreeMap::new();
    let mut other = false; // of a kind that is not A, B and a scale
    for (key, t) in &header {
        if let Some((name, part)) = ENDS.iter().find_map(|(end, part)| Some((key.strip_suffix(end)?, *part))) {
            modules.entry(name).or_default()[part] = Some(t);
        } else {
            other |= ["lokr_", "hada_", "dora_scale", "lora_mid", "lora_magnitude_vector"].iter().any(|k| key.contains(k));
        }
    }
    modules.retain(|_, [a, b, _]| a.is_some() || b.is_some());
    let no = |why: &str| Ok(Some(Lora { why: why.into(), ..Default::default() }));
    if other {
        return no("A LoKr, LoHa or DoRA: only plain LoRAs run here.");
    }
    if modules.is_empty() {
        return Ok(None);
    }

    let (mut pairs, mut model) = (Vec::new(), "");
    for (name, [a, b, alpha]) in modules {
        let Some(targets) = MATRICES.get(&module(name)) else {
            continue; // the editing blocks', which see input pictures, or the text encoder's
        };
        let (Some(a), Some(b)) = (tensor(a), tensor(b)) else {
            return no("Its weights are incomplete, or of a type that does not run here.");
        };
        let (rank, n, k) = (a.1.first().copied().unwrap_or(0), targets[0].2, targets[0].3);
        if a.1 != [rank, k] || b.1 != [n * targets.len() as u64, rank] || !(1..=1024).contains(&rank) {
            return no("Made for another model.");
        }
        let scale = match alpha {
            Some(_) => tensor(alpha).and_then(|t| scalar(&mut file, &t)).context("its alpha cannot be read")? / rank as f64,
            None => 1.,
        };
        let size = if b.0 == "f32" { 4 } else { 2 };
        model = targets[0].0;
        for (i, (_, matrix, n, k)) in targets.iter().enumerate() {
            let b = (b.0, b.2 + i as u64 * n * rank * size);
            pairs.push(Pair { matrix: matrix.clone(), k: *k, n: *n, rank, scale, a: (a.0, a.2), b });
        }
    }
    if pairs.is_empty() {
        return no("Made for another model.");
    }
    let (steps, title) = distilled(path, len, model).map_or((0, ""), |d| (d.steps, d.title));
    Ok(Some(Lora { pairs, model, why: String::new(), steps, title }))
}

// a LoRA file here: its path in the models folder (with /), and what it has
struct Local {
    file: String,
    path: PathBuf,
    size: u64,
    lora: Arc<Lora>,
}

impl Local {
    fn info(&self) -> PathBuf {
        self.path.with_extension("civitai.info")
    }

    fn name(&self) -> String {
        self.path.file_stem().unwrap_or_default().to_string_lossy().into_owned()
    }
}

// those in the models folder itself and anywhere in its loras folder
fn scan() -> Vec<Local> {
    type Read = (SystemTime, u64, Option<Arc<Lora>>);
    static SEEN: Mutex<BTreeMap<PathBuf, Read>> = Mutex::new(BTreeMap::new()); // headers read, by path
    let top = crate::paths::models();
    let mut folders = vec![(top.clone(), 0), (top.join("loras"), 1)];
    let (mut found, mut seen) = (Vec::new(), SEEN.lock().unwrap());
    while let Some((folder, depth)) = folders.pop() {
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            if meta.is_dir() && (1..5).contains(&depth) {
                folders.push((path.clone(), depth + 1));
            }
            // the engine's list has a path a line, in UTF-8
            let file = path.strip_prefix(&top).ok().and_then(Path::to_str).filter(|f| !f.contains(char::is_control));
            let (Some(file), true) = (file, meta.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))) else {
                continue;
            };
            let (time, size) = (meta.modified().unwrap_or(SystemTime::UNIX_EPOCH), meta.len());
            let read = seen.get(&path).filter(|r| (r.0, r.1) == (time, size)).map(|r| r.2.clone());
            let lora = read.unwrap_or_else(|| {
                let lora = inspect(&path).unwrap_or_else(|e| Some(Lora { why: format!("Cannot be read: {e:#}."), ..Default::default() }));
                let lora = lora.map(Arc::new);
                seen.insert(path.clone(), (time, size, lora.clone()));
                lora
            });
            if let Some(lora) = lora {
                found.push(Local { file: file.replace('\\', "/"), path, size, lora });
            }
        }
    }
    found.sort_by_key(|l| l.name().to_lowercase());
    found
}

// ---- the set in force

// what is chosen for a file: in force or not, and its strength (None: the one to start with)
fn choice(file: &str) -> (bool, Option<f64>) {
    let c = crate::paths::setting("loras").map(|v| v[file].clone()).unwrap_or_default();
    (c["on"] == true, c["strength"].as_f64())
}

fn choose(file: &str, on: bool, strength: Option<f64>) -> std::io::Result<()> {
    let mut all = crate::paths::setting("loras").and_then(|v| v.as_object().cloned()).unwrap_or_default();
    all.remove(file);
    if on || strength.is_some() {
        all.insert(file.into(), json!({"on":on, "strength":strength}));
    }
    crate::paths::set("loras", if all.is_empty() { Value::Null } else { all.into() })
}

// what Civitai said of a file
fn info(l: &Local) -> Option<Value> {
    serde_json::from_slice::<Value>(&std::fs::read(l.info()).ok()?).ok().filter(Value::is_object)
}

fn usual(info: &Option<Value>) -> f64 {
    let base = info.as_ref().and_then(|i| i["baseModel"].as_str());
    KINDS.iter().flat_map(|k| k.2).find(|(name, _)| Some(*name) == base).map_or(1., |(_, strength)| *strength)
}

// why a file cannot be used with the image model (empty: it can)
fn why(l: &Local) -> String {
    match KINDS.iter().find(|k| k.0 == l.lora.model) {
        Some(k) if l.lora.why.is_empty() && k.0 != image() => format!("Made for {}.", k.1),
        _ => l.lora.why.clone(),
    }
}

// the engine's list of those for its image model (rt/lora.h)
fn list(locals: &[Local]) -> String {
    let mut text = String::new();
    for l in locals.iter().filter(|l| why(l).is_empty()) {
        let (on, strength) = choice(&l.file);
        let strength = strength.unwrap_or_else(|| usual(&info(l)));
        if !on || strength == 0. {
            continue;
        }
        let _ = writeln!(text, "lora {strength} {}", l.path.to_string_lossy());
        if l.lora.steps > 0 {
            let _ = writeln!(text, "steps {}", l.lora.steps);
        }
        for p in &l.lora.pairs {
            let _ = writeln!(text, "m {} {} {} {} {} {} {} {} {}", p.matrix, p.k, p.n, p.rank, p.scale, p.a.0, p.a.1, p.b.0, p.b.1);
        }
    }
    text
}

// the steps of the image model's distillation LoRA in force, if one is: a picture's without guidance
pub fn steps() -> Option<u32> {
    let list = list(&scan());
    list.lines().find_map(|l| l.strip_prefix("steps ")?.parse().ok())
}

// at the app's start: no LoRA in force, unless it loads the last models again; a distillation LoRA stays as it was
pub fn start() {
    let all = crate::paths::setting("loras").and_then(|v| v.as_object().cloned()).unwrap_or_default();
    let kept: HashSet<String> = scan().into_iter().filter(|l| l.lora.steps > 0).map(|l| l.file).collect();
    for (file, c) in all.iter().filter(|(file, _)| crate::paths::setting("auto_load") != Some(true.into()) && !kept.contains(*file)) {
        let _ = choose(file, false, c["strength"].as_f64());
    }
}

// the list as a file, for an engine about to start with this image model
pub fn file(image: &str) -> PathBuf {
    *IMAGE.lock().unwrap() = image.into();
    let path = crate::paths::log("loras.txt");
    let _ = std::fs::write(&path, list(&scan()));
    path
}

// the list to the engine, which loads what changed before its next image
pub fn send(backend: &Backend) {
    if let Ok((session, _)) = backend.up()
        && session.image.is_some()
    {
        let _ = session.memory.send(ipc::LORAS, list(&scan()).as_bytes());
    }
}

// ---- Civitai

fn key() -> Option<String> {
    crate::paths::setting("civitai_key").and_then(|v| v.as_str().map(str::to_owned))
}

fn client() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder().user_agent(AGENT).connect_timeout(Duration::from_secs(10)).timeout(Duration::from_secs(40)).build()
}

async fn api(path: &str, query: &[(&str, &str)]) -> Result<Value> {
    let url = reqwest::Url::parse_with_params(&format!("{CIVITAI}/api/v1/{path}"), query)?;
    let r = client()?.get(url).send().await.map_err(|e| e.without_url()).context("Civitai does not answer")?;
    ensure!(r.status().is_success(), "Civitai answered {}", r.status());
    serde_json::from_str(&r.text().await?).context("Civitai's answer makes no sense")
}

// the LoRA of a version's files
fn weights(version: &Value) -> Option<&Value> {
    let files: Vec<_> = version["files"]
        .as_array()?
        .iter()
        .filter(|f| f["name"].as_str().is_some_and(|n| n.to_lowercase().ends_with(".safetensors")))
        .filter(|f| f["virusScanResult"] != "Danger" && f["pickleScanResult"] != "Danger")
        .collect();
    files.iter().find(|f| f["primary"] == true).or(files.iter().find(|f| f["type"] == "Model")).copied()
}

fn bytes(file: &Value) -> u64 {
    (file["sizeKB"].as_f64().unwrap_or(0.) * 1024.).round() as u64
}

// what the page shows of a version: its pictures from Civitai's server, the tame ones unless nsfw
fn version(v: &Value, nsfw: bool) -> Value {
    let pictures: Vec<_> = v["images"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| nsfw || i["nsfwLevel"] == 1)
        .filter_map(|i| i["url"].as_str().filter(|u| u.starts_with(PICTURES)))
        .take(8)
        .map(|u| u.replace("/original=true/", "/width=450,anim=false/"))
        .collect();
    json!({"id":v["id"], "name":v["name"], "base":v["baseModel"], "words":v["trainedWords"], "about":v["description"],
        "size":weights(v).map(bytes), "downloads":v["stats"]["downloadCount"], "pictures":pictures})
}

// and of its model: downloads, of these versions together
fn model(m: &Value, versions: Vec<Value>) -> Value {
    let creator = m["creator"]["username"].as_str();
    let downloads: u64 = versions.iter().filter_map(|v| v["downloads"].as_u64()).sum();
    json!({"id":m["id"], "name":m["name"], "creator":creator, "tags":m["tags"], "nsfw":m["nsfw"], "about":m["description"],
        "downloads":downloads, "pictures":pictures(&versions), "versions":versions})
}

fn pictures(versions: &[Value]) -> Vec<Value> {
    versions.iter().flat_map(|v| v["pictures"].as_array().cloned().unwrap_or_default()).take(8).collect()
}

// a text's words, without the tags of HTML
fn words(text: &str) -> Vec<String> {
    let mut tag = false;
    let text: String = text
        .chars()
        .map(|c| {
            tag = c == '<' || tag && c != '>';
            if tag || c == '>' { ' ' } else { c }
        })
        .collect();
    text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_owned).collect()
}

// how well a model fits the words of a query: 0, a word of its name, creator, tags or trigger words starts with each;
// 1, its description has the others; None, it does not
fn fit(m: &Value, query: &[String]) -> Option<u8> {
    let all = |v: &Value| v.as_array().into_iter().flatten().filter_map(Value::as_str).collect::<Vec<_>>().join(" ");
    let versions = m["modelVersions"].as_array().into_iter().flatten();
    let triggers: Vec<_> = versions.map(|v| all(&v["trainedWords"])).collect();
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let names = words(&[text(&m["name"]), text(&m["creator"]["username"]), all(&m["tags"]), triggers.join(" ")].join(" "));
    let about = words(&text(&m["description"]));
    // (languages written without spaces: anywhere in one)
    let has = |list: &[String], w: &String| list.iter().any(|t| t.starts_with(w.as_str()) || !w.is_ascii() && t.contains(w.as_str()));
    let named = query.iter().all(|w| has(&names, w));
    query.iter().all(|w| has(&names, w) || has(&about, w)).then_some(!named as u8)
}

// what is listed at all: without nsfw nothing marked so or with a crude name, with it nothing of real people or minors
fn listed(m: &Value, nsfw: bool) -> bool {
    let crude = || words(m["name"].as_str().unwrap_or_default()).iter().any(|w| CRUDE.split(' ').any(|c| c == w));
    if nsfw { m["poi"] != true && m["minor"] != true } else { m["nsfw"] != true && !crude() }
}

// A page of the LoRAs for the model and where the next one starts: the most downloaded first (Civitai's own order counts a
// LoRA's versions for other models too), those with the words in their descriptions only last. Civitai's search looks at names
// only, so a page of all of them is searched here as well
pub async fn search(query: &str, nsfw: bool, cursor: &str) -> Result<Value> {
    let query = query.trim();
    let sought = words(query);
    let flag = nsfw.to_string();
    let page = |more: Vec<(&'static str, String)>| {
        let mut q = vec![("limit", "100"), ("types", "LORA"), ("sort", "Most Downloaded"), ("nsfw", &flag)];
        q.extend(bases().iter().map(|(name, _)| ("baseModels", *name)));
        let q: Vec<_> = q.into_iter().map(|(k, v)| (k, v.to_owned())).chain(more).collect();
        async move { api("models", &q.iter().map(|(k, v)| (*k, v.as_str())).collect::<Vec<_>>()).await }
    };
    let next = if cursor.is_empty() { vec![] } else { vec![("cursor", cursor.to_owned())] };
    let (named, all) = if query.is_empty() || !cursor.is_empty() {
        (Value::Null, page(next).await?)
    } else {
        tokio::try_join!(page(vec![("query", query.to_owned())]), page(next))?
    };
    let of = |v: &Value| v["items"].as_array().cloned().unwrap_or_default();
    let mut seen = HashSet::new();
    let mut found: Vec<(u8, Value)> = of(&named)
        .into_iter()
        .map(|m| (0, m))
        .chain(of(&all).into_iter().filter_map(|m| Some((fit(&m, &sought)?, m))))
        .filter(|(_, m)| listed(m, nsfw) && seen.insert(m["id"].as_u64()))
        .filter_map(|(fit, m)| {
            let versions = m["modelVersions"].as_array().into_iter().flatten();
            let fits = |v: &&Value| bases().iter().any(|(name, _)| v["baseModel"] == *name) && weights(v).is_some();
            let versions: Vec<_> = versions.filter(fits).map(|v| version(v, nsfw)).collect();
            (!versions.is_empty()).then(|| (fit, model(&m, versions)))
        })
        .collect();
    found.sort_by_key(|(fit, m)| (*fit, Reverse(m["downloads"].as_u64())));

    // none to show: its versions for other models may have some
    let bare = found.iter_mut().map(|(_, m)| m).filter(|m| m["pictures"] == json!([]));
    join_all(bare.map(|m| async move {
        if let Ok(all) = api(&format!("models/{}", m["id"]), &[]).await {
            let versions: Vec<_> = all["modelVersions"].as_array().into_iter().flatten().map(|v| version(v, nsfw)).collect();
            m["pictures"] = json!(pictures(&versions));
        }
    }))
    .await;
    Ok(json!({"items":found.into_iter().map(|(_, m)| m).collect::<Vec<_>>(), "next":all["metadata"]["nextCursor"]}))
}

// a version as its file's .civitai.info has it, with what its model's page says
async fn details(id: u64, version: u64) -> Result<Value> {
    let m = api(&format!("models/{id}"), &[]).await?;
    let v = m["modelVersions"].as_array().into_iter().flatten().find(|v| v["id"] == version);
    let mut v = v.cloned().context("Civitai no longer has this version")?;
    for i in v["images"].as_array_mut().into_iter().flatten().filter_map(Value::as_object_mut) {
        i.remove("meta");
    }
    v["modelId"] = json!(id);
    v["model"] = json!({});
    for k in ["name", "type", "nsfw", "poi", "minor", "description", "tags", "creator"] {
        v["model"][k] = m[k].clone();
    }
    Ok(v)
}

// a file name of ours from theirs
fn plain(name: &str) -> String {
    let name: String = name.chars().map(|c| if c.is_control() || r#"\/:*?"<>|"#.contains(c) { '_' } else { c }).collect();
    let stem = name.len().checked_sub(".safetensors".len()).and_then(|n| name.get(..n)).unwrap_or("").trim_matches(['.', ' ']);
    let stem: String = stem.chars().take(120).collect();
    format!("{}.safetensors", if stem.is_empty() { "LoRA" } else { &stem })
}

pub async fn download(downloads: &Arc<Downloads>, id: u64, version: u64) -> Result<()> {
    let info = details(id, version).await?;
    let file = weights(&info).context("It has no safetensors file")?;
    let sha256 = file["hashes"]["SHA256"].as_str().context("Civitai has no checksum of it")?.to_lowercase();
    let url = file["downloadUrl"].as_str().unwrap_or_default().to_owned();
    ensure!(url.starts_with(&format!("{CIVITAI}/")), "Civitai has it elsewhere");

    // some creators ask for an account: told here, before the download
    let auth = key().map(|k| format!("Bearer {k}"));
    let mut first = client()?.get(&url).header("Range", "bytes=0-0");
    if let Some(auth) = &auth {
        first = first.header("Authorization", auth);
    }
    let r = first.send().await.map_err(|e| e.without_url()).context("Civitai does not answer")?;
    if matches!(r.status().as_u16(), 401 | 403) || r.url().path().starts_with("/login") {
        bail!(match auth {
            None => "Its creator lets only Civitai's members download it: save an API key of your account above.",
            Some(_) => "Civitai refused your API key for it: the key is wrong, or this LoRA needs more than an account.",
        });
    }
    ensure!(r.status().is_success(), "Civitai answered {}", r.status());

    let dir = crate::paths::models().join("loras");
    std::fs::create_dir_all(&dir)?;
    let mut name = plain(file["name"].as_str().unwrap_or_default());
    let beside = |name: &str| dir.join(name).with_extension("civitai.info");
    let own = std::fs::read(beside(&name)).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).is_some_and(|i| i["id"] == version);
    if dir.join(&name).exists() && !own {
        name = name.replace(".safetensors", &format!("-{version}.safetensors"));
    }
    let entry = Entry { key: version.to_string(), file: name.clone(), url, size: bytes(file), sha256, core: 0, source: String::new(), release: String::new() };
    downloads.file(entry, dir.clone(), Site { agent: AGENT, auth })?;
    std::fs::write(beside(&name), serde_json::to_vec(&info)?)?;
    Ok(())
}

// a package of an image model starts to download: the first time, its distillation LoRA comes too (from the Hub), in force
pub async fn with_package(downloads: &Arc<Downloads>, key: &str) -> Result<()> {
    let Some(d) = DISTILLED.iter().find(|d| key.strip_prefix(d.model).is_some_and(|q| q.starts_with('-'))) else {
        return Ok(());
    };
    let mut done = crate::paths::setting("distilled").and_then(|v| v.as_array().cloned()).unwrap_or_default();
    if done.contains(&json!(d.model)) {
        return Ok(());
    }
    if !scan().iter().any(|l| l.lora.model == d.model && l.lora.steps > 0) {
        let dir = crate::paths::models().join("loras");
        let (key, file) = (d.civitai.1.to_string(), d.file.to_owned());
        let entry = Entry { key, file, url: d.url.into(), size: d.size, sha256: d.sha256.into(), core: 0, source: String::new(), release: String::new() };
        downloads.file(entry, dir.clone(), Site { agent: "flashbang", auth: None })?;
        choose(&format!("loras/{}", d.file), true, None)?;
        if let Ok(info) = details(d.civitai.0, d.civitai.1).await {
            let _ = std::fs::write(dir.join(d.file).with_extension("civitai.info"), serde_json::to_vec(&info)?);
        }
    }
    done.push(json!(d.model));
    Ok(crate::paths::set("distilled", done.into())?)
}

// what Civitai knows of a file that came another way, by its checksum
pub async fn look_up(file: &str) -> Result<()> {
    let l = scan().into_iter().find(|l| l.file == file).context("No such LoRA")?;
    let path = l.path.clone();
    let sum = tokio::task::spawn_blocking(move || -> std::io::Result<String> {
        let mut h = Sha256::new();
        std::io::copy(&mut File::open(path)?, &mut h)?;
        Ok(format!("{:x}", h.finalize()))
    });
    let v = api(&format!("model-versions/by-hash/{}", sum.await??), &[]).await.context("Civitai does not know this file")?;
    let (id, version) = v["modelId"].as_u64().zip(v["id"].as_u64()).context("Civitai does not know this file")?;
    std::fs::write(l.info(), serde_json::to_vec(&details(id, version).await?)?)?;
    Ok(())
}

// ---- the Diffusion page

pub fn set_key(text: &str) -> Result<()> {
    let text = text.trim();
    ensure!(text.len() <= 200 && text.chars().all(|c| c.is_ascii_graphic()), "That is no API key");
    Ok(crate::paths::set("civitai_key", if text.is_empty() { Value::Null } else { json!(text) })?)
}

// a file into the set or out of it, and its strength (null: the one to start with)
pub fn set(file: &str, on: Option<bool>, strength: Option<&Value>) -> Result<()> {
    ensure!(scan().iter().any(|l| l.file == file), "No such LoRA");
    let was = choice(file);
    let strength = match strength {
        None => was.1,
        Some(Value::Null) => None,
        Some(v) => Some(v.as_f64().filter(|s| s.abs() <= 10.).context("Expected a strength from -10 to 10")?),
    };
    Ok(choose(file, on.unwrap_or(was.0), strength)?)
}

pub async fn delete(file: &str) -> Result<()> {
    let l = scan().into_iter().find(|l| l.file == file).context("No such LoRA")?;
    let (mut gone, mut tries) = (std::fs::remove_file(&l.path), 0);
    while gone.is_err() && tries < 30 { // Windows refuses while the engine reads it
        tokio::time::sleep(Duration::from_millis(100)).await;
        (gone, tries) = (std::fs::remove_file(&l.path), tries + 1);
    }
    gone?;
    let _ = std::fs::remove_file(l.info());
    Ok(choose(file, false, None)?)
}

// the files here with the image model each is for and what is chosen, the engine's word on the set (its last F_LORAS frame), and the downloads
pub fn status(downloads: &Downloads, engine: Option<Value>) -> Value {
    let locals = scan();
    let files: Vec<_> = locals
        .iter()
        .map(|l| {
            let ((on, strength), info) = (choice(&l.file), info(l));
            let known = info.as_ref().map(|i| json!({"id":i["modelId"], "version":i["id"], "name":i["model"]["name"], "label":i["name"],
                "words":i["trainedWords"], "tags":i["model"]["tags"]}));
            let (usual, why) = (usual(&info), why(l));
            json!({"file":l.file, "name":l.name(), "model":l.lora.model, "size":l.size, "on":on && why.is_empty(), "why":why,
                "strength":strength.unwrap_or(usual), "usual":usual, "steps":l.lora.steps, "title":l.lora.title, "info":known})
        })
        .collect();
    json!({"dir":crate::paths::models().join("loras"), "key":key().is_some(), "files":files, "engine":engine, "downloads":downloads.all()})
}

// all that Civitai said of a file here
pub fn known(file: &str, nsfw: bool) -> Result<Value> {
    let l = scan().into_iter().find(|l| l.file == file).context("No such LoRA")?;
    let i = info(&l).context("Nothing is known of this file")?;
    let mut m = i["model"].clone();
    m["id"] = i["modelId"].clone();
    Ok(model(&m, vec![version(&i, nsfw)]))
}

#[cfg(test)]
mod tests {
    use super::*;

    // a safetensors file of zeros (an alpha: 8) with these tensors, inspected
    fn file(tensors: &[(&str, &str, &[u64])]) -> Result<Option<Lora>> {
        let (mut header, mut data) = (json!({"__metadata__":{"format":"pt"}}), Vec::new());
        for (name, dtype, shape) in tensors {
            let from = data.len();
            if name.ends_with(".alpha") {
                data.extend(8f32.to_le_bytes());
            } else {
                data.resize(from + shape.iter().product::<u64>() as usize * if *dtype == "F32" { 4 } else { 2 }, 0);
            }
            header[*name] = json!({"dtype":dtype, "shape":shape, "data_offsets":[from, data.len()]});
        }
        let header = header.to_string();
        let path = std::env::temp_dir().join(format!("flashbang-{}.safetensors", uuid::Uuid::new_v4()));
        std::fs::write(&path, [&(header.len() as u64).to_le_bytes(), header.as_bytes(), &data].concat())?;
        let lora = inspect(&path);
        std::fs::remove_file(path)?;
        lora
    }

    fn matrices(tensors: &[(&str, &str, &[u64])]) -> Vec<String> {
        file(tensors).unwrap().unwrap().pairs.into_iter().map(|p| p.matrix).collect()
    }

    #[test]
    fn names_of_every_kind() {
        for (a, b) in [
            ("diffusion_model.single_blocks.3.mlp_in.lora_A.weight", "diffusion_model.single_blocks.3.mlp_in.lora_B.weight"),
            ("transformer.single_transformer_blocks.3.ff.linear_in.lora_A.weight", "transformer.single_transformer_blocks.3.ff.linear_in.lora_B.weight"),
            ("base_model.model.single_blocks.3.mlp_in.lora_A.default.weight", "base_model.model.single_blocks.3.mlp_in.lora_B.default.weight"),
            ("lora_unet_single_blocks_3_mlp_in.lora_down.weight", "lora_unet_single_blocks_3_mlp_in.lora_up.weight"),
        ] {
            assert_eq!(matrices(&[(a, "BF16", &[4, 3072]), (b, "BF16", &[18432, 4])]), ["single_blocks.3.mlp_in"], "{a}");
        }
        let to_q = [
            ("transformer.mode_blocks.image.1.attn.to_q.lora_A.weight", "F16", [2, 3072].as_slice()),
            ("transformer.mode_blocks.image.1.attn.to_q.lora_B.weight", "F16", &[3072, 2]),
        ];
        assert_eq!(matrices(&to_q), ["content_mode_blocks.image.1.q_proj"]);
        let up = [
            ("diffusion_model.layers.7.proj.ffn_up_gate.lora_A.weight", "BF16", [4, 3072].as_slice()),
            ("diffusion_model.layers.7.proj.ffn_up_gate.lora_B.weight", "BF16", &[16384, 4]),
        ];
        assert_eq!(matrices(&up), ["layers.7.proj.ffn_up_gate"]);
        assert_eq!(file(&up).unwrap().unwrap().model, "moss");
    }

    #[test]
    fn scales_and_places() {
        let lora = file(&[
            ("diffusion_model.txt_mode_blocks.0.qkv.lora_down.weight", "F32", &[16, 3072]),
            ("diffusion_model.txt_mode_blocks.0.qkv.lora_up.weight", "F32", &[9216, 16]),
            ("diffusion_model.txt_mode_blocks.0.qkv.alpha", "F32", &[]),
            ("diffusion_model.content_mode_blocks.image_cond.0.q_proj.lora_down.weight", "F32", &[16, 3072]),
            ("diffusion_model.content_mode_blocks.image_cond.0.q_proj.lora_up.weight", "F32", &[3072, 16]),
        ]);
        let pairs = lora.unwrap().unwrap().pairs;
        let base = pairs[0].a.1;
        for (i, name) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
            let at = base + 16 * 3072 * 4 + i as u64 * 3072 * 16 * 4;
            let want = Pair { matrix: format!("txt_mode_blocks.0.{name}"), k: 3072, n: 3072, rank: 16, scale: 0.5, a: ("f32", base), b: ("f32", at) };
            assert_eq!(pairs[i], want);
        }
        assert_eq!(pairs.len(), 3);
    }

    #[test]
    fn files_that_do_not_fit() {
        let why = |tensors: &[(&str, &str, &[u64])]| file(tensors).unwrap().map(|l| l.why);
        assert_eq!(why(&[("decoder.conv_in.weight", "F32", &[4, 4])]), None);
        let wide = [("x.single_blocks.0.q_proj.lora_A.weight", "F16", [4, 4096].as_slice()), ("x.single_blocks.0.q_proj.lora_B.weight", "F16", &[4096, 4])];
        assert_eq!(why(&wide).unwrap(), "Made for another model.");
        let wide = wide.map(|(name, t, shape)| (name.strip_prefix("x.").unwrap(), t, shape));
        assert_eq!(why(&wide).unwrap(), "Made for another model.");
        assert!(why(&wide[..1]).unwrap().contains("incomplete"));
        assert!(why(&[wide[0], wide[1], ("single_blocks.0.q_proj.dora_scale", "F16", &[4])]).unwrap().contains("DoRA"));
        assert!(why(&[("single_blocks.0.q_proj.lokr_w1", "F16", &[4, 4])]).unwrap().contains("LoKr"));

        let path = std::env::temp_dir().join(format!("flashbang-{}.safetensors", uuid::Uuid::new_v4()));
        for bytes in [&b""[..], b"0123", &u64::MAX.to_le_bytes(), &[2, 0, 0, 0, 0, 0, 0, 0, b'[', b']']] {
            std::fs::write(&path, bytes).unwrap();
            assert!(inspect(&path).is_err());
        }
        std::fs::remove_file(path).unwrap();
        let t = |to: u64, shape: Value| tensor(&json!({"dtype":"F32", "shape":shape, "data_offsets":[0, to]}), 8, 24).is_some();
        assert!(t(16, json!([2, 2])) && !t(8, json!([2, 2])) && !t(24, json!([2, 3])) && !t(0, json!([1u64 << 32, 1u64 << 32])));
    }

    #[test]
    fn what_civitai_has() {
        let file = |name: &str, kind: &str| json!({"name":name, "type":kind, "sizeKB":0.5});
        let v = json!({"files":[file("notes.json", "Config"), file("a.safetensors", "Model")], "images":[
            {"url":"https://image.civitai.com/x/original=true/1.jpeg", "nsfwLevel":1}, {"url":"https://image.civitai.com/x/original=true/2.jpeg", "nsfwLevel":8},
            {"url":"https://elsewhere.example/3.jpeg", "nsfwLevel":1}]});
        assert_eq!(weights(&v).unwrap()["name"], "a.safetensors");
        assert_eq!(version(&v, false)["pictures"], json!(["https://image.civitai.com/x/width=450,anim=false/1.jpeg"]));
        assert_eq!(version(&v, true)["pictures"].as_array().unwrap().len(), 2);
        assert_eq!(version(&v, true)["size"], 512);

        let m = json!({"name":"Old Paper", "tags":["Style"], "description":"<p class='photo'>Sepia location</p>", "modelVersions":[{"trainedWords":["inkcat"]}]});
        let has = |q: &str| fit(&m, &words(q));
        assert_eq!([has(""), has("paper style"), has("ink, Pap"), has("sepia paper")], [Some(0), Some(0), Some(0), Some(1)]);
        assert_eq!([has("paper photo"), has("cat")], [None, None]);
        let marked = |k: &str| json!({k:true});
        assert!(listed(&m, false) && listed(&m, true) && !listed(&marked("nsfw"), false) && listed(&marked("nsfw"), true));
        assert!(!listed(&marked("minor"), true) && !listed(&marked("poi"), true));
        let named = |name: &str, nsfw| listed(&json!({"name":name}), nsfw);
        assert!(!named("Piss Filter Remover", false) && named("Piss Filter Remover", true) && named("Cocktail Classics", false));

        let versions = [json!({"downloads":3, "pictures":[]}), json!({"downloads":4, "pictures":["a"]})];
        let m = model(&m, versions.to_vec());
        assert_eq!((&m["downloads"], &m["pictures"]), (&json!(7), &json!(["a"])));
    }

    #[test]
    fn file_names() {
        assert_eq!(plain("Old Paper v1.safetensors"), "Old Paper v1.safetensors");
        assert_eq!(plain("../..\\a:b\n.safetensors"), "_.._a_b_.safetensors");
        assert_eq!(plain(".safetensors"), "LoRA.safetensors");
        assert_eq!(plain("x"), "LoRA.safetensors");
    }
}
