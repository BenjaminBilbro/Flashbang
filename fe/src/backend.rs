use crate::{
    api::{ApiError, Result, Sampling},
    ipc::{self, Record, SharedMemory},
    tokenizer::Tokens,
    vision::Picture,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ExtendedColorType, ImageBuffer, Rgb, codecs::jpeg::JpegEncoder, imageops};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

#[derive(Debug)]
pub enum Token {
    Id(u32),
    Done(u32),
    Failed(String),
}

// how an image request goes: a step done, its unfinished picture, its picture (RGB bytes)
#[derive(Debug)]
pub enum Shot {
    Step(u32),
    Preview(Vec<u8>),
    Done(Vec<u8>),
    Failed(String),
}

pub struct Session {
    pub memory: SharedMemory,
    pub tokens: Arc<Tokens>, // the language model's (an image model alone: its own)
    pub model: String,       // the package's name (empty: no language model)
    pub id: String,          // its model's id (qfn)
    pub image: Option<(String, Arc<Tokens>)>, // the image model's package name and tokenizer
    pub sets: AtomicU64, // setting changes sent
    stopped: AtomicBool,
}

struct Canvas {
    sender: mpsc::UnboundedSender<Shot>,
    rgb: Vec<u8>, // the parts of a picture so far
    facts: Value, // what the dashboards know of it (ipc::DRAW), for one that connects later
}

struct Browser {
    sender: mpsc::Sender<Arc<Vec<u8>>>,
    bytes: Arc<AtomicUsize>,
}

#[derive(Default)]
struct Tail {
    ids: VecDeque<u32>,
    pieces: VecDeque<String>,
}

#[derive(Default)]
pub struct State {
    pub session: Option<Arc<Session>>,
    pub meta: Option<Value>,
    pub frames: BTreeMap<u16, Record>,
    pub engine: Value,
    pub seqs: BTreeMap<u32, Value>,
    pub waiting: BTreeMap<u32, Value>,
    tails: BTreeMap<u32, Tail>,
    fresh: BTreeMap<u32, Vec<String>>,
    ended: BTreeMap<u32, u32>,
    sent_waiting: Vec<Value>,
    requests: HashMap<u32, mpsc::UnboundedSender<Token>>,
    canvases: HashMap<u32, Canvas>,
    dream: Vec<u8>, // the parts so far of a frame of what the model has in mind
    browsers: HashMap<u32, Browser>,
    pub recording: Option<Recording>,
    pub missed: u64,
}

pub struct Recording {
    pub meta: Value,
    pub events: Vec<Vec<u8>>,
    pub steps: Vec<Value>,
}

pub struct Subscription {
    pub id: u32,
    pub replay: Vec<Vec<u8>>,
    pub receiver: mpsc::Receiver<Arc<Vec<u8>>>,
    pub bytes: Arc<AtomicUsize>,
}

pub struct Submit<'a> {
    pub ids: &'a [u32],
    pub maximum: usize,
    pub sampling: &'a Sampling,
    pub stops: &'a [u32],
    pub pictures: &'a [Picture],
    pub keep: &'a [u32],
    pub think: Option<&'a Think>,
}

// a reasoning budget: once `budget` tokens are generated without `end`, the engine forces `close` (api::reasoning_budget)
pub struct Think {
    pub budget: u32,
    pub end: u32,
    pub close: Vec<u32>,
}

impl State {
    // a part of a frame of what the language model has in mind (rt/dream.h; an answer about an image, state 5, its id the
    // sequence's): id, the tokens it had run, width, height and the picture, once it is whole
    fn dreamt(&mut self, body: &[u8]) -> Option<(u32, u32, u32, u32, Vec<u8>)> {
        let (head, part) = body.split_at_checked(32)?;
        let word = |i: usize| u32::from_le_bytes(head[4 * i..4 * i + 4].try_into().unwrap());
        if word(1) != 5 {
            return None;
        }
        if word(7) == 0 {
            self.dream.clear();
        }
        self.dream.extend_from_slice(part);
        (self.dream.len() == word(6) as usize).then(|| (word(0), word(2), word(4), word(5), std::mem::take(&mut self.dream)))
    }

    // a part of an answer about an image (rt/imager.h): id, state, steps done, steps, width, height, the picture's bytes,
    // the part's offset, then its bytes
    fn picture(&mut self, body: &[u8]) {
        let Some((head, part)) = body.split_at_checked(32) else {
            return;
        };
        let word = |i: usize| u32::from_le_bytes(head[4 * i..4 * i + 4].try_into().unwrap());
        let (id, total) = (word(0), word(6) as usize);
        let Some(canvas) = self.canvases.get_mut(&id) else {
            return;
        };
        canvas.rgb.extend_from_slice(part);
        if canvas.rgb.len() < total {
            return;
        }
        let rgb = std::mem::take(&mut canvas.rgb);
        let shot = match word(1) {
            0 => Shot::Step(word(2)),
            1 => Shot::Preview(rgb),
            2 => Shot::Done(rgb),
            3 => Shot::Failed("The image was cancelled".into()),
            _ => Shot::Failed("The engine refused the image request".into()),
        };
        let end = match shot {
            Shot::Done(_) => Some("done"),
            Shot::Failed(_) => Some("failed"),
            _ => None,
        };
        let _ = canvas.sender.send(shot);
        if let Some(end) = end {
            self.canvases.remove(&id);
            Backend::broadcast(self, &Record::json(ipc::DRAW, &json!({"id":id, "end":end})));
        } else {
            self.tell(id, "done", json!(word(2)));
        }
    }

    // a fact about an image in the making, to the dashboards
    fn tell(&mut self, id: u32, key: &str, value: Value) {
        if let Some(canvas) = self.canvases.get_mut(&id) {
            canvas.facts[key] = value.clone();
        }
        Backend::broadcast(self, &Record::json(ipc::DRAW, &json!({"id":id, key:value})));
    }

    // the images being made and waiting
    pub fn drawing(&self) -> usize {
        self.canvases.len()
    }
}

#[derive(Default)]
pub struct Backend {
    pub state: Mutex<State>,
    next_id: AtomicU32,
    next_browser: AtomicU32,
    pub stories: Mutex<Option<tokio::task::JoinHandle<()>>>, // Loop story, while it is on
}

impl Backend {
    pub fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }

    // the engine and its language model
    pub fn ready(&self) -> Result<(Arc<Session>, Value)> {
        let (session, meta) = self.up()?;
        if session.model.is_empty() {
            return Err(ApiError::unavailable("No language model is loaded"));
        }
        Ok((session, meta))
    }

    // the engine, whichever models it runs
    pub fn up(&self) -> Result<(Arc<Session>, Value)> {
        let state = self.lock();
        let session = state
            .session
            .as_ref()
            .filter(|s| s.memory.ready() && s.memory.fault() == 0);
        match (session, &state.meta) {
            (Some(s), Some(meta)) => Ok((s.clone(), meta.clone())),
            _ => Err(ApiError::unavailable("Backend is not ready")),
        }
    }

    pub fn attach(
        self: &Arc<Self>,
        memory: SharedMemory,
        tokens: Arc<Tokens>,
        model: String,
        id: String,
        image: Option<(String, Arc<Tokens>)>,
    ) -> Arc<Session> {
        let session = Arc::new(Session {
            memory,
            tokens,
            model,
            id,
            image,
            sets: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
        });
        self.lock().session = Some(session.clone());
        self.watch();
        let backend = self.clone();
        let reader_session = session.clone();
        std::thread::Builder::new()
            .name("shared-memory reader".into())
            .spawn(move || {
                let mut reader = ipc::Reader::default();
                let mut telemetry = Instant::now();
                while !reader_session.stopped.load(Ordering::Acquire) {
                    let memory = &reader_session.memory;
                    if memory.ready() {
                        let refresh = telemetry.elapsed() >= Duration::from_millis(20);
                        if refresh {
                            for record in reader.state(memory) {
                                backend.receive(&reader_session, record);
                            }
                            telemetry = Instant::now();
                        }
                        match reader.messages(memory, refresh) {
                            Ok(records) => {
                                for record in records {
                                    backend.receive(&reader_session, record);
                                }
                            }
                            Err(error) => {
                                backend.fail(&reader_session, &error.to_string());
                                break;
                            }
                        }
                        backend.lock().missed = reader.missed;
                    }
                    memory.wait();
                }
            })
            .expect("shared-memory reader thread");
        session
    }

    fn fail(&self, session: &Arc<Session>, message: &str) {
        let mut state = self.lock();
        if state
            .session
            .as_ref()
            .is_some_and(|s| Arc::ptr_eq(s, session))
        {
            for (_, sender) in state.requests.drain() {
                let _ = sender.send(Token::Failed(message.into()));
            }
            for (_, canvas) in state.canvases.drain() {
                let _ = canvas.sender.send(Shot::Failed(message.into()));
            }
            state.meta = None;
        }
    }

    pub fn detach(&self) {
        let mut state = self.lock();
        if let Some(session) = state.session.take() {
            session.stopped.store(true, Ordering::Release);
            session.memory.close();
        }
        for (_, sender) in state.requests.drain() {
            let _ = sender.send(Token::Failed(
                "Backend disconnected during generation".into(),
            ));
        }
        for (_, canvas) in state.canvases.drain() {
            let _ = canvas.sender.send(Shot::Failed("Backend disconnected during generation".into()));
        }
        state.meta = None;
        state.frames.retain(|kind, _| *kind == ipc::SYS);
        state.seqs.clear();
        state.waiting.clear();
        state.tails.clear();
        state.fresh.clear();
        state.ended.clear();
        state.sent_waiting.clear();
    }

    fn receive(&self, session: &Arc<Session>, record: Record) {
        let mut state = self.lock();
        if state
            .session
            .as_ref()
            .is_none_or(|s| !Arc::ptr_eq(s, session))
        {
            return;
        }
        if record.kind == ipc::PICTURE {
            if let Some((id, at, w, h, rgb)) = state.dreamt(&record.body) {
                let watched = !state.browsers.is_empty();
                drop(state);
                let mut jpeg = Vec::new();
                if watched && JpegEncoder::new_with_quality(&mut jpeg, 88).encode(&rgb, w, h, ExtendedColorType::Rgb8).is_ok() {
                    let frame = Record::json(ipc::DRAW, &json!({"dream":id, "at":at, "w":w, "jpeg":STANDARD.encode(jpeg)}));
                    Self::broadcast(&mut self.lock(), &frame);
                }
                return;
            }
            state.picture(&record.body);
            return;
        }
        if record.kind == ipc::TOKENS {
            if record.body.len() < 16 {
                return;
            }
            let words = record
                .body
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            let (id, done, reason, count) = (words[0], words[1] != 0, words[2], words[3] as usize);
            if words.len() < 4 + count {
                return;
            }
            if let Some(seq) = state.seqs.get_mut(&id) {
                seq["gen"] = json!(seq["gen"].as_u64().unwrap_or(0) + count as u64);
            }
            let watched = !state.browsers.is_empty();
            let mut pieces = Vec::new();
            let tail = state.tails.entry(id).or_default();
            for &token in &words[4..4 + count] {
                if watched {
                    while tail.ids.len() >= 6 {
                        tail.ids.pop_front();
                    }
                    let before = session.tokens.decode(tail.ids.make_contiguous());
                    tail.ids.push_back(token);
                    let after = session.tokens.decode(tail.ids.make_contiguous());
                    let piece = after
                        .strip_prefix(&before)
                        .map(str::to_owned)
                        .unwrap_or_else(|| session.tokens.decode(&[token]));
                    tail.pieces.push_back(piece.clone());
                    while tail.pieces.len() > 64 {
                        tail.pieces.pop_front();
                    }
                    pieces.push(piece);
                } else {
                    tail.ids.push_back(token);
                    while tail.ids.len() > 64 {
                        tail.ids.pop_front();
                    }
                    tail.pieces.clear();
                }
            }
            if !pieces.is_empty() {
                state.fresh.entry(id).or_default().extend(pieces);
            }
            if let Some(sender) = state.requests.get(&id) {
                for &token in &words[4..4 + count] {
                    let _ = sender.send(Token::Id(token));
                }
                if done {
                    let _ = sender.send(Token::Done(reason));
                }
            }
            if done {
                state.requests.remove(&id);
                if watched {
                    state.ended.insert(id, reason);
                }
                state.tails.remove(&id);
                state.waiting.remove(&id);
            }
            return;
        }
        if record.kind == ipc::EVENTS {
            if let Some(rec) = &mut state.recording {
                rec.events.push(record.body.clone());
            }
        } else if let Ok(value) = serde_json::from_slice::<Value>(&record.body) {
            match record.kind {
                ipc::HELLO => {
                    state.meta = Some(value);
                }
                ipc::STEP => {
                    if let Some(rec) = &mut state.recording {
                        rec.steps.push(value.clone());
                    }
                    if let Some(segments) = value["seg"].as_array() {
                        for segment in segments {
                            let id = segment[1].as_u64().unwrap_or(0) as u32;
                            if let Some(seq) = state.seqs.get_mut(&id) {
                                seq["kv"] = json!(
                                    segment[3].as_u64().unwrap_or(0)
                                        + segment[2].as_u64().unwrap_or(0)
                                );
                            }
                        }
                    }
                }
                ipc::SEQ => {
                    let id = value["id"].as_u64().unwrap_or(0) as u32;
                    match value["ev"].as_str().unwrap_or("") {
                        "admit" | "reset" => {
                            let generated = if value["ev"] == "reset" {
                                state
                                    .seqs
                                    .get(&id)
                                    .and_then(|s| s["gen"].as_u64())
                                    .unwrap_or(0)
                            } else {
                                0
                            };
                            let mut seq = value.clone();
                            seq["kv"] = json!(0);
                            seq["gen"] = json!(generated);
                            state.seqs.insert(id, seq);
                            state.waiting.remove(&id);
                        }
                        "done" => {
                            state.seqs.remove(&id);
                        }
                        "park" | "resume" => {
                            if let Some(seq) = state.seqs.get_mut(&id) {
                                seq["parked"] = json!(value["ev"] == "park");
                                seq["slot"] = if value["ev"] == "park" {
                                    json!(-1)
                                } else {
                                    value["slot"].clone()
                                };
                                seq["w"] = value["w"].clone();
                            }
                        }
                        "pages" => {
                            if let Some(seq) = state.seqs.get_mut(&id) {
                                seq["pages"] = value["pages"].clone();
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        if matches!(
            record.kind,
            ipc::HELLO | ipc::STATS | ipc::MEM | ipc::CONFIG | ipc::LORAS
        ) {
            state.frames.insert(record.kind, record.clone());
        }
        Self::broadcast(&mut state, &record);
    }

    fn broadcast(state: &mut State, record: &Record) {
        if state.browsers.is_empty() {
            return;
        }
        let frame = Arc::new(record.frame());
        state.browsers.retain(|_, browser| {
            let previous = browser.bytes.fetch_add(frame.len(), Ordering::Relaxed);
            if previous + frame.len() > 4 << 20 || browser.sender.try_send(frame.clone()).is_err() {
                browser.bytes.fetch_sub(frame.len(), Ordering::Relaxed);
                false
            } else {
                true
            }
        });
        if let Some(session) = &state.session {
            session
                .memory
                .watch(!state.browsers.is_empty() || state.recording.is_some());
        }
    }

    // the settings while no engine runs (Engine::offline), as the engine's own frame
    pub fn config(&self, value: &Value) {
        let mut state = self.lock();
        let record = Record::json(ipc::CONFIG, value);
        state.frames.insert(ipc::CONFIG, record.clone());
        Self::broadcast(&mut state, &record);
    }

    pub fn system(&self, value: Value) {
        let mut state = self.lock();
        let record = Record::json(ipc::SYS, &value);
        state.frames.insert(ipc::SYS, record.clone());
        Self::broadcast(&mut state, &record);
    }

    pub fn texts(&self) {
        let mut state = self.lock();
        let waiting = state.waiting.values().cloned().collect::<Vec<_>>();
        if !state.fresh.is_empty() || !state.ended.is_empty() || state.sent_waiting != waiting {
            let generated = state
                .fresh
                .keys()
                .filter_map(|id| state.seqs.get(id).map(|q| (*id, q["gen"].clone())))
                .collect::<BTreeMap<_, _>>();
            let record = Record::json(
                ipc::TEXT,
                &json!({"s":state.fresh,"gen":generated,"end":state.ended,"queued":waiting}),
            );
            state.fresh.clear();
            state.ended.clear();
            state.sent_waiting = waiting;
            Self::broadcast(&mut state, &record);
        }
    }

    pub fn watch(&self) {
        let state = self.lock();
        if let Some(session) = &state.session {
            session
                .memory
                .watch(!state.browsers.is_empty() || state.recording.is_some());
        }
    }
    pub fn watched(&self) -> bool {
        !self.lock().browsers.is_empty()
    }

    pub fn subscribe(&self) -> Subscription {
        let mut state = self.lock();
        // SYS first: sampled only while a browser watches, it can predate the engine's frames (a backend still loading
        // when the last browser left), and the UI drops the memory report on a backend that is down
        let mut replay = [ipc::SYS, ipc::HELLO, ipc::MEM, ipc::STATS, ipc::CONFIG]
            .iter()
            .filter_map(|kind| state.frames.get(kind).map(Record::frame))
            .collect::<Vec<_>>();
        let tails: BTreeMap<_, _> = state
            .tails
            .iter()
            .map(|(id, tail)| {
                let pieces = if tail.pieces.is_empty() {
                    vec![
                        state
                            .session
                            .as_ref()
                            .map(|s| {
                                s.tokens
                                    .decode(&tail.ids.iter().copied().collect::<Vec<_>>())
                            })
                            .unwrap_or_default(),
                    ]
                } else {
                    tail.pieces.iter().cloned().collect()
                };
                (id, pieces)
            })
            .collect();
        replay.push(Record::json(ipc::SYNC, &json!({"seqs":state.seqs.values().collect::<Vec<_>>(), "tails":tails, "queued":state.waiting.values().collect::<Vec<_>>()})).frame());
        replay.extend(state.canvases.values().map(|c| Record::json(ipc::DRAW, &c.facts).frame()));
        let id = self.next_browser.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = mpsc::channel(64);
        let bytes = Arc::new(AtomicUsize::new(0));
        state.browsers.insert(
            id,
            Browser {
                sender,
                bytes: bytes.clone(),
            },
        );
        drop(state);
        self.watch();
        Subscription {
            id,
            replay,
            receiver,
            bytes,
        }
    }
    pub fn unsubscribe(&self, id: u32) {
        self.lock().browsers.remove(&id);
        self.watch();
    }

    pub fn submit(
        self: &Arc<Self>,
        session: &Arc<Session>,
        request: Submit<'_>,
    ) -> Result<Generation> {
        let Submit {
            ids,
            maximum,
            sampling,
            stops,
            pictures,
            keep,
            think,
        } = request;
        let mut state = self.lock();
        if state
            .session
            .as_ref()
            .is_none_or(|s| !Arc::ptr_eq(s, session))
        {
            return Err(ApiError::unavailable(
                "Backend changed during prompt preparation",
            ));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let mut body = Vec::new();
        let words = [
            id,
            maximum as u32,
            sampling.temperature.to_bits(),
            sampling.top_k,
            sampling.top_p.to_bits(),
            sampling.seed,
            stops.len() as u32,
            ids.len() as u32,
        ];
        for word in words.iter().chain(stops).chain(ids) {
            body.extend_from_slice(&word.to_le_bytes());
        }
        body.extend_from_slice(&(pictures.len() as u32).to_le_bytes());
        for picture in pictures {
            for word in [
                picture.position as u32,
                picture.nx,
                picture.ny,
                picture.w,
                picture.h,
            ] {
                body.extend_from_slice(&word.to_le_bytes());
            }
            body.extend_from_slice(&picture.rgb);
            body.resize(body.len().next_multiple_of(4), 0);
        }
        body.extend_from_slice(&(keep.len() as u32).to_le_bytes());
        for point in keep {
            body.extend_from_slice(&point.to_le_bytes());
        }
        body.extend_from_slice(&sampling.min_tokens.to_le_bytes());
        for word in [
            sampling.min_p.to_bits(),
            sampling.presence.to_bits(),
            sampling.frequency.to_bits(),
            sampling.repetition.to_bits(),
            sampling.repeat_last_n as u32,
            sampling.bias.len() as u32,
        ] {
            body.extend_from_slice(&word.to_le_bytes());
        }
        for (token, bias) in &sampling.bias {
            body.extend_from_slice(&token.to_le_bytes());
            body.extend_from_slice(&bias.to_le_bytes());
        }
        if let Some(think) = think {
            let partial = &session.tokens.partial;
            for word in [think.budget, think.end, think.close.len() as u32, partial.len() as u32]
                .iter()
                .chain(&think.close)
                .chain(partial)
            {
                body.extend_from_slice(&word.to_le_bytes());
            }
        }
        let (sender, receiver) = mpsc::unbounded_channel();
        state.requests.insert(id, sender);
        if let Err(error) = session.memory.send(ipc::SUBMIT, &body) {
            state.requests.remove(&id);
            return Err(ApiError::unavailable(error.to_string()));
        }
        state.waiting.insert(id, json!([id, ids.len(), maximum]));
        Ok(Generation {
            id,
            receiver,
            backend: self.clone(),
            session: session.clone(),
        })
    }
}

// a request for an image: its size, its steps, and unfinished pictures on the way
pub struct Draw<'a> {
    pub ids: &'a [u32],
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub previews: u32,
    pub seed: u64,
}

impl Backend {
    pub fn draw(self: &Arc<Self>, session: &Arc<Session>, draw: Draw<'_>) -> Result<Drawing> {
        let mut state = self.lock();
        if state.session.as_ref().is_none_or(|s| !Arc::ptr_eq(s, session)) {
            return Err(ApiError::unavailable("Backend changed during prompt preparation"));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let words = [id, draw.width, draw.height, draw.steps, draw.previews, draw.seed as u32, (draw.seed >> 32) as u32];
        let body: Vec<u8> = words.iter().chain(draw.ids).flat_map(|w| w.to_le_bytes()).collect();
        let (sender, receiver) = mpsc::unbounded_channel();
        let facts = json!({"id":id, "w":draw.width, "h":draw.height, "steps":draw.steps});
        let record = Record::json(ipc::DRAW, &facts);
        state.canvases.insert(id, Canvas { sender, rgb: Vec::new(), facts });
        if let Err(error) = session.memory.send(ipc::IMAGE, &body) {
            state.canvases.remove(&id);
            return Err(ApiError::unavailable(error.to_string()));
        }
        Self::broadcast(&mut state, &record);
        Ok(Drawing { id, receiver, backend: self.clone(), session: session.clone() })
    }

    // an image's picture so far, small, to the dashboards
    pub fn show(&self, id: u32, rgb: &[u8], w: u32, h: u32) {
        const SIDE: u32 = 384;
        if !self.watched() {
            return;
        }
        let Some(picture) = ImageBuffer::<Rgb<u8>, _>::from_raw(w, h, rgb) else {
            return;
        };
        let side = w.max(h).max(SIDE);
        let small = imageops::thumbnail(&picture, (w * SIDE / side).max(1), (h * SIDE / side).max(1));
        let mut jpeg = Vec::new();
        if JpegEncoder::new_with_quality(&mut jpeg, 85).encode_image(&small).is_ok() {
            self.lock().tell(id, "jpeg", json!(STANDARD.encode(jpeg)));
        }
    }
}

// an image in the making; dropped, it is cancelled
pub struct Drawing {
    pub id: u32,
    receiver: mpsc::UnboundedReceiver<Shot>,
    backend: Arc<Backend>,
    session: Arc<Session>,
}
impl Drawing {
    pub async fn next(&mut self) -> Result<Shot> {
        match self.receiver.recv().await {
            Some(Shot::Failed(message)) => Err(ApiError::unavailable(message)),
            Some(shot) => Ok(shot),
            None => Err(ApiError::unavailable("Backend disconnected during generation")),
        }
    }
}
impl Drop for Drawing {
    fn drop(&mut self) {
        let mut state = self.backend.lock();
        if state.canvases.remove(&self.id).is_some() {
            let _ = self.session.memory.send(ipc::CANCEL, &self.id.to_le_bytes());
            Backend::broadcast(&mut state, &Record::json(ipc::DRAW, &json!({"id":self.id, "end":"cancelled"})));
        }
    }
}

pub struct Generation {
    pub id: u32,
    pub receiver: mpsc::UnboundedReceiver<Token>,
    backend: Arc<Backend>,
    session: Arc<Session>,
}
impl Generation {
    pub fn cancel(&self) {
        let _ = self
            .session
            .memory
            .send(ipc::CANCEL, &self.id.to_le_bytes());
    }
    pub async fn next(&mut self) -> Result<Token> {
        match self.receiver.recv().await {
            Some(Token::Failed(message)) => Err(ApiError::unavailable(message)),
            Some(token) => Ok(token),
            None => Err(ApiError::unavailable(
                "Backend disconnected during generation",
            )),
        }
    }
}
impl Drop for Generation {
    fn drop(&mut self) {
        let mut state = self.backend.lock();
        if state.requests.remove(&self.id).is_some() {
            self.cancel();
        }
        state.waiting.remove(&self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_tokens_follow_replies_and_survive_replay() {
        let model = crate::paths::default_models().join("Qwen-3.8-Flash-Next-Q3.flashbang.zip");
        if !model.is_file() {
            eprintln!("Needs {} (its tokenizer)", model.display());
            return;
        }
        let session = Arc::new(Session {
            memory: SharedMemory::create().unwrap(),
            tokens: Arc::new(Tokens::load(&model).unwrap()),
            model: "qfn".into(),
            id: "qfn".into(),
            image: None,
            sets: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
        });
        let backend = Backend::default();
        backend.lock().session = Some(session.clone());
        backend.receive(
            &session,
            Record::json(ipc::SEQ, &json!({"ev":"admit","id":7,"slot":0,"prompt":32})),
        );
        let mut subscriber = backend.subscribe();
        backend.receive(
            &session,
            Record::json(ipc::STEP, &json!({"seg":[[0,7,2,32,0]]})),
        );
        assert_eq!(backend.lock().seqs[&7]["gen"], 0);
        for ids in [&[42u32, 43][..], &[44][..]] {
            let body = [7, 0, 0, ids.len() as u32]
                .iter()
                .chain(ids)
                .flat_map(|v| v.to_le_bytes())
                .collect();
            backend.receive(
                &session,
                Record {
                    kind: ipc::TOKENS,
                    body,
                },
            );
        }
        assert_eq!(backend.lock().seqs[&7]["gen"], 3);
        let replay = backend.subscribe();
        let sync: Value = serde_json::from_slice(&replay.replay.last().unwrap()[8..]).unwrap();
        assert_eq!(sync["seqs"][0]["gen"], 3);
        backend.texts();
        let mut count = None;
        while let Ok(frame) = subscriber.receiver.try_recv() {
            if u16::from_le_bytes(frame[4..6].try_into().unwrap()) == ipc::TEXT {
                let value: Value = serde_json::from_slice(&frame[8..]).unwrap();
                assert_eq!(value["s"]["7"].as_array().unwrap().len(), 3);
                count = value["gen"]["7"].as_u64();
            }
        }
        assert_eq!(count, Some(3));
        backend.receive(
            &session,
            Record::json(ipc::STEP, &json!({"seg":[[0,7,2,34,0]]})),
        );
        assert_eq!(backend.lock().seqs[&7]["gen"], 3);
    }
}
