use crate::{
    api::{ApiError, Result},
    backend::{Backend, Recording},
    ipc,
};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path, sync::Arc, time::Duration};

pub async fn capture(backend: &Arc<Backend>, root: &Path) -> Result<Value> {
    let (session, meta) = backend.up()?;
    {
        let mut state = backend.lock();
        if state.recording.is_some() {
            return Ok(json!({"error":"a snapshot is already recording"}));
        }
        state.recording = Some(Recording {
            meta,
            events: Vec::new(),
            steps: Vec::new(),
        });
    }
    backend.watch();
    tokio::time::sleep(Duration::from_millis(1150)).await;
    let (recording, stats, valid) = {
        let mut state = backend.lock();
        (
            state.recording.take().unwrap(),
            state
                .frames
                .get(&ipc::STATS)
                .and_then(|f| serde_json::from_slice::<Value>(&f.body).ok()),
            state
                .session
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(s, &session)),
        )
    };
    backend.watch();
    if !valid {
        return Ok(json!({"error":"backend disconnected during snapshot"}));
    }
    if recording.events.is_empty() {
        return Ok(json!({"error":"no events (is the backend idle?)"}));
    }
    let (text, count) = csv(&recording, stats.as_ref());
    let path = root
        .join("snap")
        .join(format!("snap-{}.csv", crate::unix_nanos() / 1_000_000));
    tokio::fs::create_dir_all(path.parent().unwrap())
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))?;
    tokio::fs::write(&path, text)
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))?;
    Ok(json!({"path":path,"events":count}))
}

fn csv(recording: &Recording, stats: Option<&Value>) -> (String, usize) {
    let u64_at = |b: &[u8], at| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    let u32_at = |b: &[u8], at| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let t0 = u64_at(&recording.events[0], 0);
    let t1 = t0 + 1_000_000_000;
    let rows = recording.meta["rows"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let lanes = rows
        .iter()
        .map(|r| {
            r["name"]
                .as_str()
                .unwrap_or("?")
                .to_lowercase()
                .replace(' ', ".")
        })
        .collect::<Vec<_>>();
    let kinds = recording.meta["kinds"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let mut events = Vec::new();
    for frame in &recording.events {
        for event in frame[8..].chunks_exact(32) {
            let (a, z) = (u64_at(event, 0), u64_at(event, 8));
            let row = u16::from_le_bytes(event[24..26].try_into().unwrap()) as usize;
            let flags = u16::from_le_bytes(event[30..32].try_into().unwrap());
            if flags & 2 == 0 && z > t0 && a < t1 && row < lanes.len() {
                events.push((
                    a,
                    z,
                    row,
                    event[26] as usize,
                    i16::from_le_bytes(event[28..30].try_into().unwrap()),
                    u32_at(event, 16),
                    u32_at(event, 20),
                ));
            }
        }
    }
    events.sort();
    let mut bins = vec![vec![vec![0u64; kinds.len()]; 200]; lanes.len()];
    let mut busy = vec![0; lanes.len()];
    for &(a, z, row, kind, ..) in &events {
        let (a, z) = (a.max(t0), z.min(t1));
        busy[row] += z.saturating_sub(a);
        for bin in (a - t0) / 5_000_000..(z - t0).div_ceil(5_000_000).min(200) {
            if kind < kinds.len() {
                bins[row][bin as usize][kind] +=
                    z.min(t0 + (bin + 1) * 5_000_000) - a.max(t0 + bin * 5_000_000);
            }
        }
    }
    let mut out = format!(
        "# Flashbang timeline snapshot: 1 s window, {} events\n# stats: {}\n# overview: 5 ms per character; uppercase >=50%, lowercase >=5%, '.' idle\n",
        events.len(),
        stats.unwrap_or(&Value::Null)
    );
    for (row, lane) in lanes.iter().enumerate().filter(|(i, _)| busy[*i] > 0) {
        let strip: String = bins[row]
            .iter()
            .map(|bin| {
                let total: u64 = bin.iter().sum();
                if total < 250_000 {
                    return '.';
                }
                let kind = bin
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, n)| *n)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let letter = match kinds[kind].as_str().unwrap_or("") {
                    "embed" => 'E',
                    "ngram" => 'N',
                    "engram" => 'I',
                    "gdn" => 'G',
                    "qsa" => 'A',
                    "route" => 'R',
                    "experts" => 'X',
                    "combine" => 'C',
                    "head" => 'H',
                    "copy" => 'M',
                    "load" => 'L',
                    "plan" => 'P',
                    "step" => 'S',
                    "vision" => 'V',
                    _ => '?',
                };
                if total < 2_500_000 {
                    letter.to_ascii_lowercase()
                } else {
                    letter
                }
            })
            .collect();
        let _ = writeln!(
            out,
            "# {lane:<16} {:3.0}% {strip}",
            busy[row] as f64 / 10_000_000.
        );
    }
    for step in &recording.steps {
        if step["t"].as_u64().is_some_and(|t| t >= t0 && t < t1) {
            let _ = writeln!(out, "#step {step}");
        }
    }
    out.push_str("t_us,dur_us,lane,kind,layer,step,n\n");
    for &(a, z, row, kind, layer, step, aux) in &events {
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{}",
            (a as i128 - t0 as i128) / 1000,
            (z - a) / 1000,
            lanes[row],
            kinds.get(kind).and_then(Value::as_str).unwrap_or("?"),
            if layer < 0 {
                String::new()
            } else {
                layer.to_string()
            },
            step,
            if aux == 0 {
                String::new()
            } else {
                aux.to_string()
            }
        );
    }
    (out, events.len())
}
