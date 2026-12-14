use anyhow::{Result, bail, ensure};
use std::{
    ptr::NonNull,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

pub const HELLO: u16 = 1;
pub const EVENTS: u16 = 2;
pub const STATS: u16 = 3;
pub const MEM: u16 = 4;
pub const STEP: u16 = 5;
pub const SEQ: u16 = 6;
pub const CONFIG: u16 = 7;
pub const SUBMIT: u16 = 10;
pub const CANCEL: u16 = 11;
pub const TOKENS: u16 = 12;
pub const SET: u16 = 13;
pub const HEAP: u16 = 16;
pub const TENSOR: u16 = 17;
pub const IMAGE: u16 = 18;
pub const PICTURE: u16 = 19;
pub const SYS: u16 = 20;
pub const SYNC: u16 = 21;
pub const TEXT: u16 = 22;
pub const DRAW: u16 = 23;
pub const LORAS: u16 = 24;

const MAGIC: u64 = 0x314d48534246;
const COMMANDS: usize = 4096;
const COMMAND_BYTES: usize = 64 << 20;
const REPLIES: usize = COMMANDS + COMMAND_BYTES;
const REPLY_BYTES: usize = 8 << 20;
const VERSION: u32 = 2; // of the layout (rt/shared.h checks it)
const STATES: usize = REPLIES + REPLY_BYTES;
const STATE_BYTES: usize = 256 << 10;
const STATE_SLOTS: u64 = 16; // a ring per state kind (hello, stats, mem, config)
const JOURNAL: usize = STATES + 4 * STATE_SLOTS as usize * STATE_BYTES;
const JOURNAL_BYTES: usize = 64 << 10;
const JOURNAL_COUNT: u64 = 256;
const BYTES: usize = JOURNAL + JOURNAL_COUNT as usize * JOURNAL_BYTES;
const READY: usize = 16;
const FAULT: usize = 24;
const WATCH: usize = 32;
const PUBLISHED: usize = 40;
const COMMAND_WRITE: usize = 64;
const COMMAND_READ: usize = 128;
const REPLY_WRITE: usize = 192;
const REPLY_READ: usize = 256;
const LATEST: usize = 320;

#[derive(Clone, Debug)]
pub struct Record {
    pub kind: u16,
    pub body: Vec<u8>,
}

impl Record {
    pub fn json(kind: u16, value: &serde_json::Value) -> Self {
        Self {
            kind,
            body: serde_json::to_vec(value).unwrap(),
        }
    }

    pub fn frame(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.body.len());
        out.extend_from_slice(&(self.body.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.kind.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&self.body);
        out
    }
}

pub struct SharedMemory {
    mapping: platform::Mapping,
    commands: Mutex<()>,
    pub name: String,
}

// Access is confined to atomics, SPSC queues and slots pinned before copying. No mapped Rust references escape.
unsafe impl Send for SharedMemory {}
unsafe impl Sync for SharedMemory {}

impl SharedMemory {
    pub fn create() -> Result<Self> {
        let id = uuid::Uuid::new_v4().simple().to_string();
        let name = if cfg!(windows) {
            format!("Local\\Flashbang.{id}")
        } else {
            format!("/flashbang-{id}")
        };
        let mapping = platform::Mapping::create(&name)?;
        let this = Self {
            mapping,
            commands: Mutex::new(()),
            name,
        };
        unsafe {
            this.ptr(8).cast::<u32>().write(VERSION);
            this.ptr(12).cast::<u32>().write(BYTES as u32);
        }
        this.word(0).store(MAGIC, Ordering::Release);
        Ok(this)
    }

    fn ptr(&self, offset: usize) -> *mut u8 {
        debug_assert!(offset < BYTES);
        unsafe { self.mapping.ptr.as_ptr().add(offset) }
    }

    fn word(&self, offset: usize) -> &AtomicU64 {
        unsafe { &*self.ptr(offset).cast() }
    }

    pub fn ready(&self) -> bool {
        self.word(READY).load(Ordering::Acquire) != 0
    }
    pub fn fault(&self) -> u64 {
        self.word(FAULT).load(Ordering::Acquire)
    }
    pub fn close(&self) {
        self.word(FAULT).store(4, Ordering::Release);
        self.mapping.signal();
    }
    pub fn watch(&self, enabled: bool) {
        self.word(WATCH).store(enabled.into(), Ordering::Release);
    }
    pub fn wait(&self) {
        self.mapping.wait();
    }

    pub fn send(&self, kind: u16, body: &[u8]) -> Result<()> {
        let _writer = self.commands.lock().unwrap();
        ensure!(self.ready() && self.fault() == 0, "Backend is not ready");
        let used = (body.len() + 15) & !7;
        let write = self.word(COMMAND_WRITE).load(Ordering::Relaxed);
        let read = self.word(COMMAND_READ).load(Ordering::Acquire);
        ensure!(
            used <= COMMAND_BYTES,
            "Request exceeds shared-memory capacity"
        );
        ensure!(
            write - read <= (COMMAND_BYTES - used) as u64,
            "Backend command queue is full"
        );
        let header = [body.len() as u32, kind as u32]
            .map(u32::to_le_bytes)
            .concat();
        self.ring_write(COMMANDS, COMMAND_BYTES, write, &header);
        self.ring_write(COMMANDS, COMMAND_BYTES, write + 8, body);
        self.word(COMMAND_WRITE)
            .store(write + used as u64, Ordering::Release);
        self.mapping.signal();
        Ok(())
    }

    fn ring_write(&self, base: usize, capacity: usize, position: u64, bytes: &[u8]) {
        let offset = position as usize % capacity;
        let first = bytes.len().min(capacity - offset);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr(base + offset), first);
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr().add(first),
                self.ptr(base),
                bytes.len() - first,
            );
        }
    }

    fn ring_read(&self, position: u64, bytes: &mut [u8]) {
        let offset = position as usize % REPLY_BYTES;
        let first = bytes.len().min(REPLY_BYTES - offset);
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr(REPLIES + offset), bytes.as_mut_ptr(), first);
            std::ptr::copy_nonoverlapping(
                self.ptr(REPLIES),
                bytes.as_mut_ptr().add(first),
                bytes.len() - first,
            );
        }
    }

    fn reply(&self, write: u64) -> Result<Option<(u64, Record)>> {
        let read = self.word(REPLY_READ).load(Ordering::Relaxed);
        if read == write {
            return Ok(None);
        }
        let mut header = [0; 16];
        self.ring_read(read, &mut header);
        let length = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        let used = (length + 23) & !7;
        ensure!(
            write - read <= REPLY_BYTES as u64 && used as u64 <= write - read,
            "Invalid shared-memory reply"
        );
        let mut body = vec![0; length];
        self.ring_read(read + 16, &mut body);
        self.word(REPLY_READ)
            .store(read + used as u64, Ordering::Release);
        let journal = u64::from_le_bytes(header[8..16].try_into().unwrap());
        Ok(Some((
            journal,
            Record {
                kind: u16::from_le_bytes(header[4..6].try_into().unwrap()),
                body,
            },
        )))
    }

    fn slot(&self, offset: usize, capacity: usize, version: u64) -> Option<Record> {
        let guard = self.word(offset);
        guard
            .compare_exchange(version, version | 2, Ordering::Acquire, Ordering::Relaxed)
            .ok()?;
        let record = unsafe {
            let length = self.ptr(offset + 8).cast::<u32>().read() as usize;
            let kind = self.ptr(offset + 12).cast::<u32>().read() as u16;
            (length <= capacity - 64).then(|| Record {
                kind,
                body: std::slice::from_raw_parts(self.ptr(offset + 64), length).to_vec(),
            })
        };
        guard.store(version, Ordering::Release);
        record
    }
}

#[derive(Default)]
pub struct Reader {
    seen: [u64; 4],
    journal: u64,
    pub missed: u64,
}

#[cfg(test)]
pub fn check_peer(executable: &std::path::Path) -> Result<()> {
    use std::time::{Duration, Instant};
    let memory = SharedMemory::create()?;
    let log = std::fs::File::create(executable.with_extension("log"))?;
    let command = vec![
        executable.to_string_lossy().into_owned(),
        "--stress".into(),
        "--ipc".into(),
        memory.name.clone(),
    ];
    let _child = crate::desktop::Child::spawn(&command, &crate::root(), &log)?;
    let mut reader = Reader::default();
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut snapshots = 0;
    while memory.word(56).load(Ordering::Acquire) == 0 {
        ensure!(
            Instant::now() < deadline,
            "Writer stalled behind snapshot reader"
        );
        for record in reader.state(&memory) {
            let words: Vec<_> = record
                .body
                .chunks_exact(8)
                .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
                .collect();
            ensure!(
                words.len() == 4096 && words.iter().all(|w| *w == words[0]),
                "Torn state snapshot"
            );
            snapshots += 1;
        }
        if snapshots == 10 {
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    ensure!(snapshots > 0, "No state snapshots read");
    let journal = reader.messages(&memory, true)?;
    ensure!(
        reader.missed > 0 && !journal.is_empty(),
        "Journal did not overwrite unread telemetry"
    );
    for record in journal {
        ensure!(
            record.body.chunks_exact(8).all(|b| b == &record.body[..8]),
            "Torn journal record"
        );
    }
    for pass in 0..70u32 {
        let mut payload = vec![pass as u8; (1 << 20) + 123];
        payload[..4].copy_from_slice(&pass.to_le_bytes());
        memory.send(SET, &payload)?;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let records = reader.messages(&memory, false)?;
            if let Some(record) = records.first() {
                ensure!(
                    records.len() == 1 && record.kind == SET && record.body == payload,
                    "Queue wrap corrupted the payload"
                );
                break;
            }
            ensure!(Instant::now() < deadline, "No command reply");
            memory.wait();
        }
    }
    memory.send(99, &[])?;
    let deadline = Instant::now() + Duration::from_secs(5);
    while memory.word(56).load(Ordering::Acquire) != 2 {
        ensure!(
            Instant::now() < deadline,
            "No interleaved journal/reply records"
        );
        memory.wait();
    }
    let records = reader.messages(&memory, true)?;
    ensure!(records.len() == 301, "Missing ordered records");
    for (i, record) in records.iter().enumerate() {
        ensure!(
            record.body == (i as u32).to_le_bytes(),
            "Journal/reply order changed at {i}"
        );
    }
    ensure!(
        reader.messages(&memory, true)?.is_empty(),
        "Duplicate ordered records"
    );
    let payload = vec![42; 1 << 20];
    for _ in 0..10 {
        if memory.send(SET, &payload).is_err() {
            break;
        }
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while memory.fault() == 0 && Instant::now() < deadline {
        memory.wait();
    }
    ensure!(
        memory.fault() == 2,
        "Reply overflow must fail explicitly without blocking the writer"
    );
    eprintln!(
        "IPC: {snapshots} coherent snapshots, journal overwrite, 70 queue wraps/payloads, 301 ordered records, explicit overflow passed"
    );
    Ok(())
}

impl Reader {
    // every state record not seen yet, oldest first per kind (the engine's rings keep the last STATE_SLOTS of each)
    pub fn state(&mut self, memory: &SharedMemory) -> Vec<Record> {
        let mut records = Vec::new();
        for kind in [0, 2, 3, 1] {
            let latest = memory.word(LATEST + kind * 64).load(Ordering::Acquire);
            if latest <= self.seen[kind] {
                continue;
            }
            let first = (self.seen[kind] + 1).max(latest.saturating_sub(STATE_SLOTS - 1));
            self.missed += first - (self.seen[kind] + 1);
            for seq in first..=latest {
                let offset = STATES + (kind * STATE_SLOTS as usize + ((seq - 1) % STATE_SLOTS) as usize) * STATE_BYTES;
                match memory.slot(offset, STATE_BYTES, seq << 2) {
                    Some(record) => records.push(record),
                    None => self.missed += 1,
                }
            }
            self.seen[kind] = latest;
        }
        records
    }

    pub fn messages(&mut self, memory: &SharedMemory, telemetry: bool) -> Result<Vec<Record>> {
        // Capture the journal first: every reply preceding it must be included in this read.
        let end = if telemetry {
            memory.word(PUBLISHED).load(Ordering::Acquire)
        } else {
            self.journal
        };
        let write = memory.word(REPLY_WRITE).load(Ordering::Acquire);
        let mut records = Vec::new();
        while let Some((before, record)) = memory.reply(write)? {
            records.extend(self.telemetry_to(memory, before));
            records.push(record);
        }
        records.extend(self.telemetry_to(memory, end));
        if memory.fault() != 0 {
            bail!("Backend shared-memory session failed ({})", memory.fault());
        }
        Ok(records)
    }

    fn telemetry_to(&mut self, memory: &SharedMemory, end: u64) -> Vec<Record> {
        if end <= self.journal {
            return Vec::new();
        }
        let first = (self.journal + 1).max(end.saturating_sub(JOURNAL_COUNT - 1));
        self.missed += first.saturating_sub(self.journal + 1);
        let mut records = Vec::new();
        for seq in first..=end {
            let offset = JOURNAL + ((seq - 1) % JOURNAL_COUNT) as usize * JOURNAL_BYTES;
            if let Some(record) = memory.slot(offset, JOURNAL_BYTES, seq << 2) {
                records.push(record);
            } else {
                self.missed += 1;
            }
        }
        self.journal = end;
        records
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use windows::{
        Win32::{
            Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE},
            System::{Memory::*, Threading::*},
        },
        core::PCWSTR,
    };

    pub struct Mapping {
        pub ptr: NonNull<u8>,
        mapping: HANDLE,
        commands: HANDLE,
        replies: HANDLE,
    }

    impl Mapping {
        pub fn create(name: &str) -> Result<Self> {
            let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<_>>();
            unsafe {
                let name_w = wide(name);
                let mapping = CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    None,
                    PAGE_READWRITE,
                    0,
                    BYTES as u32,
                    PCWSTR(name_w.as_ptr()),
                )?;
                let view = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, BYTES);
                let Some(ptr) = NonNull::new(view.Value.cast()) else {
                    CloseHandle(mapping)?;
                    bail!("Cannot map shared memory");
                };
                let mut this = Self {
                    ptr,
                    mapping,
                    commands: HANDLE::default(),
                    replies: HANDLE::default(),
                };
                this.commands = CreateEventW(
                    None,
                    false,
                    false,
                    PCWSTR(wide(&format!("{name}.commands")).as_ptr()),
                )?;
                this.replies = CreateEventW(
                    None,
                    false,
                    false,
                    PCWSTR(wide(&format!("{name}.replies")).as_ptr()),
                )?;
                Ok(this)
            }
        }
        pub fn signal(&self) {
            unsafe {
                let _ = SetEvent(self.commands);
            }
        }
        pub fn wait(&self) {
            unsafe {
                WaitForSingleObject(self.replies, 10);
            }
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            unsafe {
                let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.ptr.as_ptr().cast(),
                });
                for handle in [self.mapping, self.commands, self.replies] {
                    if !handle.is_invalid() {
                        let _ = CloseHandle(handle);
                    }
                }
            }
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::*;
    use std::ffi::CString;

    pub struct Mapping {
        pub ptr: NonNull<u8>,
        fd: i32,
        name: CString,
    }
    impl Mapping {
        pub fn create(name: &str) -> Result<Self> {
            let name = CString::new(name)?;
            unsafe {
                let fd = libc::shm_open(
                    name.as_ptr(),
                    libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                    0o600,
                );
                ensure!(fd >= 0, "{}", std::io::Error::last_os_error());
                if libc::ftruncate(fd, BYTES as _) != 0 {
                    libc::close(fd);
                    libc::shm_unlink(name.as_ptr());
                    bail!("Cannot size shared memory");
                }
                let p = libc::mmap(
                    std::ptr::null_mut(),
                    BYTES,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                );
                if p == libc::MAP_FAILED {
                    libc::close(fd);
                    libc::shm_unlink(name.as_ptr());
                    bail!("Cannot map shared memory");
                }
                Ok(Self {
                    ptr: NonNull::new(p.cast()).unwrap(),
                    fd,
                    name,
                })
            }
        }
        pub fn signal(&self) {}
        pub fn wait(&self) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    impl Drop for Mapping {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.ptr.as_ptr().cast(), BYTES);
                libc::close(self.fd);
                libc::shm_unlink(self.name.as_ptr());
            }
        }
    }
}
