use crate::Action;
use anyhow::{Result, bail};
use std::{
    cell::Cell,
    collections::VecDeque,
    fs::File,
    mem::size_of,
    os::windows::io::AsRawHandle,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::mpsc;
use windows::{
    Win32::{
        Foundation::*,
        Graphics::{Dwm::*, Gdi::*},
        System::{Com::*, JobObjects::*, LibraryLoader::GetModuleHandleW, Threading::*},
        UI::{Accessibility::*, Controls::*, Shell::*, WindowsAndMessaging::*},
    },
    core::{GUID, PCWSTR, PWSTR, w},
};

fn wide(text: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    text.as_ref().encode_wide().chain(Some(0)).collect()
}

struct Handle(HANDLE);
// These owned kernel handles can be used and closed on any thread.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

pub struct Instance {
    _mutex: Handle,
    open: Handle,
    pub first: bool,
}
impl Instance {
    pub fn acquire() -> Result<Self> {
        unsafe {
            let mutex = Handle(CreateMutexW(None, false, w!("Local\\Flashbang.Frontend"))?);
            let first = GetLastError() != ERROR_ALREADY_EXISTS;
            let open = Handle(CreateEventW(
                None,
                false,
                false,
                w!("Local\\Flashbang.Frontend.Open"),
            )?);
            Ok(Self {
                _mutex: mutex,
                open,
                first,
            })
        }
    }
    pub fn activate(&self) {
        unsafe {
            if let Ok(window) = FindWindowW(w!("FlashbangTray"), None) {
                let mut pid = 0;
                GetWindowThreadProcessId(window, Some(&mut pid));
                let _ = AllowSetForegroundWindow(pid);
            }
            let _ = SetEvent(self.open.0);
        }
    }
    pub fn requested(&self) -> bool {
        unsafe { WaitForSingleObject(self.open.0, 0) == WAIT_OBJECT_0 }
    }
}

pub struct Child {
    process: Handle,
    job: Handle,
    pub pid: u32,
}
impl Child {
    pub fn spawn(command: &[String], cwd: &Path, log: &File) -> Result<Self> {
        unsafe {
            let job = Handle(CreateJobObjectW(None, None)?);
            let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                job.0,
                JobObjectExtendedLimitInformation,
                &limits as *const _ as _,
                size_of_val(&limits) as u32,
            )?;
            let null = File::open("NUL")?;
            let duplicate = |file: &File| -> Result<Handle> {
                let mut handle = HANDLE::default();
                DuplicateHandle(
                    GetCurrentProcess(),
                    HANDLE(file.as_raw_handle()),
                    GetCurrentProcess(),
                    &mut handle,
                    0,
                    true,
                    DUPLICATE_SAME_ACCESS,
                )?;
                Ok(Handle(handle))
            };
            let (input, output) = (duplicate(&null)?, duplicate(log)?);
            let handles = [input.0, output.0];
            let jobs = [job.0];
            let mut size = 0;
            let _ = InitializeProcThreadAttributeList(None, 2, None, &mut size);
            let mut storage = vec![0usize; size.div_ceil(size_of::<usize>())];
            let attributes = LPPROC_THREAD_ATTRIBUTE_LIST(storage.as_mut_ptr().cast());
            InitializeProcThreadAttributeList(Some(attributes), 2, None, &mut size)?;
            let create = || -> Result<PROCESS_INFORMATION> {
                UpdateProcThreadAttribute(
                    attributes,
                    0,
                    PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                    Some(handles.as_ptr().cast()),
                    size_of_val(&handles),
                    None,
                    None,
                )?;
                UpdateProcThreadAttribute(
                    attributes,
                    0,
                    PROC_THREAD_ATTRIBUTE_JOB_LIST as usize,
                    Some(jobs.as_ptr().cast()),
                    size_of_val(&jobs),
                    None,
                    None,
                )?;
                let mut startup = STARTUPINFOEXW::default();
                startup.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
                startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
                startup.StartupInfo.hStdInput = input.0;
                startup.StartupInfo.hStdOutput = output.0;
                startup.StartupInfo.hStdError = output.0;
                startup.lpAttributeList = attributes;
                let mut line = wide(
                    command
                        .iter()
                        .map(|s| quote(s))
                        .collect::<Vec<_>>()
                        .join(" "),
                );
                let mut info = PROCESS_INFORMATION::default();
                CreateProcessW(
                    None,
                    Some(PWSTR(line.as_mut_ptr())),
                    None,
                    None,
                    true,
                    CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
                    None,
                    PCWSTR(wide(cwd).as_ptr()),
                    &startup.StartupInfo,
                    &mut info,
                )?;
                Ok(info)
            };
            let info = create();
            DeleteProcThreadAttributeList(attributes);
            let info = info?;
            let _ = CloseHandle(info.hThread);
            Ok(Self {
                process: Handle(info.hProcess),
                job,
                pid: info.dwProcessId,
            })
        }
    }
    pub fn poll(&mut self) -> Result<Option<u32>> {
        unsafe {
            if WaitForSingleObject(self.process.0, 0) == WAIT_TIMEOUT {
                return Ok(None);
            }
            let mut code = 0;
            GetExitCodeProcess(self.process.0, &mut code)?;
            Ok(Some(code))
        }
    }
}
impl Drop for Child {
    fn drop(&mut self) {
        unsafe {
            let _ = TerminateJobObject(self.job.0, 1);
            WaitForSingleObject(self.process.0, INFINITE);
        }
    }
}

fn quote(argument: &str) -> String {
    let mut out = String::from("\"");
    let mut slashes = 0;
    for c in argument.chars() {
        if c == '\\' {
            slashes += 1;
            continue;
        }
        out.push_str(&"\\".repeat(if c == '"' { slashes * 2 + 1 } else { slashes }));
        out.push(c);
        slashes = 0;
    }
    out.push_str(&"\\".repeat(slashes * 2));
    out.push('"');
    out
}

// A browser window's title is its active tab's, so a dashboard that is some window's active tab is found at once;
// otherwise the browsers' tab strips are searched (their pages are not), for at most SEARCH, then a new tab opens
pub fn open_dashboard(url: &str) {
    unsafe {
        if let Some((window, ..)) = top_windows().into_iter().find(|w| w.2.starts_with("Flashbang Dashboard")) {
            raise(window);
            return;
        }
        let initialized = CoInitializeEx(None, COINIT_MULTITHREADED).is_ok();
        if !activate_tab().unwrap_or(false) {
            ShellExecuteW(
                None,
                w!("open"),
                PCWSTR(wide(url).as_ptr()),
                None,
                None,
                SW_SHOWNORMAL,
            );
        }
        if initialized {
            CoUninitialize();
        }
    }
}

const SEARCH: Duration = Duration::from_millis(1500);
const BROWSERS: [&str; 11] = [
    "chrome.exe", "msedge.exe", "brave.exe", "vivaldi.exe", "opera.exe", "chromium.exe", "thorium.exe",
    "firefox.exe", "librewolf.exe", "waterfox.exe", "floorp.exe",
];

// the visible top-level windows: (window, class, title)
fn top_windows() -> Vec<(HWND, String, String)> {
    unsafe extern "system" fn each(window: HWND, list: LPARAM) -> windows::core::BOOL {
        unsafe {
            if IsWindowVisible(window).as_bool() {
                let (mut class, mut title) = ([0u16; 64], [0u16; 512]);
                let c = GetClassNameW(window, &mut class).max(0) as usize;
                let t = GetWindowTextW(window, &mut title).max(0) as usize;
                (*(list.0 as *mut Vec<(HWND, String, String)>)).push((
                    window,
                    String::from_utf16_lossy(&class[..c]),
                    String::from_utf16_lossy(&title[..t]),
                ));
            }
        }
        TRUE
    }
    let mut list = Vec::new();
    unsafe {
        let _ = EnumWindows(Some(each), LPARAM(&mut list as *mut Vec<_> as isize));
    }
    list
}

// a web browser's window, not another app built on Chromium (VS Code, chat apps)
fn browser(window: HWND) -> bool {
    unsafe {
        let mut pid = 0;
        GetWindowThreadProcessId(window, Some(&mut pid));
        let Ok(process) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return false;
        };
        let process = Handle(process);
        let mut name = [0u16; 1024];
        let mut size = name.len() as u32;
        if QueryFullProcessImageNameW(process.0, PROCESS_NAME_WIN32, PWSTR(name.as_mut_ptr()), &mut size).is_err() {
            return false;
        }
        let path = String::from_utf16_lossy(&name[..size as usize]).to_lowercase();
        let exe = path.rsplit('\\').next().unwrap_or("");
        BROWSERS.contains(&exe)
    }
}

unsafe fn raise(window: HWND) {
    unsafe {
        if IsIconic(window).as_bool() {
            let _ = ShowWindowAsync(window, SW_RESTORE);
        }
        let _ = SetForegroundWindow(window);
    }
}

unsafe fn activate_tab() -> Result<bool> {
    unsafe {
        let start = Instant::now();
        let automation: IUIAutomation2 =
            CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)?;
        automation.SetConnectionTimeout(1000)?;
        automation.SetTransactionTimeout(1000)?;
        let walker = automation.ControlViewWalker()?;
        for (window, class, _) in top_windows() {
            if start.elapsed() > SEARCH {
                break;
            }
            if !(class.starts_with("Chrome_WidgetWin") || class == "MozillaWindowClass") || !browser(window) {
                continue;
            }
            let Ok(root) = automation.ElementFromHandle(window) else {
                continue;
            };
            if let Some(tab) = find_tab(&walker, &root, 0, start) {
                let pattern: IUIAutomationSelectionItemPattern =
                    tab.GetCurrentPatternAs(UIA_SelectionItemPatternId)?;
                pattern.Select()?;
                raise(window);
                return Ok(true);
            }
        }
        Ok(false)
    }
}

// a tab named like the dashboard among the browser's own controls (a page is a document: not entered)
unsafe fn find_tab(
    walker: &IUIAutomationTreeWalker,
    parent: &IUIAutomationElement,
    depth: u32,
    start: Instant,
) -> Option<IUIAutomationElement> {
    unsafe {
        let mut child = walker.GetFirstChildElement(parent).ok();
        while let Some(element) = child {
            if start.elapsed() > SEARCH {
                return None;
            }
            let kind = element.CurrentControlType().unwrap_or(UIA_DocumentControlTypeId);
            if kind == UIA_TabItemControlTypeId {
                if element
                    .CurrentName()
                    .is_ok_and(|name| name.to_string().starts_with("Flashbang Dashboard"))
                {
                    return Some(element);
                }
            } else if kind != UIA_DocumentControlTypeId && depth < 16 {
                if let Some(tab) = find_tab(walker, &element, depth + 1, start) {
                    return Some(tab);
                }
            }
            child = walker.GetNextSiblingElement(&element).ok();
        }
        None
    }
}

const HISTORY: usize = 41; // graph samples: 10 s at the front end's 4 a second
const CLIENT: (i32, i32) = (560, 360);
const SERIES: [u32; 3] = [0x5cc8ff, 0xf5a34a, 0xc39bff]; // tokens / s, expert cache hits, MTP drafts kept

#[derive(Default)]
struct Status {
    loaded: Vec<String>,         // the packages: a language model's, an image model's
    text: String,                // the models and their state
    detail: String,              // streams and step time, or what to do
    live: Option<[f32; 3]>,      // serving: tokens / s, expert cache hits %, MTP drafts kept % (NaN: none)
    history: VecDeque<[f32; 3]>, // the last 10 s of those, oldest first
    progress: Option<(String, f32, String)>, // a download: its title, the share done, the bytes, rate and time left
    hint: String,                // with nothing installed: the package to start with
}
struct TrayWindow {
    sender: mpsc::UnboundedSender<Action>,
    status: Arc<Mutex<Status>>,
    icon: HICON,
    logo: HICON,
    taskbar: u32,
    font: HFONT,
    bold: HFONT,
    big: HFONT,
    small: HFONT,
    background: HBRUSH,
    topmost: Cell<bool>,
    opening: Cell<bool>,
    launched: Cell<bool>,
    cursor_until: Cell<Instant>,
}
pub struct Tray {
    hwnd: usize,
    status: Arc<Mutex<Status>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Tray {
    pub fn new(sender: mpsc::UnboundedSender<Action>) -> Result<Self> {
        let status = Arc::new(Mutex::new(Status {
            loaded: Vec::new(),
            text: "No model loaded".into(),
            detail: "Select a model from the tray menu".into(),
            ..Default::default()
        }));
        let shared = status.clone();
        let (ready, wait) = std::sync::mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("system tray".into())
            .spawn(move || unsafe {
                let result = create_window(sender, shared);
                match result {
                    Ok((window, state)) => {
                        let _ = ready.send(Ok(window.0 as usize));
                        let mut message = MSG::default();
                        while GetMessageW(&mut message, None, 0, 0).as_bool() {
                            let _ = TranslateMessage(&message);
                            DispatchMessageW(&message);
                        }
                        drop(state);
                    }
                    Err(error) => {
                        let _ = ready.send(Err(error.to_string()));
                    }
                }
            })?;
        match wait.recv()? {
            Ok(hwnd) => Ok(Self {
                hwnd,
                status,
                thread: Some(thread),
            }),
            Err(error) => {
                let _ = thread.join();
                bail!(error)
            }
        }
    }
    // every 250 ms: the state, and while serving a sample for the graph
    pub fn update(&self, loaded: Vec<String>, text: &str, detail: &str, sample: Option<[f32; 3]>) {
        let mut status = self.status.lock().unwrap();
        let tip = status.text != text;
        if !tip && sample.is_none() && status.live.is_none() && status.loaded == loaded && status.detail == detail {
            return;
        }
        status.loaded = loaded;
        status.text = text.to_owned();
        status.detail = detail.to_owned();
        status.live = sample;
        match sample {
            Some(s) => {
                status.history.push_back(s);
                if status.history.len() > HISTORY {
                    status.history.pop_front();
                }
            }
            None => status.history.clear(),
        }
        unsafe {
            let _ = PostMessageW(Some(HWND(self.hwnd as _)), WM_APP + 1, WPARAM(tip as usize), LPARAM(0));
        }
    }
    // a download in flight (none: no bar), and what to suggest while nothing is installed
    pub fn progress(&self, progress: Option<(String, f32, String)>, hint: String) {
        let mut status = self.status.lock().unwrap();
        if status.progress == progress && status.hint == hint {
            return;
        }
        status.progress = progress;
        status.hint = hint;
        unsafe {
            let _ = PostMessageW(Some(HWND(self.hwnd as _)), WM_APP + 1, WPARAM(0), LPARAM(0));
        }
    }
    pub fn show(&self) {
        unsafe {
            let _ = PostMessageW(Some(HWND(self.hwnd as _)), WM_APP + 3, WPARAM(0), LPARAM(0));
        }
    }
    pub fn dashboard_ready(&self) {
        unsafe {
            let _ = PostMessageW(Some(HWND(self.hwnd as _)), WM_APP + 4, WPARAM(0), LPARAM(0));
        }
    }
}
impl Drop for Tray {
    fn drop(&mut self) {
        unsafe {
            let _ = PostMessageW(Some(HWND(self.hwnd as _)), WM_APP + 2, WPARAM(0), LPARAM(0));
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

unsafe fn create_window(
    sender: mpsc::UnboundedSender<Action>,
    status: Arc<Mutex<Status>>,
) -> Result<(HWND, Box<TrayWindow>)> {
    unsafe {
        let instance = HINSTANCE(GetModuleHandleW(None)?.0);
        let class = WNDCLASSW {
            hInstance: instance,
            lpszClassName: w!("FlashbangTray"),
            lpfnWndProc: Some(window_proc),
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassW(&class);
        let bytes = include_bytes!("../../flashbang.ico");
        let length = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
        let offset = u32::from_le_bytes(bytes[18..22].try_into().unwrap()) as usize;
        let icon = CreateIconFromResourceEx(
            &bytes[offset..offset + length],
            true,
            0x30000,
            32,
            32,
            LR_DEFAULTCOLOR,
        )?;
        let font = |height: i32, weight: i32| {
            CreateFontW(
                -height,
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                CLEARTYPE_QUALITY,
                DEFAULT_PITCH.0 as u32,
                w!("Segoe UI"),
            )
        };
        let mut state = Box::new(TrayWindow {
            sender,
            status,
            icon,
            logo: icon_of(bytes, 48)?,
            taskbar: RegisterWindowMessageW(w!("TaskbarCreated")),
            font: font(15, 400),
            bold: font(15, 600),
            big: font(30, 600),
            small: font(12, 400),
            background: CreateSolidBrush(rgb(BACKGROUND)),
            topmost: Cell::new(false),
            opening: Cell::new(false),
            launched: Cell::new(false),
            cursor_until: Cell::new(Instant::now()),
        });
        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN;
        let mut frame = RECT {
            left: 0,
            top: 0,
            right: CLIENT.0,
            bottom: CLIENT.1,
        };
        AdjustWindowRectEx(&mut frame, style, false, WINDOW_EX_STYLE::default())?;
        let window = CreateWindowExW(
            WINDOW_EX_STYLE::default(),
            w!("FlashbangTray"),
            w!("Flashbang status"),
            style,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            frame.right - frame.left,
            frame.bottom - frame.top,
            None,
            None,
            Some(instance),
            None,
        )?;
        SetWindowLongPtrW(
            window,
            GWLP_USERDATA,
            (&mut *state as *mut TrayWindow) as isize,
        );
        let dark = 1i32; // a dark title bar to match
        let _ = DwmSetWindowAttribute(
            window,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            &dark as *const i32 as _,
            4,
        );
        // the buttons: the model menu (102), the dashboard (100)
        for (id, text, x, w) in [(102, w!("Model"), 20, 150), (100, w!("Open dashboard"), 182, CLIENT.0 - 202)] {
            CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                w!("BUTTON"),
                text,
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_OWNERDRAW as u32),
                x,
                CLIENT.1 - 52,
                w,
                36,
                Some(window),
                Some(HMENU(id as _)),
                Some(instance),
                None,
            )?;
        }
        SendMessageW(
            window,
            WM_SETICON,
            Some(WPARAM(ICON_SMALL as usize)),
            Some(LPARAM(icon.0 as isize)),
        );
        // an icon a killed instance left behind (no exit handler runs then) goes first, by its GUID; without GUIDs
        // (the add failed) the icon is the window's, as before
        let ghost = NOTIFYICONDATAW {
            cbSize: size_of::<NOTIFYICONDATAW>() as u32,
            uFlags: NIF_GUID,
            guidItem: tray_guid(),
            ..Default::default()
        };
        let _ = Shell_NotifyIconW(NIM_DELETE, &ghost);
        if !notify(window, &state, NIM_ADD) {
            TRAY_GUID.store(false, Ordering::Relaxed);
            notify(window, &state, NIM_ADD);
        }
        Ok((window, state))
    }
}

// the icon's GUID, from this executable's path (Windows ties an icon's GUID to its binary's path): a later start of the
// same binary deletes the icon a killed one left
static TRAY_GUID: AtomicBool = AtomicBool::new(true);
fn tray_guid() -> GUID {
    static GUID_OF_PATH: OnceLock<GUID> = OnceLock::new();
    *GUID_OF_PATH.get_or_init(|| {
        let path = std::env::current_exe().map(|p| p.to_string_lossy().to_lowercase()).unwrap_or_default();
        let (mut a, mut b) = (0xcbf29ce484222325u64, 0x84222325cbf29ce4u64);
        for byte in path.bytes() {
            a = (a ^ byte as u64).wrapping_mul(0x100000001b3);
            b = (b ^ byte as u64).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(29);
        }
        GUID::from_u128((a as u128) << 64 | b as u128)
    })
}

unsafe fn notify(window: HWND, state: &TrayWindow, operation: NOTIFY_ICON_MESSAGE) -> bool {
    unsafe {
        let guid = TRAY_GUID.load(Ordering::Relaxed);
        let mut data = NOTIFYICONDATAW {
            cbSize: size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: window,
            uID: 1,
            uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP | if guid { NIF_GUID } else { NOTIFY_ICON_DATA_FLAGS(0) },
            uCallbackMessage: WM_APP,
            hIcon: state.icon,
            guidItem: if guid { tray_guid() } else { GUID::zeroed() },
            ..Default::default()
        };
        for (dst, src) in data
            .szTip
            .iter_mut()
            .take(127)
            .zip(format!("Flashbang — {}", state.status.lock().unwrap().text).encode_utf16())
        {
            *dst = src;
        }
        Shell_NotifyIconW(operation, &data).as_bool()
    }
}

unsafe fn menu(window: HWND, state: &TrayWindow) -> Result<()> {
    unsafe {
        let menu = CreatePopupMenu()?;
        let status = state.status.lock().unwrap();
        AppendMenuW(
            menu,
            MF_STRING | MF_GRAYED,
            0,
            PCWSTR(wide(&status.text).as_ptr()),
        )?;
        AppendMenuW(menu, MF_STRING, 4, w!("Show status"))?;
        AppendMenuW(menu, MF_STRING, 1, w!("Dashboard..."))?;
        AppendMenuW(menu, MF_SEPARATOR, 0, None)?;
        // the packages that have loaded here, then the dashboard's Model page for the others
        let known = known();
        for (i, package) in known.iter().enumerate() {
            let mut flags = MF_STRING;
            if status.loaded.contains(&package.key) {
                flags |= MF_CHECKED;
            }
            AppendMenuW(
                menu,
                flags,
                10 + i,
                PCWSTR(wide(format!("Load {}", package.name())).as_ptr()),
            )?;
        }
        AppendMenuW(menu, MF_STRING, 5, w!("Load model..."))?;
        // the models loaded, each with its item (with none: one, grayed)
        let images = |key: &String| crate::engine::package(key).is_some_and(|p| p.model.image);
        let image = status.loaded.iter().any(images);
        if !image || status.loaded.len() > 1 {
            let flags = if status.loaded.is_empty() { MF_GRAYED } else { MENU_ITEM_FLAGS(0) };
            AppendMenuW(menu, MF_STRING | flags, 2, w!("Unload model"))?;
        }
        if image {
            AppendMenuW(menu, MF_STRING, 8, w!("Unload image model"))?;
        }
        AppendMenuW(menu, MF_SEPARATOR, 0, None)?;
        if let Some(r) = crate::update::available() {
            AppendMenuW(menu, MF_STRING, 7, PCWSTR(wide(format!("Update to Flashbang {}", r.version)).as_ptr()))?;
        }
        AppendMenuW(menu, MF_STRING, 3, w!("Quit Flashbang"))?;
        drop(status);
        let _ = SetForegroundWindow(window);
        let mut point = POINT::default();
        GetCursorPos(&mut point)?;
        let command = TrackPopupMenu(
            menu,
            TPM_RETURNCMD | TPM_RIGHTBUTTON,
            point.x,
            point.y,
            None,
            window,
            None,
        )
        .0;
        let _ = PostMessageW(Some(window), WM_NULL, WPARAM(0), LPARAM(0));
        DestroyMenu(menu)?;
        let action = match command {
            1 => {
                open_browser(window, state);
                None
            }
            4 => Some(Action::Open),
            5 => Some(Action::Models),
            2 => Some(Action::Unload { image: false }),
            8 => Some(Action::Unload { image: true }),
            3 => Some(Action::Quit),
            7 => Some(Action::Update),
            c if c >= 10 && ((c - 10) as usize) < known.len() => {
                Some(Action::Load(known[(c - 10) as usize].key.clone()))
            }
            _ => None,
        };
        if let Some(action) = action {
            let _ = state.sender.send(action);
        }
        Ok(())
    }
}

// the installed packages that have loaded here, for the menus' Load items
fn known() -> Vec<crate::engine::Package> {
    let keys = crate::engine::loaded_before();
    crate::engine::packages().into_iter().filter(|p| p.path.is_file() && keys.contains(&p.key)).collect()
}

// the Model button's menu, above it: load a package that has loaded here, the Model page, cancel the download; with
// nothing else to offer the button opens the Model page
unsafe fn model_menu(window: HWND, state: &TrayWindow) -> Result<()> {
    unsafe {
        let status = state.status.lock().unwrap();
        let known = known();
        let downloading = status.progress.is_some();
        if known.is_empty() && !downloading {
            let _ = state.sender.send(Action::Models);
            return Ok(());
        }
        let menu = CreatePopupMenu()?;
        for (i, p) in known.iter().enumerate() {
            let loaded = status.loaded.contains(&p.key);
            let flags = MF_STRING | if loaded { MF_CHECKED } else { MENU_ITEM_FLAGS(0) };
            AppendMenuW(menu, flags, 10 + i, PCWSTR(wide(format!("Load {}", p.name())).as_ptr()))?;
        }
        AppendMenuW(menu, MF_STRING, 6, w!("Load model..."))?;
        if downloading {
            AppendMenuW(menu, MF_SEPARATOR, 0, None)?;
            AppendMenuW(menu, MF_STRING, 5, w!("Cancel the download"))?;
        }
        drop(status);
        let mut r = RECT::default();
        GetWindowRect(GetDlgItem(Some(window), 102)?, &mut r)?;
        let command = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_BOTTOMALIGN, r.left, r.top, None, window, None).0;
        DestroyMenu(menu)?;
        let action = match command {
            5 => Some(Action::Cancel),
            6 => Some(Action::Models),
            c if c >= 10 && ((c - 10) as usize) < known.len() => {
                Some(Action::Load(known[(c - 10) as usize].key.clone()))
            }
            _ => None,
        };
        if let Some(action) = action {
            let _ = state.sender.send(action);
        }
        Ok(())
    }
}

// a folder from the shell's dialog, opened at start (None: cancelled)
pub fn pick_folder(start: &Path) -> Option<PathBuf> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).ok()?;
        let options = dialog.GetOptions().ok()?;
        dialog.SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM).ok()?;
        let _ = dialog.SetTitle(w!("Flashbang: a folder"));
        if let Ok(item) = SHCreateItemFromParsingName::<_, _, IShellItem>(PCWSTR(wide(start).as_ptr()), None::<&IBindCtx>) {
            let _ = dialog.SetFolder(&item);
        }
        dialog.Show(None).ok()?;
        let name = dialog.GetResult().ok()?.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
        let path = name.to_string().ok().map(PathBuf::from);
        CoTaskMemFree(Some(name.0 as _));
        path
    }
}

unsafe fn open_browser(window: HWND, state: &TrayWindow) {
    if state.opening.replace(true) {
        return;
    }
    state.launched.set(false);
    state
        .cursor_until
        .set(Instant::now() + Duration::from_millis(500));
    unsafe {
        SetCursor(LoadCursorW(None, IDC_APPSTARTING).ok());
        SetTimer(Some(window), 1, 50, None);
    }
    let _ = state.sender.send(Action::Dashboard);
}

// on top: no frame; the client area keeps its size and place either way
unsafe fn set_topmost(window: HWND, state: &TrayWindow) {
    let top = !state.topmost.get();
    state.topmost.set(top);
    unsafe {
        let mut client = RECT::default();
        let _ = GetClientRect(window, &mut client);
        let mut origin = POINT::default();
        let _ = ClientToScreen(window, &mut origin);
        let mut style = GetWindowLongPtrW(window, GWL_STYLE) as u32;
        if top {
            style &= !(WS_CAPTION.0 | WS_SYSMENU.0 | WS_MINIMIZEBOX.0);
            style |= WS_POPUP.0;
        } else {
            style &= !WS_POPUP.0;
            style |= WS_CAPTION.0 | WS_SYSMENU.0 | WS_MINIMIZEBOX.0;
        }
        SetWindowLongPtrW(window, GWL_STYLE, style as isize);
        let mut frame = RECT {
            left: origin.x,
            top: origin.y,
            right: origin.x + client.right,
            bottom: origin.y + client.bottom,
        };
        let extended = WINDOW_EX_STYLE(GetWindowLongPtrW(window, GWL_EXSTYLE) as u32);
        let _ = AdjustWindowRectEx(&mut frame, WINDOW_STYLE(style), false, extended);
        let _ = SetWindowPos(
            window,
            Some(if top { HWND_TOPMOST } else { HWND_NOTOPMOST }),
            frame.left,
            frame.top,
            frame.right - frame.left,
            frame.bottom - frame.top,
            SWP_FRAMECHANGED | SWP_NOACTIVATE,
        );
        let _ = InvalidateRect(Some(window), None, false);
    }
}

unsafe fn status_menu(window: HWND, state: &TrayWindow) -> Result<()> {
    unsafe {
        let menu = CreatePopupMenu()?;
        AppendMenuW(
            menu,
            MF_STRING
                | if state.topmost.get() {
                    MF_CHECKED
                } else {
                    MENU_ITEM_FLAGS(0)
                },
            1,
            w!("Always on top"),
        )?;
        AppendMenuW(menu, MF_STRING, 2, w!("Hide to tray"))?;
        let mut point = POINT::default();
        GetCursorPos(&mut point)?;
        let command = TrackPopupMenu(
            menu,
            TPM_RETURNCMD | TPM_RIGHTBUTTON,
            point.x,
            point.y,
            None,
            window,
            None,
        )
        .0;
        DestroyMenu(menu)?;
        if command == 1 {
            SendMessageW(window, WM_COMMAND, Some(WPARAM(101)), Some(LPARAM(0)));
        } else if command == 2 {
            let _ = ShowWindow(window, SW_HIDE);
        }
        Ok(())
    }
}

const BACKGROUND: u32 = 0x0a1226;
const GLYPHS: [(char, [&str; 7]); 8] = [
    // the dashboard's LED wordmark, 5 x 7
    ('f', ["..##.", ".#...", "####.", ".#...", ".#...", ".#...", ".#..."]),
    ('l', [".##..", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."]),
    ('a', [".....", ".....", ".###.", "....#", ".####", "#...#", ".####"]),
    ('s', [".....", ".....", ".####", "#....", ".###.", "....#", "####."]),
    ('h', ["#....", "#....", "#.##.", "##..#", "#...#", "#...#", "#...#"]),
    ('b', ["#....", "#....", "#.##.", "##..#", "#...#", "#...#", "####."]),
    ('n', [".....", ".....", "#.##.", "##..#", "#...#", "#...#", "#...#"]),
    ('g', [".....", ".####", "#...#", "#...#", ".####", "....#", ".###."]),
];

// 0xRRGGBB
fn rgb(c: u32) -> COLORREF {
    COLORREF((c >> 16 & 0xff) | (c & 0xff00) | (c & 0xff) << 16)
}

fn rect(left: i32, top: i32, right: i32, bottom: i32) -> RECT {
    RECT {
        left,
        top,
        right,
        bottom,
    }
}

// the icon file's image of this width (one of its PNG entries)
fn icon_of(bytes: &[u8], size: i32) -> Result<HICON> {
    let entry = (0..u16::from_le_bytes([bytes[4], bytes[5]]) as usize)
        .map(|i| &bytes[6 + 16 * i..22 + 16 * i])
        .find(|e| e[0] as i32 == size)
        .unwrap_or(&bytes[6..22]);
    let length = u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize;
    let offset = u32::from_le_bytes(entry[12..16].try_into().unwrap()) as usize;
    Ok(unsafe {
        CreateIconFromResourceEx(
            &bytes[offset..offset + length],
            true,
            0x30000,
            size,
            size,
            LR_DEFAULTCOLOR,
        )?
    })
}

// a round number at or above v (at least 10)
fn nice(v: f32) -> f32 {
    let e = 10f32.powf(v.max(10.).log10().floor());
    [1., 2., 5., 10.]
        .into_iter()
        .map(|m| m * e)
        .find(|&x| x >= v)
        .unwrap_or(10. * e)
}

unsafe fn fill(dc: HDC, r: RECT, color: u32) {
    unsafe {
        let brush = CreateSolidBrush(rgb(color));
        FillRect(dc, &r, brush);
        let _ = DeleteObject(brush.into());
    }
}

unsafe fn rounded(dc: HDC, r: RECT, color: u32, edge: u32, radius: i32) {
    unsafe {
        let (brush, pen) = (CreateSolidBrush(rgb(color)), CreatePen(PS_SOLID, 1, rgb(edge)));
        let (b, p) = (SelectObject(dc, brush.into()), SelectObject(dc, pen.into()));
        let _ = RoundRect(dc, r.left, r.top, r.right, r.bottom, radius, radius);
        SelectObject(dc, b);
        SelectObject(dc, p);
        let _ = DeleteObject(brush.into());
        let _ = DeleteObject(pen.into());
    }
}

unsafe fn label(dc: HDC, text: &str, mut r: RECT, font: HFONT, color: u32, flags: DRAW_TEXT_FORMAT) {
    unsafe {
        SelectObject(dc, font.into());
        SetTextColor(dc, rgb(color));
        let mut text = text.encode_utf16().collect::<Vec<_>>();
        DrawTextW(dc, &mut text, &mut r, flags | DT_NOPREFIX | DT_SINGLELINE | DT_END_ELLIPSIS);
    }
}

unsafe fn wordmark(dc: HDC, x: i32, y: i32, pitch: i32) {
    unsafe {
        let brush = CreateSolidBrush(rgb(0xeaf2ff));
        for (i, ch) in "flashbang".chars().enumerate() {
            let rows = GLYPHS.iter().find(|g| g.0 == ch).unwrap().1;
            for (r, row) in rows.iter().enumerate() {
                for (c, px) in row.bytes().enumerate() {
                    if px == b'#' {
                        let (dx, dy) = (x + (i as i32 * 6 + c as i32) * pitch, y + r as i32 * pitch);
                        FillRect(dc, &rect(dx, dy, dx + pitch - 1, dy + pitch - 1), brush);
                    }
                }
            }
        }
        let _ = DeleteObject(brush.into());
    }
}

// drawn off screen, then copied: no flicker at four updates a second
unsafe fn paint_status(window: HWND, state: &TrayWindow) {
    unsafe {
        let mut paint = PAINTSTRUCT::default();
        let screen = BeginPaint(window, &mut paint);
        let mut client = RECT::default();
        let _ = GetClientRect(window, &mut client);
        let (w, h) = (client.right, client.bottom);
        let dc = CreateCompatibleDC(Some(screen));
        let bitmap = CreateCompatibleBitmap(screen, w, h);
        let old_bitmap = SelectObject(dc, bitmap.into());
        let old_font = SelectObject(dc, state.font.into());
        SetBkMode(dc, TRANSPARENT);
        FillRect(dc, &client, state.background);
        let status = state.status.lock().unwrap();

        // the header: the logo, the name, the model and its state
        fill(dc, rect(0, 0, w, 76), 0x071029);
        fill(dc, rect(0, 76, w, 77), 0x1c2a4d);
        let _ = DrawIconEx(dc, 18, 14, state.logo, 48, 48, 0, None, DI_NORMAL);
        wordmark(dc, 80, 16, 3);
        let dot = if status.live.is_some() {
            0x22c55e
        } else if status.text.starts_with("Loading") {
            0xfab219
        } else if !status.loaded.is_empty() {
            0xd03b3b
        } else {
            0x7d8aab
        };
        rounded(dc, rect(81, 51, 90, 60), dot, dot, 9);
        label(dc, &status.text, rect(98, 44, w - 20, 66), state.font, 0xa9b6d3, DT_LEFT | DT_VCENTER);

        // the tiles: the latest of each series, in its line's color
        let tw = (w - 40 - 24) / 3;
        for (i, name) in ["TOKENS / S", "EXPERT CACHE HITS", "MTP DRAFTS KEPT"].iter().enumerate() {
            let x = 20 + i as i32 * (tw + 12);
            rounded(dc, rect(x, 90, x + tw, 150), 0x101c38, 0x1c2a4d, 10);
            fill(dc, rect(x + 1, 102, x + 4, 138), SERIES[i]);
            label(dc, name, rect(x + 14, 96, x + tw - 8, 112), state.small, 0x7d8aab, DT_LEFT);
            let v = status.live.map(|l| l[i]).filter(|v| v.is_finite());
            let text = match (i, v) {
                (_, None) => "—".to_owned(),
                (0, Some(v)) => format!("{v:.1}"),
                (_, Some(v)) => format!("{v:.0}%"),
            };
            let color = if v.is_some() { SERIES[i] } else { 0x4a5878 };
            label(dc, &text, rect(x + 14, 110, x + tw - 8, 146), state.big, color, DT_LEFT | DT_VCENTER);
        }

        // the graph: 10 s of each series, tokens / s on its own scale, the rates over 0-100%
        let g = rect(20, 162, w - 20, 262);
        rounded(dc, g, 0x08101f, 0x1c2a4d, 10);
        let p = rect(g.left + 10, g.top + 22, g.right - 10, g.bottom - 8);
        let grid = CreatePen(PS_DOT, 1, rgb(0x22335e));
        let old_pen = SelectObject(dc, grid.into());
        for f in 0..if status.history.is_empty() { 0 } else { 3 } {
            let y = p.top + (p.bottom - p.top) * f / 2;
            let _ = MoveToEx(dc, p.left, y, None);
            let _ = LineTo(dc, p.right, y);
        }
        SelectObject(dc, old_pen);
        let _ = DeleteObject(grid.into());
        if let Some((title, f, text)) = status.progress.as_ref().filter(|_| status.history.is_empty()) {
            // a download: its title, a bar and how far it has to go
            let (x0, x1) = (g.left + 18, g.right - 18);
            label(dc, title, rect(x0, g.top + 14, x1, g.top + 34), state.bold, 0xe6ecfa, DT_LEFT | DT_VCENTER);
            let bar = rect(x0, g.top + 44, x1, g.top + 58);
            rounded(dc, bar, 0x16244a, 0x22335e, 12);
            let w = ((x1 - x0) as f32 * f.clamp(0., 1.)).round() as i32;
            if w >= 12 {
                rounded(dc, rect(x0, bar.top, x0 + w, bar.bottom), 0x3d8bff, 0x7cc4ff, 12);
            }
            label(dc, text, rect(x0, g.top + 66, x1, g.top + 88), state.font, 0xa9b6d3, DT_LEFT | DT_VCENTER);
        } else if status.history.is_empty() {
            // a hint (a sentence a line) or what to do
            let text = if status.hint.is_empty() { status.detail.as_str() } else { status.hint.as_str() };
            let (first, rest) = text.split_once(". ").map(|(a, b)| (format!("{a}."), b)).unwrap_or((text.to_owned(), ""));
            let mid = (g.top + g.bottom) / 2;
            let one = if rest.is_empty() { rect(g.left + 16, g.top, g.right - 16, g.bottom) } else { rect(g.left + 16, mid - 22, g.right - 16, mid) };
            label(dc, &first, one, state.font, if status.hint.is_empty() { 0x7d8aab } else { 0xa9b6d3 }, DT_CENTER | DT_VCENTER);
            if !rest.is_empty() {
                label(dc, rest, rect(g.left + 16, mid, g.right - 16, mid + 22), state.font, 0x7d8aab, DT_CENTER | DT_VCENTER);
            }
        } else {
            let top = nice(status.history.iter().map(|s| s[0]).filter(|v| v.is_finite()).fold(0., f32::max));
            let head = rect(p.left, g.top + 4, p.right, g.top + 20);
            label(dc, &format!("{top:.0} tokens / s"), head, state.small, SERIES[0], DT_LEFT);
            label(dc, "100%", head, state.small, 0x7d8aab, DT_RIGHT);
            let (n, step) = (status.history.len(), (p.right - p.left) as f32 / (HISTORY - 1) as f32);
            for i in (0..3).rev() {
                let pen = CreatePen(PS_SOLID, 2, rgb(SERIES[i]));
                let old = SelectObject(dc, pen.into());
                let mut line = Vec::new();
                for (k, s) in status.history.iter().enumerate() {
                    if !s[i].is_finite() {
                        if line.len() > 1 {
                            let _ = Polyline(dc, &line);
                        }
                        line.clear();
                        continue;
                    }
                    let f = (s[i] / if i == 0 { top } else { 100. }).clamp(0., 1.);
                    line.push(POINT {
                        x: p.right - ((n - 1 - k) as f32 * step).round() as i32,
                        y: p.bottom - (f * (p.bottom - p.top) as f32).round() as i32,
                    });
                }
                if line.len() > 1 {
                    let _ = Polyline(dc, &line);
                }
                SelectObject(dc, old);
                let _ = DeleteObject(pen.into());
            }
        }
        label(dc, "−10 s", rect(22, 264, 140, 280), state.small, 0x7d8aab, DT_LEFT);
        label(dc, "now", rect(w - 140, 264, w - 22, 280), state.small, 0x7d8aab, DT_RIGHT);
        if status.live.is_some() {
            label(dc, &status.detail, rect(20, 284, w - 20, 302), state.font, 0xa9b6d3, DT_CENTER);
        }
        drop(status);
        if state.topmost.get() {
            // no frame on top: a hairline edge instead
            let edge = CreateSolidBrush(rgb(0x26365e));
            let _ = FrameRect(dc, &client, edge);
            let _ = DeleteObject(edge.into());
        }

        let _ = BitBlt(screen, 0, 0, w, h, Some(dc), 0, 0, SRCCOPY);
        SelectObject(dc, old_font);
        SelectObject(dc, old_bitmap);
        let _ = DeleteObject(bitmap.into());
        let _ = DeleteDC(dc);
        let _ = EndPaint(window, &paint);
    }
}

unsafe fn draw_button(item: &DRAWITEMSTRUCT, state: &TrayWindow) {
    unsafe {
        let (dc, r) = (item.hDC, item.rcItem);
        let pressed = item.itemState.0 & ODS_SELECTED.0 != 0;
        let (color, text, title) = if item.CtlID == 102 {
            (if pressed { 0x16244a } else { 0x1c2a4d }, 0xa9b6d3, "Model  ▾")
        } else {
            (if pressed { 0x2f6fdf } else { 0x3d8bff }, 0xffffff, "Open dashboard")
        };
        let edge = if item.itemState.0 & ODS_FOCUS.0 != 0 { 0xa8c8ff } else { color };
        fill(dc, r, BACKGROUND);
        rounded(dc, r, color, edge, 10);
        SetBkMode(dc, TRANSPARENT);
        label(dc, title, r, state.bold, text, DT_CENTER | DT_VCENTER);
    }
}

unsafe extern "system" fn window_proc(
    window: HWND,
    message: u32,
    wp: WPARAM,
    lp: LPARAM,
) -> LRESULT {
    unsafe {
        let pointer = GetWindowLongPtrW(window, GWLP_USERDATA) as *mut TrayWindow;
        if pointer.is_null() {
            return DefWindowProcW(window, message, wp, lp);
        }
        let state = &*pointer;
        #[cfg(test)]
        if message == WM_APP + 5 {
            return LRESULT(GetCursor().0 as isize);
        }
        if message == WM_APP {
            if lp.0 as u32 == WM_LBUTTONDBLCLK {
                let _ = SetForegroundWindow(window);
                let _ = state.sender.send(Action::Open);
            } else if matches!(lp.0 as u32, WM_RBUTTONUP | WM_CONTEXTMENU) {
                let _ = menu(window, state);
            }
        } else if message == WM_APP + 1 {
            if wp.0 != 0 {
                notify(window, state, NIM_MODIFY);
            }
            if IsWindowVisible(window).as_bool() {
                let _ = InvalidateRect(Some(window), None, false);
            }
        } else if message == state.taskbar {
            notify(window, state, NIM_ADD);
        } else if message == WM_APP + 2 {
            let _ = DestroyWindow(window);
        } else if message == WM_APP + 3 {
            let _ = ShowWindow(window, SW_SHOWNORMAL);
            let _ = SetForegroundWindow(window);
        } else if message == WM_APP + 4 {
            state.launched.set(true);
        } else if message == WM_COMMAND && wp.0 & 0xffff == 100 {
            open_browser(window, state);
        } else if message == WM_COMMAND && wp.0 & 0xffff == 101 {
            set_topmost(window, state);
        } else if message == WM_COMMAND && wp.0 & 0xffff == 102 {
            let _ = model_menu(window, state);
        } else if message == WM_TIMER && wp.0 == 1 {
            if state.launched.get() && Instant::now() >= state.cursor_until.get() {
                state.opening.set(false);
                let _ = KillTimer(Some(window), 1);
                SetCursor(LoadCursorW(None, IDC_ARROW).ok());
            }
        } else if message == WM_SETCURSOR && state.opening.get() {
            SetCursor(LoadCursorW(None, IDC_APPSTARTING).ok());
            return LRESULT(1);
        } else if message == WM_CONTEXTMENU || message == WM_NCRBUTTONUP {
            let _ = status_menu(window, state);
        } else if message == WM_NCHITTEST && state.topmost.get() {
            let mut point = POINT {
                x: lp.0 as i16 as i32,
                y: (lp.0 >> 16) as i16 as i32,
            };
            let _ = ScreenToClient(window, &mut point);
            if ChildWindowFromPointEx(window, point, CWP_SKIPINVISIBLE) != window {
                return LRESULT(HTCLIENT as isize);
            }
            return LRESULT(HTCAPTION as isize);
        } else if message == WM_PAINT {
            paint_status(window, state);
        } else if message == WM_DRAWITEM {
            draw_button(&*(lp.0 as *const DRAWITEMSTRUCT), state);
            return LRESULT(1);
        } else if message == WM_ERASEBKGND {
            return LRESULT(1);
        } else if message == WM_CLOSE {
            let _ = ShowWindow(window, SW_HIDE);
        } else if message == WM_ENDSESSION && wp.0 != 0 {
            notify(window, state, NIM_DELETE);   // logoff or shutdown: the process ends without WM_DESTROY
        } else if message == WM_DESTROY {
            notify(window, state, NIM_DELETE);
            let _ = DestroyIcon(state.icon);
            let _ = DestroyIcon(state.logo);
            let _ = DeleteObject(state.font.into());
            let _ = DeleteObject(state.bold.into());
            let _ = DeleteObject(state.big.into());
            let _ = DeleteObject(state.small.into());
            let _ = DeleteObject(state.background.into());
            PostQuitMessage(0);
        } else {
            return DefWindowProcW(window, message, wp, lp);
        }
        LRESULT(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singleton_activation_and_tray_lifetime() {
        let first = Instance::acquire().unwrap();
        assert!(
            first.first,
            "Stop the desktop host before running lifecycle checks"
        );
        let second = Instance::acquire().unwrap();
        assert!(!second.first);
        second.activate();
        assert!(first.requested());
        assert!(!first.requested());
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let tray = Tray::new(sender).unwrap();
        for i in 0..50 {
            tray.update(
                vec!["qfn-q3".into()],
                "QFN 3.8",
                "1 active · 0 queued · 15.0 ms per step",
                Some([60. + i as f32 % 7., 92., if i % 9 == 0 { f32::NAN } else { 70. }]),
            );
        }
        assert_eq!(tray.status.lock().unwrap().history.len(), HISTORY);
        unsafe {
            let window = FindWindowW(w!("FlashbangTray"), None).unwrap();
            assert_eq!(window.0 as usize, tray.hwnd);
            SendMessageW(window, WM_APP + 3, None, None);
            assert!(IsWindowVisible(window).as_bool());
            let client = || {
                let mut r = RECT::default();
                let _ = GetClientRect(window, &mut r);
                let mut p = POINT::default();
                let _ = ClientToScreen(window, &mut p);
                (p.x, p.y, r.right, r.bottom)
            };
            let before = client();
            assert_eq!((before.2, before.3), CLIENT);
            SendMessageW(window, WM_COMMAND, Some(WPARAM(101)), None);
            assert_eq!(client(), before, "always on top keeps the client area");
            assert_ne!(
                GetWindowLongPtrW(window, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0,
                0
            );
            assert_eq!(
                GetWindowLongPtrW(window, GWL_STYLE) as u32 & WS_CAPTION.0,
                0
            );
            SendMessageW(window, WM_COMMAND, Some(WPARAM(101)), None);
            assert_eq!(
                GetWindowLongPtrW(window, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0,
                0
            );
            assert_eq!(
                GetWindowLongPtrW(window, GWL_STYLE) as u32 & WS_CAPTION.0,
                WS_CAPTION.0
            );
            assert_eq!(client(), before);
            SendMessageW(window, WM_COMMAND, Some(WPARAM(100)), None);
            assert!(matches!(receiver.blocking_recv(), Some(Action::Dashboard)));
            SendMessageW(window, WM_APP + 4, None, None);
            let cursor = || {
                SendMessageW(
                    window,
                    WM_SETCURSOR,
                    Some(WPARAM(window.0 as usize)),
                    Some(LPARAM(HTCLIENT as isize)),
                );
                HCURSOR(SendMessageW(window, WM_APP + 5, None, None).0 as _)
            };
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(cursor(), LoadCursorW(None, IDC_APPSTARTING).unwrap());
            std::thread::sleep(Duration::from_millis(500));
            assert_eq!(cursor(), LoadCursorW(None, IDC_ARROW).unwrap());
            SendMessageW(window, WM_CLOSE, None, None);
            assert!(!IsWindowVisible(window).as_bool());
            assert!(receiver.try_recv().is_err());
            SendMessageW(
                window,
                WM_APP,
                None,
                Some(LPARAM(WM_LBUTTONDBLCLK as isize)),
            );
            assert!(matches!(receiver.blocking_recv(), Some(Action::Open)));
        }
        drop(tray);
        unsafe {
            assert!(FindWindowW(w!("FlashbangTray"), None).is_err());
        }
    }
}

