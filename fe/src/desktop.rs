#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;

#[cfg(unix)]
mod unix {
    use anyhow::{Result, ensure};
    use std::{
        fs::File,
        os::{fd::AsRawFd, unix::process::CommandExt},
        path::Path,
        process::{Command, Stdio},
    };
    pub struct Instance {
        _file: File,
        pub first: bool,
    }
    impl Instance {
        pub fn acquire() -> Result<Self> {
            let path =
                std::env::temp_dir().join(format!("flashbang-{}.lock", unsafe { libc::getuid() }));
            let file = File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)?;
            let first =
                unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0;
            Ok(Self { _file: file, first })
        }
        pub fn activate(&self) {
            open_dashboard(&format!("http://127.0.0.1:{}/", crate::paths::port()));
        }
        pub fn requested(&self) -> bool {
            false
        }
    }
    pub struct Child {
        process: std::process::Child,
        pub pid: u32,
    }
    impl Child {
        pub fn spawn(command: &[String], cwd: &Path, log: &File) -> Result<Self> {
            let parent = std::process::id();
            let mut cmd = Command::new(&command[0]);
            cmd.args(&command[1..])
                .current_dir(cwd)
                .stdin(Stdio::null())
                .stdout(log.try_clone()?)
                .stderr(log.try_clone()?);
            unsafe {
                cmd.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    if libc::getppid() != parent as i32 {
                        return Err(std::io::Error::other("Frontend exited during spawn"));
                    }
                    libc::setsid();
                    Ok(())
                });
            }
            let process = cmd.spawn()?;
            let pid = process.id();
            Ok(Self { process, pid })
        }
        pub fn poll(&mut self) -> Result<Option<u32>> {
            Ok(self
                .process
                .try_wait()?
                .map(|s| s.code().unwrap_or(1) as u32))
        }
    }
    impl Drop for Child {
        fn drop(&mut self) {
            unsafe {
                libc::kill(-(self.pid as i32), libc::SIGKILL);
            }
            let _ = self.process.wait();
        }
    }
    pub fn open_dashboard(url: &str) {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
    pub fn pick_folder(_: &Path) -> Option<std::path::PathBuf> {
        None
    }
    pub struct Tray;
    impl Tray {
        pub fn new(_: tokio::sync::mpsc::UnboundedSender<crate::Action>) -> Result<Self> {
            ensure!(false, "The tray is currently Windows-only");
            Ok(Self)
        }
        pub fn update(&self, _: Vec<String>, _: &str, _: &str, _: Option<[f32; 3]>) {}
        pub fn progress(&self, _: Option<(String, f32, String)>, _: String) {}
        pub fn show(&self) {}
        pub fn dashboard_ready(&self) {}
    }
}
#[cfg(unix)]
pub use unix::*;
