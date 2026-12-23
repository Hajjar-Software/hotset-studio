//! The one long task at a time: a download, `hotset auto`, recording
//! traces or a speed test. Its programs write to a log file the page shows.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;

/// Progress of the running or last task, as the page shows it.
#[derive(Clone, Default, Serialize)]
pub struct Job {
    pub title: String,
    pub step: String,
    pub done: u64,
    pub total: u64,
    pub running: bool,
    pub error: Option<String>,
    #[serde(skip)]
    pub log: PathBuf,
    #[serde(skip)]
    pub cancel: Arc<AtomicBool>,
}

/// Handle the task's thread updates its [`Job`] through.
pub struct Ctx {
    job: Arc<Mutex<Job>>,
    cancel: Arc<AtomicBool>,
    log: PathBuf,
}

impl Ctx {
    /// Starts a task on its own thread; `work` returns why it failed.
    pub fn spawn(
        job: &Arc<Mutex<Job>>,
        title: String,
        log: PathBuf,
        work: impl FnOnce(&Ctx) -> Result<(), String> + Send + 'static,
    ) {
        let cancel = Arc::new(AtomicBool::new(false));
        *job.lock().unwrap() = Job {
            title,
            running: true,
            log: log.clone(),
            cancel: cancel.clone(),
            ..Job::default()
        };
        let ctx = Ctx {
            job: job.clone(),
            cancel,
            log,
        };
        std::thread::spawn(move || {
            let result = work(&ctx);
            let mut job = ctx.job.lock().unwrap();
            job.running = false;
            job.error = result.err();
            if job.error.is_none() {
                job.step = "done".into();
                job.done = job.total;
            }
        });
    }

    /// Names the current step and its progress, `done` of `total`.
    pub fn step(&self, step: impl Into<String>, done: u64, total: u64) {
        let mut job = self.job.lock().unwrap();
        job.step = step.into();
        job.done = done;
        job.total = total;
    }

    /// Fails when the user cancelled.
    pub fn check(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::Relaxed) {
            Err("cancelled".into())
        } else {
            Ok(())
        }
    }

    /// Runs `cmd` with its output appended to the log, stopping it when the
    /// user cancels. While it runs, the size of `grows` plus `base` is the
    /// task's progress, for downloads.
    pub fn run(&self, mut cmd: Command, grows: Option<(&Path, u64)>) -> Result<(), String> {
        self.check()?;
        let log = File::options()
            .create(true)
            .append(true)
            .open(&self.log)
            .map_err(|e| format!("{}: {e}", self.log.display()))?;
        let err = log.try_clone().map_err(|e| e.to_string())?;
        let program = cmd.get_program().to_string_lossy().into_owned();
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(log)
            .stderr(err)
            .spawn()
            .map_err(|e| format!("{program}: {e}; check the programs folder in the settings"))?;
        loop {
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                return if status.success() {
                    Ok(())
                } else {
                    Err(format!("{program} failed ({status}), see the log"))
                };
            }
            if self.cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("cancelled".into());
            }
            if let Some((path, base)) = grows {
                let len = std::fs::metadata(path).map_or(0, |m| m.len());
                self.job.lock().unwrap().done = base + len;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    /// Appends a line to the log.
    pub fn note(&self, line: &str) {
        use std::io::Write;
        if let Ok(mut f) = File::options().create(true).append(true).open(&self.log) {
            let _ = writeln!(f, "{line}");
        }
    }
}

/// The last lines of a log, for the page.
pub fn tail(path: &Path, lines: usize) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&bytes[bytes.len().saturating_sub(16 << 10)..]);
    // Progress bars redraw with carriage returns; keep only the last draw.
    let all: Vec<&str> = text
        .lines()
        .map(|l| l.rsplit('\r').find(|s| !s.trim().is_empty()).unwrap_or(""))
        .collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_keeps_the_last_lines_and_the_last_redraw() {
        let path = std::env::temp_dir().join(format!("hotset-studio-tail-{}", std::process::id()));
        std::fs::write(&path, "a\nb\n10%\r50%\r100%\nc\n").unwrap();
        assert_eq!(tail(&path, 2), "100%\nc");
        assert_eq!(tail(&path.with_extension("none"), 2), "");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_failed_task_reports_its_error_and_a_good_one_ends_done() {
        let job = Arc::new(Mutex::new(Job::default()));
        let log = std::env::temp_dir().join(format!("hotset-studio-job-{}", std::process::id()));
        for (result, error) in [(Err("boom".to_string()), Some("boom")), (Ok(()), None)] {
            let (tx, rx) = std::sync::mpsc::channel();
            Ctx::spawn(&job, "t".into(), log.clone(), move |ctx| {
                ctx.step("s", 1, 2);
                tx.send(()).unwrap();
                result
            });
            rx.recv().unwrap();
            while job.lock().unwrap().running {
                std::thread::yield_now();
            }
            let j = job.lock().unwrap();
            assert_eq!(j.error.as_deref(), error);
            assert_eq!(j.step, if error.is_some() { "s" } else { "done" });
        }
    }
}
