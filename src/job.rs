//! Long tasks, one after another: downloads, `hotset auto`, recording
//! traces, speed tests. Their programs write to a log file the page shows.

use std::fs::File;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;

/// Finished tasks the page still lists.
const KEEP_FINISHED: usize = 5;

/// One task, as the page shows it.
#[derive(Clone, Default, Serialize)]
pub struct Job {
    pub id: u64,
    pub title: String,
    /// `queued`, `running`, `done`, `failed` or `cancelled`.
    pub state: &'static str,
    pub step: String,
    pub done: u64,
    pub total: u64,
    pub error: Option<String>,
    #[serde(skip)]
    cancel: Arc<AtomicBool>,
}

type Work = Box<dyn FnOnce(&Ctx) -> Result<(), String> + Send>;

/// Tasks run on one thread in the order they were queued, since each needs
/// the drive, the memory or the model server to itself.
pub struct Queue {
    jobs: Arc<Mutex<Vec<Job>>>,
    next: AtomicU64,
    tx: Sender<(u64, Work)>,
    log: PathBuf,
}

impl Queue {
    /// Starts the thread that runs the tasks; each task's output replaces
    /// the last one's in `log`.
    pub fn new(log: PathBuf) -> Self {
        let jobs: Arc<Mutex<Vec<Job>>> = Arc::default();
        let (tx, rx) = channel::<(u64, Work)>();
        let (list, path) = (jobs.clone(), log.clone());
        std::thread::spawn(move || {
            for (id, work) in rx {
                let ctx = Ctx {
                    jobs: list.clone(),
                    id,
                    cancel: Arc::default(),
                    log: path.clone(),
                };
                let Some(cancel) = ctx.begin() else {
                    continue;
                };
                let ctx = Ctx { cancel, ..ctx };
                // A bug in one task must not stop the queue, nor the studio
                // with the next `push`.
                let result = std::panic::catch_unwind(AssertUnwindSafe(|| work(&ctx)))
                    .unwrap_or_else(|_| Err("the task crashed; see the studio's output".into()));
                let mut jobs = list.lock().unwrap();
                if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
                    job.state = match &result {
                        Ok(()) => "done",
                        Err(_) if job.cancel.load(Ordering::Relaxed) => "cancelled",
                        Err(_) => "failed",
                    };
                    if result.is_ok() {
                        job.step = "done".into();
                        job.done = job.total;
                    }
                    job.error = result.err();
                }
                let ended = jobs.iter().filter(|j| finished(j)).count();
                let mut excess = ended.saturating_sub(KEEP_FINISHED);
                jobs.retain(|j| {
                    let old = excess > 0 && finished(j);
                    excess -= usize::from(old);
                    !old
                });
            }
        });
        Self {
            jobs,
            next: AtomicU64::new(1),
            tx,
            log,
        }
    }

    /// Queues `work`, which returns why it failed; gives the task's id.
    pub fn push(
        &self,
        title: String,
        work: impl FnOnce(&Ctx) -> Result<(), String> + Send + 'static,
    ) -> u64 {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        self.jobs.lock().unwrap().push(Job {
            id,
            title,
            state: "queued",
            ..Job::default()
        });
        self.tx
            .send((id, Box::new(work)))
            .expect("the task thread runs as long as the queue");
        id
    }

    /// Cancels a queued or running task; false when there is no such task.
    pub fn cancel(&self, id: u64) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(job) = jobs.iter_mut().find(|j| j.id == id && !finished(j)) else {
            return false;
        };
        job.cancel.store(true, Ordering::Relaxed);
        if job.state == "queued" {
            job.state = "cancelled";
        }
        true
    }

    /// The tasks: finished ones, the running one, then the queued ones.
    pub fn list(&self) -> Vec<Job> {
        self.jobs.lock().unwrap().clone()
    }

    /// The log of the running or last task.
    pub fn log(&self) -> &Path {
        &self.log
    }
}

fn finished(job: &Job) -> bool {
    !matches!(job.state, "queued" | "running")
}

/// Handle the task's thread updates its [`Job`] through.
pub struct Ctx {
    jobs: Arc<Mutex<Vec<Job>>>,
    id: u64,
    cancel: Arc<AtomicBool>,
    log: PathBuf,
}

impl Ctx {
    /// Marks the task running and empties the log; `None` when it was
    /// cancelled while queued.
    fn begin(&self) -> Option<Arc<AtomicBool>> {
        let mut jobs = self.jobs.lock().unwrap();
        let job = jobs.iter_mut().find(|j| j.id == self.id)?;
        if job.state != "queued" {
            return None;
        }
        job.state = "running";
        if let Err(e) = std::fs::write(&self.log, "") {
            job.step = format!("{}: {e}", self.log.display());
        }
        Some(job.cancel.clone())
    }

    fn update(&self, f: impl FnOnce(&mut Job)) {
        if let Some(job) = self
            .jobs
            .lock()
            .unwrap()
            .iter_mut()
            .find(|j| j.id == self.id)
        {
            f(job);
        }
    }

    /// Names the current step and its progress, `done` of `total`.
    pub fn step(&self, step: impl Into<String>, done: u64, total: u64) {
        let step = step.into();
        self.update(|job| {
            job.step = step;
            job.done = done;
            job.total = total;
        });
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
    /// user cancels. `input` goes to its standard input, which keeps secrets
    /// out of the process list. While it runs, the size of `grows` plus
    /// `base` is the task's progress, for downloads.
    pub fn run(
        &self,
        mut cmd: Command,
        input: Option<&str>,
        grows: Option<(&Path, u64)>,
    ) -> Result<(), String> {
        self.check()?;
        let log = File::options()
            .create(true)
            .append(true)
            .open(&self.log)
            .map_err(|e| format!("{}: {e}", self.log.display()))?;
        let err = log.try_clone().map_err(|e| e.to_string())?;
        let program = cmd.get_program().to_string_lossy().into_owned();
        let mut child = cmd
            .stdin(if input.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(log)
            .stderr(err)
            .spawn()
            .map_err(|e| format!("{program}: {e}; check the programs folder in the settings"))?;
        if let (Some(text), Some(mut stdin)) = (input, child.stdin.take()) {
            use std::io::Write;
            // Dropping `stdin` closes it, so the program reads to the end.
            let _ = stdin.write_all(text.as_bytes());
        }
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
                self.update(|job| job.done = base + len);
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
    fn tasks_run_in_order_report_errors_and_crashes_and_skip_when_cancelled() {
        let log = std::env::temp_dir().join(format!("hotset-studio-job-{}", std::process::id()));
        let queue = Queue::new(log.clone());
        let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
        let (ran_tx, ran_rx) = std::sync::mpsc::channel();
        let ran = ran_tx.clone();
        let first = queue.push("first".into(), move |ctx| {
            ctx.step("s", 1, 2);
            gate_rx.recv().unwrap();
            ran.send(1).unwrap();
            Err("boom".into())
        });
        let crash = queue.push("crash".into(), |_| panic!("a bug in a task"));
        let ran = ran_tx.clone();
        let skipped = queue.push("skipped".into(), move |_| {
            ran.send(2).unwrap();
            Ok(())
        });
        let last = queue.push("last".into(), move |_| {
            ran_tx.send(3).unwrap();
            Ok(())
        });
        assert!(queue.cancel(skipped));
        gate_tx.send(()).unwrap();
        assert_eq!((ran_rx.recv().unwrap(), ran_rx.recv().unwrap()), (1, 3));
        while queue.list().iter().any(|j| !finished(j)) {
            std::thread::yield_now();
        }
        let jobs = queue.list();
        let state = |id| jobs.iter().find(|j| j.id == id).unwrap();
        assert_eq!(
            (
                state(first).state,
                state(first).error.as_deref(),
                state(first).step.as_str()
            ),
            ("failed", Some("boom"), "s")
        );
        assert_eq!(state(crash).state, "failed");
        assert_eq!(state(skipped).state, "cancelled");
        assert_eq!(
            (state(last).state, state(last).step.as_str()),
            ("done", "done")
        );
        assert!(!queue.cancel(last));
        let _ = std::fs::remove_file(log);
    }
}
