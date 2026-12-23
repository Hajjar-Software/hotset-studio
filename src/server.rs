//! The `hotset-server` child process: llama.cpp's server on a plan, on a
//! loopback port the API forwards to, and its speed read from `/metrics`.

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use serde::Serialize;

/// The running server and what the page shows about it.
pub struct Server {
    child: Child,
    pub view: View,
    pub log: PathBuf,
    counters: Option<Counters>,
}

/// Server state for the page.
#[derive(Clone, Serialize)]
pub struct View {
    pub model: String,
    pub port: u16,
    /// `loading`, `ready` or `stopped`.
    pub status: &'static str,
    pub error: Option<String>,
    /// Generation speed of the last request that generated tokens.
    pub last_tokens_per_second: Option<f64>,
    /// Generation speed over everything since start.
    pub average_tokens_per_second: Option<f64>,
    pub prompt_tokens_per_second: Option<f64>,
    pub tokens_generated: u64,
}

#[derive(Clone, Copy, PartialEq)]
struct Counters {
    predicted: f64,
    predicted_seconds: f64,
}

impl Server {
    /// Starts `serve` (the `serve` command of `auto.json`) with the program
    /// at `program`, on `port` of this machine only, its output in `log`.
    pub fn start(
        program: &Path,
        serve: &[String],
        model: &str,
        port: u16,
        log: PathBuf,
    ) -> Result<Self, String> {
        let out = std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
        let err = out.try_clone().map_err(|e| e.to_string())?;
        let alias = model.strip_suffix(".gguf").unwrap_or(model);
        let child = Command::new(program)
            .args(serve.iter().skip(1))
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["--metrics", "--alias", alias])
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .spawn()
            .map_err(|e| {
                format!(
                    "{}: {e}; check the programs folder in the settings",
                    program.display()
                )
            })?;
        Ok(Self {
            child,
            log,
            counters: None,
            view: View {
                model: model.into(),
                port,
                status: "loading",
                error: None,
                last_tokens_per_second: None,
                average_tokens_per_second: None,
                prompt_tokens_per_second: None,
                tokens_generated: 0,
            },
        })
    }

    /// Process id, which tells this server from one started after it.
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// Stops the server and waits until it exited, so its memory is free.
    pub fn stop(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Marks the server stopped when its process ended.
    pub fn reap(&mut self) {
        if self.view.status == "stopped" {
            return;
        }
        if let Ok(Some(status)) = self.child.try_wait() {
            self.view.status = "stopped";
            self.view.error = Some(format!("the server exited ({status}), see its log"));
        }
    }

    /// Takes the result of [`poll`]: readiness and speeds.
    pub fn update(&mut self, polled: Polled) {
        if self.view.status == "stopped" {
            return;
        }
        if polled.ready {
            self.view.status = "ready";
        }
        let Some(m) = polled.metrics else { return };
        let now = Counters {
            predicted: m.get("tokens_predicted_total"),
            predicted_seconds: m.get("tokens_predicted_seconds_total"),
        };
        if let Some(before) = self.counters {
            let (n, s) = (
                now.predicted - before.predicted,
                now.predicted_seconds - before.predicted_seconds,
            );
            if n > 0.0 && s > 0.0 {
                self.view.last_tokens_per_second = Some(n / s);
            }
        }
        self.counters = Some(now);
        self.view.tokens_generated = now.predicted as u64;
        self.view.average_tokens_per_second =
            (now.predicted_seconds > 0.0).then(|| now.predicted / now.predicted_seconds);
        let (pn, ps) = (m.get("prompt_tokens_total"), m.get("prompt_seconds_total"));
        self.view.prompt_tokens_per_second = (ps > 0.0).then(|| pn / ps);
    }
}

/// What one poll of the server found.
pub struct Polled {
    ready: bool,
    metrics: Option<Metrics>,
}

/// Asks the server on `port` whether it is ready and, if so, for its
/// counters. Runs without the state lock: it waits on the network.
pub fn poll(port: u16) -> Polled {
    let quick = Duration::from_secs(5);
    let ready = matches!(request(port, "GET", "/health", None, quick), Ok((200, _)));
    let metrics = ready
        .then(|| request(port, "GET", "/metrics", None, quick).ok())
        .flatten()
        .filter(|(status, _)| *status == 200)
        .map(|(_, body)| Metrics(body));
    Polled { ready, metrics }
}

/// The Prometheus text of llama.cpp's `/metrics`.
pub struct Metrics(String);

impl Metrics {
    /// Value of `llamacpp:<name>`, 0 when absent.
    fn get(&self, name: &str) -> f64 {
        self.0
            .lines()
            .filter_map(|l| {
                l.strip_prefix("llamacpp:")?
                    .strip_prefix(name)?
                    .strip_prefix(' ')
            })
            .find_map(|v| v.trim().parse().ok())
            .unwrap_or(0.0)
    }
}

/// One HTTP/1.1 request to this machine's `port`: status and body.
// shortcut: reads Content-Length bodies only; llama.cpp's server sends those
// for every non-streamed reply, chunked replies would need decoding.
pub fn request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
    timeout: Duration,
) -> std::io::Result<(u16, String)> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(1))?;
    stream.set_read_timeout(Some(timeout))?;
    let body = body.unwrap_or("");
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all((head + body).as_bytes())?;
    let mut reply = String::new();
    stream.read_to_string(&mut reply)?;
    let status = reply
        .split(' ')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| std::io::Error::other("no HTTP status"))?;
    let body = reply
        .split_once("\r\n\r\n")
        .map_or("", |(_, b)| b)
        .to_owned();
    Ok((status, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_reads_exact_names_only() {
        let m = Metrics(
            "# HELP llamacpp:tokens_predicted_total x\nllamacpp:tokens_predicted_total 120\n\
             llamacpp:tokens_predicted_seconds_total 30.5\n"
                .into(),
        );
        assert_eq!(m.get("tokens_predicted_total"), 120.0);
        assert_eq!(m.get("tokens_predicted_seconds_total"), 30.5);
        assert_eq!(m.get("tokens_predicted"), 0.0);
    }

    #[test]
    fn request_reads_status_and_body_of_a_local_server() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0; 1024];
            let n = s.read(&mut buf).unwrap();
            assert!(String::from_utf8_lossy(&buf[..n]).starts_with("GET /health HTTP/1.1\r\n"));
            s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\n\r\n{}")
                .unwrap();
        });
        assert_eq!(
            request(port, "GET", "/health", None, Duration::from_secs(5)).unwrap(),
            (503, "{}".into())
        );
        server.join().unwrap();
    }
}
