//! The OpenAI-compatible API on the API port. Each request goes to the
//! model server of the model it names, which is started, or switched to,
//! first; one model is in memory at a time.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream, UdpSocket};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::{App, Reply, host_allowed, models, new_token, same_secret, settings};

/// File in the data folder with the key other machines must send.
pub const KEY_FILE: &str = "api-key";
const MAX_HEAD: u64 = 64 << 10;
/// Images in chat requests come as base64 text.
const MAX_BODY: u64 = 64 << 20;
/// Loading a large model from the drive, or waiting for the requests
/// that keep the running one.
pub const LOAD_WAIT: Duration = Duration::from_secs(900);
/// Each connection holds a thread until it is answered.
const MAX_CONNECTIONS: usize = 128;
/// For sending a whole request, so a client sending a byte now and then
/// cannot hold a thread; 64 MiB take seconds on a local network.
const REQUEST_WAIT: Duration = Duration::from_secs(60);
/// A client that stops reading the answer gives up its model after this.
const WRITE_WAIT: Duration = Duration::from_secs(60);

/// The key requests from other machines must carry, made on first use.
pub fn key(data: &Path) -> Result<String, String> {
    let path = data.join(KEY_FILE);
    if let Ok(text) = std::fs::read_to_string(&path) {
        if text.trim().len() >= 32 {
            return Ok(text.trim().to_owned());
        }
    }
    let key = format!("hs-{}", new_token());
    settings::write_private(&path, &key)?;
    Ok(key)
}

/// This machine's address on the network, for the page: the source address
/// of a route out, which sends nothing.
pub fn lan_ip() -> Option<IpAddr> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect(("192.0.2.1", 9)).ok()?;
    Some(socket.local_addr().ok()?.ip())
}

/// Serves the API on the port and interface of the settings, and moves
/// when they change.
pub fn serve(app: Arc<App>) {
    let open = Arc::new(AtomicUsize::new(0));
    loop {
        let (port, lan) = app.api_address();
        let host = if lan {
            Ipv4Addr::UNSPECIFIED
        } else {
            Ipv4Addr::LOCALHOST
        };
        let listener =
            TcpListener::bind((host, port)).and_then(|l| l.set_nonblocking(true).map(|()| l));
        *app.api_error.lock().unwrap() = listener
            .as_ref()
            .err()
            .map(|e| format!("API port {port}: {e}; choose another in the settings"));
        let Ok(listener) = listener else {
            std::thread::sleep(Duration::from_secs(2));
            continue;
        };
        while app.api_address() == (port, lan) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let guard = Open(open.clone());
                    if open.fetch_add(1, Ordering::Relaxed) >= MAX_CONNECTIONS {
                        continue;
                    }
                    let app = app.clone();
                    std::thread::spawn(move || {
                        let _guard = guard;
                        handle(&app, stream, lan, port);
                    });
                }
                Err(_) => std::thread::sleep(Duration::from_millis(100)),
            }
        }
    }
}

/// Counts an open connection until dropped.
struct Open(Arc<AtomicUsize>);

impl Drop for Open {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Reads a request against one deadline for all of it.
struct Deadline {
    stream: TcpStream,
    until: Instant,
}

impl Read for Deadline {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(buf)
    }
}

fn handle(app: &App, mut client: TcpStream, lan: bool, port: u16) {
    // Accepted sockets inherit non-blocking mode on some systems.
    let _ = client.set_nonblocking(false);
    let _ = client.set_write_timeout(Some(WRITE_WAIT));
    if let Err((status, message)) = answer(app, &mut client, lan, port) {
        let body = json!({ "error": { "message": message, "type": "hotset_studio" } });
        respond(&mut client, status, &body);
    }
}

/// A request's line and headers.
struct Head {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
}

impl Head {
    fn get(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Answers one request; an error is only returned before any of the
/// model server's reply went out.
fn answer(app: &App, client: &mut TcpStream, lan: bool, port: u16) -> Result<(), Reply> {
    let stream = client.try_clone().map_err(|e| (500, e.to_string()))?;
    let mut reader = BufReader::new(Deadline {
        stream,
        until: Instant::now() + REQUEST_WAIT,
    });
    let head = read_head(&mut reader)?;
    let local = client.peer_addr().is_ok_and(|a| a.ip().is_loopback());
    admit(&head, local, lan, &app.key, port)?;
    if head.get("Transfer-Encoding").is_some() {
        return Err((411, "send the body with a Content-Length".into()));
    }
    let length: u64 = match head.get("Content-Length") {
        None => 0,
        Some(v) => v
            .trim()
            .parse()
            .map_err(|_| (400, "bad Content-Length".into()))?,
    };
    if length > MAX_BODY {
        return Err((413, format!("requests are limited to {MAX_BODY} bytes")));
    }
    if head
        .get("Expect")
        .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
    {
        let _ = client.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    let mut body = Vec::new();
    reader
        .take(length)
        .read_to_end(&mut body)
        .map_err(|e| (400, e.to_string()))?;
    if body.len() as u64 != length {
        return Err((400, "the body ended early".into()));
    }
    if head.method == "GET" && head.target == "/v1/models" {
        respond(client, 200, &list(app));
        return Ok(());
    }
    let named = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|v| v["model"].as_str().map(str::to_owned));
    let (_lease, backend) = lease(app, named.as_deref())?;
    forward(client, &head, &body, backend)
}

/// Who may use the API. With other machines allowed, whoever sends the
/// key, also from this machine, since a proxy in front connects from here;
/// llama.cpp's chat page at `/` loads without it and asks for it. Otherwise
/// this machine only, naming itself as host, as a web page could reach a
/// loopback port through DNS rebinding.
fn admit(head: &Head, local: bool, lan: bool, key: &str, port: u16) -> Result<(), Reply> {
    if lan {
        let sent = head
            .get("Authorization")
            .and_then(|v| v.strip_prefix("Bearer "));
        let page = head.method == "GET" && head.target == "/";
        return if page || sent.is_some_and(|k| same_secret(k.trim(), key)) {
            Ok(())
        } else {
            Err((
                401,
                "send the API key the studio shows as a Bearer token".into(),
            ))
        };
    }
    if !local {
        return Err((
            403,
            "the API is open to this machine only; allow other machines in the studio's settings"
                .into(),
        ));
    }
    if !host_allowed(head.get("Host"), port) {
        return Err((
            403,
            "requests must name 127.0.0.1 or localhost as host".into(),
        ));
    }
    Ok(())
}

fn read_head(reader: &mut impl BufRead) -> Result<Head, Reply> {
    let mut limited = reader.take(MAX_HEAD);
    let mut line = String::new();
    let mut next = |line: &mut String| -> Result<(), Reply> {
        line.clear();
        match limited.read_line(line) {
            Ok(0) => Err((400, "the request ended early".into())),
            Ok(_) if !line.ends_with('\n') => Err((431, "the request head is too long".into())),
            Ok(_) => Ok(()),
            Err(e) => Err((400, e.to_string())),
        }
    };
    next(&mut line)?;
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target), Some(_)) = (parts.next(), parts.next(), parts.next()) else {
        return Err((400, "bad request line".into()));
    };
    if target.chars().any(char::is_control) {
        return Err((400, "bad request line".into()));
    }
    let (method, target) = (method.to_owned(), target.to_owned());
    let mut headers = Vec::new();
    loop {
        next(&mut line)?;
        let text = line.trim_end_matches(['\r', '\n']);
        if text.is_empty() {
            break;
        }
        // Folded lines are obsolete, and a proxy that reads them differently
        // from the server behind it lets requests be smuggled.
        // Control characters, a bare CR above all, are read differently by
        // different servers, and the headers go on to the model server.
        let Some((name, value)) = text
            .split_once(':')
            .filter(|(name, _)| !name.trim().is_empty())
            .filter(|_| !text.starts_with([' ', '\t']))
            .filter(|_| !text.chars().any(|c| c.is_control() && c != '\t'))
        else {
            return Err((400, "bad header line".into()));
        };
        headers.push((name.trim().to_owned(), value.trim().to_owned()));
    }
    if headers
        .iter()
        .filter(|(n, _)| n.eq_ignore_ascii_case("Content-Length"))
        .count()
        > 1
    {
        return Err((400, "more than one Content-Length".into()));
    }
    Ok(Head {
        method,
        target,
        headers,
    })
}

/// The prepared model `name` means: its file name, or that without `.gguf`.
fn prepared(app: &App, name: &str) -> Option<String> {
    let dir = app.settings.lock().unwrap().models_dir.clone();
    models::scan(&dir)
        .into_iter()
        .find(|m| {
            m.auto.is_some() && (m.file == name || m.file.strip_suffix(".gguf") == Some(name))
        })
        .map(|m| m.file)
}

fn list(app: &App) -> Value {
    let dir = app.settings.lock().unwrap().models_dir.clone();
    let data: Vec<Value> = models::scan(&dir)
        .into_iter()
        .filter(|m| m.auto.is_some())
        .map(|m| {
            let id = m.file.strip_suffix(".gguf").unwrap_or(&m.file).to_owned();
            json!({ "id": id, "object": "model", "created": 0, "owned_by": "hotset" })
        })
        .collect();
    json!({ "object": "list", "data": data })
}

/// Keeps the model it was taken for loaded until dropped.
pub struct Lease<'a>(&'a App);

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        *self.0.active.lock().unwrap() -= 1;
        self.0.idle.notify_all();
    }
}

/// Takes the prepared model `named`, or the running one when it names none,
/// switching models once no request uses the old one; gives the port of its
/// server once it is ready.
// shortcut: a steady stream of requests for one model keeps a request for
// another one waiting, up to LOAD_WAIT; queue switches in order when several
// clients mix models.
pub fn lease<'a>(app: &'a App, named: Option<&str>) -> Result<(Lease<'a>, u16), Reply> {
    let wanted = named.and_then(|name| prepared(app, name));
    let until = Instant::now() + LOAD_WAIT;
    let mut active = app.active.lock().unwrap();
    let model = loop {
        let running = app.running_model();
        let Some(model) = wanted.clone().or(running.clone()) else {
            return Err((
                404,
                "no model is running and the request names no prepared one; \
                 GET /v1/models lists them"
                    .into(),
            ));
        };
        if running.as_deref() == Some(&model) {
            break model;
        }
        if *active == 0 {
            crate::start_server(app, &model).map_err(|e| (503, e))?;
            break model;
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err((
                503,
                format!("{model}: other requests still use the running model"),
            ));
        }
        active = app.idle.wait_timeout(active, left).unwrap().0;
    };
    *active += 1;
    drop(active);
    let lease = Lease(app);
    let deadline = Instant::now() + LOAD_WAIT;
    loop {
        if let Some(view) = app.server_view() {
            match (view.model == model, view.status) {
                (true, "ready") => return Ok((lease, view.port)),
                (true, "loading") => {}
                (true, _) => {
                    let why = view.error.unwrap_or_else(|| "the server stopped".into());
                    return Err((503, format!("{model}: {why}")));
                }
                (false, _) => return Err((503, format!("{model} was stopped"))),
            }
        } else {
            return Err((503, format!("{model} was stopped")));
        }
        if Instant::now() > deadline {
            return Err((504, format!("{model} is still loading")));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Hop-by-hop headers, which belong to one connection, those this program
/// sets or answers itself, and the key, which the model server needs not see.
const OWN_HEADERS: [&str; 9] = [
    "Host",
    "Connection",
    "Keep-Alive",
    "Proxy-Connection",
    "TE",
    "Upgrade",
    "Content-Length",
    "Expect",
    "Authorization",
];

/// Sends the request to the model server and copies its reply back as it
/// comes, so streamed answers stream.
fn forward(client: &mut TcpStream, head: &Head, body: &[u8], port: u16) -> Result<(), Reply> {
    let mut backend = TcpStream::connect((Ipv4Addr::LOCALHOST, port))
        .map_err(|e| (502, format!("the model server: {e}")))?;
    let mut text = format!("{} {} HTTP/1.1\r\n", head.method, head.target);
    for (name, value) in &head.headers {
        if !OWN_HEADERS.iter().any(|own| own.eq_ignore_ascii_case(name)) {
            text += &format!("{name}: {value}\r\n");
        }
    }
    // One request per connection: the reply then ends when the server
    // closes, and this copy needs no HTTP framing.
    text += &format!(
        "Host: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    backend
        .write_all(text.as_bytes())
        .and_then(|()| backend.write_all(body))
        .map_err(|e| (502, format!("the model server: {e}")))?;
    // A client that leaves, or stops reading for WRITE_WAIT, ends the copy;
    // closing `backend` then stops the generation.
    let _ = std::io::copy(&mut backend, client);
    Ok(())
}

fn respond(client: &mut TcpStream, status: u16, body: &Value) {
    let body = body.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    };
    let _ = write!(
        client,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heads_parse_and_smuggling_shapes_are_refused() {
        let read = |text: &str| read_head(&mut text.as_bytes());
        let head =
            read("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\ncontent-length: 2\r\n\r\n{}")
                .unwrap();
        assert_eq!(
            (head.method.as_str(), head.target.as_str()),
            ("POST", "/v1/chat/completions")
        );
        assert_eq!(head.get("Content-Length"), Some("2"));
        for bad in [
            "GET /\r\n\r\n",
            "GET / HTTP/1.1\r\nA: 1\r\n folded\r\n\r\n",
            "GET / HTTP/1.1\r\nno colon\r\n\r\n",
            "GET / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",
            "GET / HTTP/1.1\r\nHost: x\r\n",
            "GET / HTTP/1.1\r\nA: 1\rB: 2\r\n\r\n",
            "GET / HTTP/1.1\r\n: 1\r\n\r\n",
            "GET /\x01 HTTP/1.1\r\n\r\n",
        ] {
            assert!(read(bad).is_err(), "{bad:?}");
        }
        let long = format!(
            "GET / HTTP/1.1\r\nA: {}\r\n\r\n",
            "x".repeat(MAX_HEAD as usize)
        );
        assert_eq!(read(&long).err().map(|e| e.0), Some(431));
    }

    #[test]
    fn other_machines_need_the_key_and_with_it_on_so_does_this_one() {
        let key = "hs-0123456789abcdef0123456789abcdef";
        let head = |target: &str, host: &str, auth: &str| Head {
            method: "GET".into(),
            target: target.into(),
            headers: [("Host", host), ("Authorization", auth)]
                .iter()
                .filter(|(_, v)| !v.is_empty())
                .map(|(n, v)| (n.to_string(), v.to_string()))
                .collect(),
        };
        let bearer = format!("Bearer {key}");
        let wrong = "Bearer hs-0123456789abcdef0123456789abcdee";
        // (target, Host, Authorization, local, lan) -> status, 0 for admitted
        let cases = [
            ("/v1/models", "127.0.0.1:8080", "", true, false, 0),
            ("/v1/models", "localhost:8080", "", true, false, 0),
            ("/v1/models", "evil.example:8080", "", true, false, 403),
            ("/v1/models", "127.0.0.1:8080", "", false, false, 403),
            (
                "/v1/models",
                "127.0.0.1:8080",
                bearer.as_str(),
                false,
                false,
                403,
            ),
            ("/v1/models", "10.0.0.2:8080", "", false, true, 401),
            ("/v1/models", "10.0.0.2:8080", wrong, false, true, 401),
            (
                "/v1/models",
                "10.0.0.2:8080",
                bearer.as_str(),
                false,
                true,
                0,
            ),
            ("/v1/models", "127.0.0.1:8080", "", true, true, 401),
            ("/v1/models", "evil.example", bearer.as_str(), true, true, 0),
            ("/", "10.0.0.2:8080", "", false, true, 0),
            ("/props", "10.0.0.2:8080", "", false, true, 401),
        ];
        for (target, host, auth, local, lan, status) in cases {
            let got = admit(&head(target, host, auth), local, lan, key, 8080).err();
            assert_eq!(
                got.map_or(0, |e| e.0),
                status,
                "{target} {host} {auth} {local} {lan}"
            );
        }
    }
}
