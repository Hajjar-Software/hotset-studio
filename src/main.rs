//! hotset studio: a browser page to download MoE models, place their experts
//! with `hotset auto`, and serve them through an OpenAI-compatible API.

mod api;
mod hf;
mod job;
mod models;
mod prompts;
mod server;
mod settings;

use std::collections::HashMap;
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response};

use crate::job::{Ctx, Queue};
use crate::models::{CATALOG, work_dir};
use crate::server::{Server, View};
use crate::settings::Settings;

const PAGE: &str = include_str!("../ui/index.html");
const USAGE: &str =
    "usage: hotset-studio [--port 8070] [--host 127.0.0.1] [--data DIR] [--no-open]";
/// Tokens generated per optimize prompt; 24 prompts give the few thousand
/// decode tokens a plan needs.
const OPTIMIZE_TOKENS: &str = "96";
const MEASURE_PROMPT: &str = "Write a Python function that checks whether a string is a palindrome, then explain how it works.";

struct App {
    settings: Mutex<Settings>,
    settings_path: PathBuf,
    tasks: Queue,
    /// Lock order: `active`, then `held`, then `server`.
    server: Mutex<Option<Server>>,
    /// Set while a task needs the model server stopped; no server starts then.
    held: Mutex<bool>,
    /// API requests using the running model, which keep it from switching.
    active: Mutex<usize>,
    /// Signalled when `active` drops.
    idle: Condvar,
    /// Why the API port could not be opened.
    api_error: Mutex<Option<String>>,
    /// Speed tests per model, tokens per second.
    measured: Mutex<HashMap<String, f64>>,
    port: u16,
    /// The page listens on more than loopback, so any host name may reach it.
    open: bool,
    /// Secret of this run that every `/api` request must carry, so other
    /// users and programs on the machine cannot drive the studio.
    token: String,
    /// The API key clients send when other machines are allowed.
    key: String,
}

type Reply = (u16, String);

impl App {
    fn data(&self) -> &Path {
        self.settings_path
            .parent()
            .expect("the settings file is in a folder")
    }

    /// Port and LAN switch of the API.
    fn api_address(&self) -> (u16, bool) {
        let s = self.settings.lock().unwrap();
        (s.api_port, s.lan)
    }

    fn server_view(&self) -> Option<View> {
        self.server.lock().unwrap().as_ref().map(|s| s.view.clone())
    }

    /// The model of a server that has not stopped.
    fn running_model(&self) -> Option<String> {
        self.server_view()
            .filter(|v| v.status != "stopped")
            .map(|v| v.model)
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("hotset-studio: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let (mut port, mut data, mut open) = (8070u16, settings::data_dir(), true);
    let mut host = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" => port = args.next().and_then(|p| p.parse().ok()).ok_or(USAGE)?,
            "--host" => host = args.next().and_then(|h| h.parse().ok()).ok_or(USAGE)?,
            "--data" => data = args.next().map(PathBuf::from).ok_or(USAGE)?,
            "--no-open" => open = false,
            _ => return Err(USAGE.into()),
        }
    }
    let settings_path = data.join("settings.json");
    let http = tiny_http::Server::http((host, port))
        .map_err(|e| format!("port {port}: {e}; pass --port to use another"))?;
    let logs = data.join("logs");
    std::fs::create_dir_all(&logs).map_err(|e| format!("{}: {e}", logs.display()))?;
    let app = Arc::new(App {
        settings: Mutex::new(Settings::load(&settings_path)?),
        settings_path,
        tasks: Queue::new(logs.join("task.log")),
        server: Mutex::default(),
        held: Mutex::default(),
        active: Mutex::default(),
        idle: Condvar::new(),
        api_error: Mutex::default(),
        measured: Mutex::default(),
        port,
        open: !host.is_loopback(),
        token: new_token(),
        key: api::key(&data)?,
    });
    // The fragment reaches the page's script but never the server's logs.
    let shown = match host {
        h if h.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        h => h,
    };
    let url = format!(
        "http://{}/#{}",
        std::net::SocketAddr::new(shown, port),
        app.token
    );
    println!("hotset studio on {url} (Ctrl+C stops it and its model server)");
    if host.is_unspecified() {
        if let Some(ip) = api::lan_ip() {
            println!("from other machines: http://{ip}:{port}/#{}", app.token);
        }
    }
    if open {
        open_browser(&url);
    }
    let watcher = app.clone();
    std::thread::spawn(move || watch(&watcher));
    let proxy = app.clone();
    std::thread::spawn(move || api::serve(proxy));
    for mut request in http.incoming_requests() {
        let (status, body, kind) = match route(&app, &mut request) {
            Ok(Page::Html) => (200, PAGE.to_owned(), "text/html; charset=utf-8"),
            Ok(Page::Json(v)) => (200, v.to_string(), "application/json"),
            Err((status, msg)) => (
                status,
                json!({ "error": msg }).to_string(),
                "application/json",
            ),
        };
        let response = Response::from_string(body)
            .with_status_code(status)
            .with_header(header("Content-Type", kind))
            .with_header(header("Cache-Control", "no-store"));
        let _ = request.respond(response);
    }
    Ok(())
}

enum Page {
    Html,
    Json(Value),
}

/// 128 bits from the operating system's random source: std seeds each
/// `RandomState` with secret keys from it.
fn new_token() -> String {
    use std::hash::{BuildHasher, RandomState};
    (0..2)
        .map(|_| format!("{:016x}", RandomState::new().hash_one(0u8)))
        .collect()
}

fn same_secret(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name, value).expect("ascii header")
}

/// Answers one request. Every request must name this machine as its host,
/// so a web page cannot reach the studio through DNS rebinding, every POST
/// must be JSON, which a form of another site cannot send, and every API
/// request must carry the token of this run.
fn route(app: &Arc<App>, request: &mut Request) -> Result<Page, Reply> {
    let header = |name: &'static str| {
        request
            .headers()
            .iter()
            .find(|h| h.field.equiv(name))
            .map(|h| h.value.as_str().to_owned())
    };
    if !app.open && !host_allowed(header("Host").as_deref(), app.port) {
        return Err((
            403,
            "requests must name 127.0.0.1 or localhost as host".into(),
        ));
    }
    let url = request.url().to_owned();
    if url.starts_with("/api/")
        && !header("X-Studio-Token").is_some_and(|t| same_secret(&t, &app.token))
    {
        return Err((
            403,
            "open the link hotset-studio printed when it started".into(),
        ));
    }
    let post = *request.method() == Method::Post;
    if post && !header("Content-Type").is_some_and(|t| t.starts_with("application/json")) {
        return Err((415, "send JSON".into()));
    }
    let mut body = String::new();
    if post {
        request
            .as_reader()
            .take(64 << 10)
            .read_to_string(&mut body)
            .map_err(|e| (400, e.to_string()))?;
    }
    let bad = |e: String| (400, e);
    match (post, url.as_str()) {
        (false, "/") => Ok(Page::Html),
        (false, "/api/state") => Ok(Page::Json(state(app))),
        (true, "/api/settings") => {
            let new: Settings = parse(&body)?;
            new.check().map_err(bad)?;
            new.save(&app.settings_path).map_err(|e| (500, e))?;
            *app.settings.lock().unwrap() = new;
            Ok(Page::Json(json!({})))
        }
        (true, "/api/hf-token") => {
            #[derive(Deserialize)]
            struct Token {
                token: String,
            }
            let token = parse::<Token>(&body)?.token;
            let path = app.data().join(hf::TOKEN_FILE);
            let token = token.trim();
            if token.is_empty() {
                match std::fs::remove_file(&path) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                        return Err((500, format!("{}: {e}", path.display())));
                    }
                    _ => {}
                }
            } else if hf::is_token(token) {
                settings::write_private(&path, token).map_err(|e| (500, e))?;
            } else {
                return Err((400, "that is no Hugging Face token".into()));
            }
            Ok(Page::Json(json!({})))
        }
        (true, "/api/files") => {
            #[derive(Deserialize)]
            struct Link {
                link: String,
            }
            let (repo, file) = hf::parse(&parse::<Link>(&body)?.link).map_err(bad)?;
            let token = hf::token(app.data()).map(|(t, _)| t);
            let choices = hf::list(&repo, token.as_deref()).map_err(|e| (502, e))?;
            Ok(Page::Json(
                json!({ "repo": repo, "file": file, "choices": choices }),
            ))
        }
        (true, "/api/download") => {
            #[derive(Deserialize)]
            struct Download {
                repo: String,
                files: Vec<String>,
            }
            let d: Download = parse(&body)?;
            let (repo, _) = hf::parse(&d.repo).map_err(bad)?;
            for f in &d.files {
                hf::check_path(f).map_err(bad)?;
            }
            if d.files.is_empty() {
                return Err((400, "choose a file".into()));
            }
            let title = format!("Download {}", hf::local_name(&d.files[0]));
            let a = app.clone();
            start_job(app, title, move |ctx| download(&a, ctx, &repo, &d.files))
        }
        (true, "/api/prepare") => {
            let model = local_model(app, &body)?;
            let a = app.clone();
            start_job(app, format!("Prepare {model}"), move |ctx| {
                paused(&a, || prepare(&a, ctx, &model))
            })
        }
        (true, "/api/optimize") => {
            let model = local_model(app, &body)?;
            let a = app.clone();
            start_job(app, format!("Optimize {model}"), move |ctx| {
                optimize(&a, ctx, &model)
            })
        }
        (true, "/api/start") => {
            let model = local_model(app, &body)?;
            start_server(app, &model).map_err(|e| (409, e))?;
            Ok(Page::Json(json!({})))
        }
        (true, "/api/stop") => {
            stop_server(app);
            Ok(Page::Json(json!({})))
        }
        (true, "/api/measure") => {
            let model = match app.server_view() {
                Some(v) if v.status == "ready" => v.model,
                _ => return Err((409, "start a model and wait until it is ready".into())),
            };
            let a = app.clone();
            start_job(app, format!("Speed test {model}"), move |ctx| {
                measure(&a, ctx, &model)
            })
        }
        (true, "/api/cancel") => {
            #[derive(Deserialize)]
            struct Id {
                id: u64,
            }
            if app.tasks.cancel(parse::<Id>(&body)?.id) {
                Ok(Page::Json(json!({})))
            } else {
                Err((404, "no such task is queued or running".into()))
            }
        }
        _ => Err((404, format!("no {url}"))),
    }
}

fn parse<'a, T: Deserialize<'a>>(body: &'a str) -> Result<T, Reply> {
    serde_json::from_str(body).map_err(|e| (400, e.to_string()))
}

/// The `model` of a request body, if it names a model in the models folder.
fn local_model(app: &App, body: &str) -> Result<String, Reply> {
    #[derive(Deserialize)]
    struct Model {
        model: String,
    }
    let model = parse::<Model>(body)?.model;
    let dir = app.settings.lock().unwrap().models_dir.clone();
    if models::scan(&dir).iter().any(|m| m.file == model) {
        Ok(model)
    } else {
        Err((404, format!("{model} is not in {}", dir.display())))
    }
}

fn host_allowed(host: Option<&str>, port: u16) -> bool {
    let Some(host) = host else { return false };
    ["127.0.0.1", "localhost", "[::1]"]
        .iter()
        .any(|name| host == format!("{name}:{port}") || (port == 80 && host == *name))
}

fn start_job(
    app: &App,
    title: String,
    work: impl FnOnce(&Ctx) -> Result<(), String> + Send + 'static,
) -> Result<Page, Reply> {
    Ok(Page::Json(json!({ "id": app.tasks.push(title, work) })))
}

fn state(app: &App) -> Value {
    let settings = app.settings.lock().unwrap().clone();
    let dir = &settings.models_dir;
    let measured = app.measured.lock().unwrap().clone();
    let models: Vec<Value> = models::scan(dir)
        .into_iter()
        .map(|m| {
            let speed = measured.get(&m.file).copied();
            let mut v = serde_json::to_value(m).expect("model serializes");
            v["measured_tokens_per_second"] = json!(speed);
            v
        })
        .collect();
    let catalog: Vec<Value> = CATALOG
        .iter()
        .map(|e| {
            let mut v = serde_json::to_value(e).expect("entry serializes");
            v["local"] = json!(models::has(dir, e));
            v
        })
        .collect();
    let tasks = app.tasks.list();
    let server = app.server.lock().unwrap().as_ref().map(|s| {
        let mut v = serde_json::to_value(&s.view).expect("view serializes");
        v["log"] = json!(job::tail(&s.log, 12));
        v
    });
    let port = settings.api_port;
    // The page carries the token of this run, so it may show the key.
    let (lan, key) = if settings.lan {
        let ip = api::lan_ip().map_or("<this machine>".into(), |ip| ip.to_string());
        (
            Some(format!("http://{ip}:{port}/v1")),
            Some(app.key.clone()),
        )
    } else {
        (None, None)
    };
    json!({
        "settings": settings,
        "models": models,
        "catalog": catalog,
        "tasks": tasks,
        "task_log": if tasks.is_empty() { String::new() } else { job::tail(app.tasks.log(), 12) },
        "server": server,
        "api": format!("http://127.0.0.1:{port}/v1"),
        "api_lan": lan,
        "api_key": key,
        "api_error": app.api_error.lock().unwrap().clone(),
        "hf_login": hf::token(app.data()).map(|(_, source)| source),
    })
}

/// Marks a dead server and reads a live one's readiness and speed.
fn watch(app: &App) {
    loop {
        let live = app.server.lock().unwrap().as_mut().and_then(|s| {
            s.reap();
            (s.view.status != "stopped").then_some((s.id(), s.view.port))
        });
        if let Some((id, port)) = live {
            let polled = server::poll(port);
            // A server started meanwhile is not the one polled.
            if let Some(s) = app.server.lock().unwrap().as_mut().filter(|s| s.id() == id) {
                s.update(polled);
            }
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// Starts `model`'s server in place of the running one, on a free port of
/// this machine the API forwards to.
fn start_server(app: &App, model: &str) -> Result<(), String> {
    let held = app.held.lock().unwrap();
    if *held {
        return Err("a task is preparing a model; try again when it is done".into());
    }
    stop_server(app);
    let settings = app.settings.lock().unwrap().clone();
    let auto = models::read_auto(&settings.models_dir, model)
        .ok_or_else(|| format!("prepare {model} first"))?;
    let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .and_then(|l| l.local_addr())
        .map_err(|e| format!("no free port for the model server: {e}"))?
        .port();
    let log = work_dir(&settings.models_dir, model).join("server.log");
    let server = Server::start(
        &settings.program("hotset-server"),
        &auto.serve,
        model,
        port,
        log,
    )?;
    *app.server.lock().unwrap() = Some(server);
    drop(held);
    Ok(())
}

/// Runs `work` with the server stopped and none starting, since hotset
/// plans for the memory free now, and starts the stopped one again
/// afterwards, also when `work` failed.
fn paused(app: &App, work: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    *app.held.lock().unwrap() = true;
    // Answers being written finish first, up to the time a switch waits.
    let active = app.active.lock().unwrap();
    let active = app
        .idle
        .wait_timeout_while(active, api::LOAD_WAIT, |n| *n > 0)
        .unwrap()
        .0;
    let was = stop_server(app);
    drop(active);
    let done = work();
    *app.held.lock().unwrap() = false;
    let restarted = was.map_or(Ok(()), |model| start_server(app, &model));
    done.and(restarted)
}

/// Stops the server, returning the model it served.
fn stop_server(app: &App) -> Option<String> {
    let server = app.server.lock().unwrap().take()?;
    let model = (server.view.status != "stopped").then(|| server.view.model.clone());
    server.stop();
    model
}

fn download(app: &App, ctx: &Ctx, repo: &str, paths: &[String]) -> Result<(), String> {
    ctx.step(format!("listing {repo}"), 0, 0);
    let token = hf::token(app.data()).map(|(t, _)| t);
    let remote: Vec<hf::RemoteFile> = hf::list(repo, token.as_deref())?
        .into_iter()
        .flat_map(|c| c.files)
        .collect();
    let files = paths
        .iter()
        .map(|p| {
            remote
                .iter()
                .find(|f| &f.path == p)
                .cloned()
                .ok_or_else(|| format!("{repo} has no {p}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let dir = app.settings.lock().unwrap().models_dir.clone();
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let total = files.iter().map(|f| f.size).sum();
    let mut base = 0;
    for f in files {
        let name = hf::local_name(&f.path);
        let dest = dir.join(name);
        if std::fs::metadata(&dest).is_ok_and(|m| m.len() == f.size) {
            ctx.note(&format!("{name} is already there"));
            base += f.size;
            continue;
        }
        // Resuming joins two files when the repository replaced this one, so
        // a partial download is named by the content it belongs to.
        let tag = &f.oid[..f.oid.len().min(12)];
        let part = dir.join(if tag.is_empty() {
            format!("{name}.part")
        } else {
            format!("{name}.{tag}.part")
        });
        remove_old_parts(&dir, name, &part);
        if std::fs::metadata(&part).map_or(0, |m| m.len()) != f.size {
            ctx.step(format!("downloading {name}"), base, total);
            let mut curl = Command::new("curl");
            curl.args([
                "-fL",
                "-sS",
                "--retry",
                "5",
                "-C",
                "-",
                "-K",
                "-",
                "-A",
                "hotset-studio",
                "-o",
            ])
            .arg(&part)
            .arg(hf::url(repo, &f.path));
            let config = hf::curl_config(token.as_deref());
            ctx.run(curl, Some(&config), Some((&part, base)))?;
        }
        let got = std::fs::metadata(&part).map_or(0, |m| m.len());
        if got != f.size {
            let _ = std::fs::remove_file(&part);
            return Err(format!(
                "{name}: got {got} of {} bytes; download it again",
                f.size
            ));
        }
        std::fs::rename(&part, &dest).map_err(|e| format!("{}: {e}", dest.display()))?;
        base += f.size;
    }
    ctx.step("downloaded", total, total);
    Ok(())
}

/// Deletes partial downloads of `name` other than `keep`: they belong to
/// content the repository no longer has.
fn remove_old_parts(dir: &Path, name: &str, keep: &Path) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let file = entry.file_name();
        let old = file
            .to_str()
            .and_then(|f| f.strip_prefix(name)?.strip_suffix(".part"))
            .is_some_and(|mid| {
                mid.is_empty()
                    || mid
                        .strip_prefix('.')
                        .is_some_and(|h| h.chars().all(|c| c.is_ascii_hexdigit()))
            });
        if old && entry.path() != keep {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Runs `hotset auto` for `model`, with the recorded trace once optimized.
/// The caller stops the server, see [`paused`].
fn prepare(app: &App, ctx: &Ctx, model: &str) -> Result<(), String> {
    let settings = app.settings.lock().unwrap().clone();
    let work = work_dir(&settings.models_dir, model);
    std::fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;
    let mut auto = Command::new(settings.program("hotset"));
    auto.arg("auto")
        .arg("--model")
        .arg(settings.models_dir.join(model))
        .arg("--dir")
        .arg(&work)
        .args(["--context", &settings.context.to_string()]);
    if !settings.memory.trim().is_empty() {
        auto.args(["--memory", settings.memory.trim()]);
    }
    let own = work.join("own.hst");
    if own.is_file() {
        auto.arg("--trace").arg(&own);
    }
    ctx.step(
        "measuring the drive and placing experts (hotset auto)",
        0,
        0,
    );
    ctx.run(auto, None, None)
}

/// Records how mixed prompts route, then plans from that.
fn optimize(app: &App, ctx: &Ctx, model: &str) -> Result<(), String> {
    let settings = app.settings.lock().unwrap().clone();
    let auto = models::read_auto(&settings.models_dir, model)
        .ok_or_else(|| format!("prepare {model} first"))?;
    let placement: Vec<&str> = ["--pack", "--plan", "--hw"]
        .iter()
        .map(|flag| auto.run_value(flag))
        .collect::<Option<_>>()
        .ok_or("the model fits in memory: there is nothing to optimize")?;
    let threads = auto.run_value("-t").unwrap_or("4").to_owned();
    paused(app, || record(app, ctx, model, &placement, &threads))
}

fn record(
    app: &App,
    ctx: &Ctx,
    model: &str,
    placement: &[&str],
    threads: &str,
) -> Result<(), String> {
    let settings = app.settings.lock().unwrap().clone();
    let work = work_dir(&settings.models_dir, model);
    let traces = work.join("traces");
    std::fs::create_dir_all(&traces).map_err(|e| format!("{}: {e}", traces.display()))?;
    let n = prompts::PROMPTS.len() as u64;
    let mut files = Vec::new();
    for (i, prompt) in prompts::PROMPTS.iter().enumerate() {
        ctx.step(
            format!("recording routing, prompt {} of {n}", i + 1),
            i as u64,
            n,
        );
        let trace = traces.join(format!("t{i:02}.hst"));
        let mut generate = Command::new(settings.program("hotset-generate"));
        generate
            .arg("-m")
            .arg(settings.models_dir.join(model))
            .args(["-t", threads, "-n", OPTIMIZE_TOKENS, "-p", prompt])
            .args([
                "--pack",
                placement[0],
                "--plan",
                placement[1],
                "--hw",
                placement[2],
            ])
            .arg("--trace")
            .arg(&trace);
        ctx.run(generate, None, None)?;
        files.push(trace);
    }
    ctx.step("joining the traces", n, n);
    let mut merge = Command::new(settings.program("hotset"));
    merge
        .arg("merge")
        .arg("--out")
        .arg(work.join("own.hst"))
        .args(&files);
    ctx.run(merge, None, None)?;
    prepare(app, ctx, model)
}

fn measure(app: &App, ctx: &Ctx, model: &str) -> Result<(), String> {
    // Keeps API requests for other models from switching it away meanwhile.
    let (_lease, port) = api::lease(app, Some(model)).map_err(|(_, e)| e)?;
    ctx.step("generating 128 tokens", 0, 0);
    let body = json!({
        "messages": [{ "role": "user", "content": MEASURE_PROMPT }],
        "max_tokens": 128,
        "temperature": 0,
    })
    .to_string();
    // A whole answer of a slow model.
    let wait = Duration::from_secs(600);
    let (status, reply) = server::request(port, "POST", "/v1/chat/completions", Some(&body), wait)
        .map_err(|e| format!("the server did not answer: {e}"))?;
    let reply: Value = serde_json::from_str(&reply).map_err(|e| format!("HTTP {status}: {e}"))?;
    let speed = reply["timings"]["predicted_per_second"]
        .as_f64()
        .ok_or_else(|| format!("HTTP {status}: no timings in {reply}"))?;
    ctx.note(&format!(
        "{model}: {speed:.2} tokens/s generating, {} tokens",
        reply["timings"]["predicted_n"]
    ));
    app.measured.lock().unwrap().insert(model.into(), speed);
    Ok(())
}

fn open_browser(url: &str) {
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", ""]);
        c
    } else if cfg!(target_os = "macos") {
        Command::new("open")
    } else {
        Command::new("xdg-open")
    };
    if let Ok(mut child) = cmd.arg(url).spawn() {
        std::thread::spawn(move || child.wait());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_requests_naming_this_machine_pass() {
        for ok in ["127.0.0.1:8070", "localhost:8070", "[::1]:8070"] {
            assert!(host_allowed(Some(ok), 8070), "{ok}");
        }
        for bad in [
            None,
            Some("evil.example:8070"),
            Some("127.0.0.1:9999"),
            Some("localhost"),
        ] {
            assert!(!host_allowed(bad, 8070), "{bad:?}");
        }
    }

    #[test]
    fn tokens_differ_per_run_and_compare_exactly() {
        let (a, b) = (new_token(), new_token());
        assert_eq!(a.len(), 32);
        assert_ne!(a, b);
        assert!(same_secret(&a, &a.clone()));
        assert!(!same_secret(&a, &b));
        assert!(!same_secret(&a, &a[..31]));
    }

    #[test]
    fn old_parts_of_a_file_go_and_others_stay() {
        let dir = std::env::temp_dir().join(format!("studio-parts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let names = [
            "m.gguf.part",
            "m.gguf.abc123.part",
            "m.gguf.def456.part",
            "m.gguf",
            "n.gguf.part",
            "m.gguf.x-y.part",
        ];
        for n in names {
            std::fs::write(dir.join(n), "").unwrap();
        }
        remove_old_parts(&dir, "m.gguf", &dir.join("m.gguf.def456.part"));
        let mut left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            left,
            [
                "m.gguf",
                "m.gguf.def456.part",
                "m.gguf.x-y.part",
                "n.gguf.part"
            ]
        );
    }
}
