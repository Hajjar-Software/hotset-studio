//! hotset studio: a browser page to download MoE models, place their experts
//! with `hotset auto`, and serve them through an OpenAI-compatible API.

mod hf;
mod job;
mod models;
mod prompts;
mod server;
mod settings;

use std::collections::HashMap;
use std::io::Read;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response};

use crate::job::{Ctx, Job};
use crate::models::{CATALOG, work_dir};
use crate::server::Server;
use crate::settings::Settings;

const PAGE: &str = include_str!("../ui/index.html");
const USAGE: &str = "usage: hotset-studio [--port 8070] [--data DIR] [--no-open]";
/// Tokens generated per optimize prompt; 24 prompts give the few thousand
/// decode tokens a plan needs.
const OPTIMIZE_TOKENS: &str = "96";
const MEASURE_PROMPT: &str = "Write a Python function that checks whether a string is a palindrome, then explain how it works.";

struct App {
    settings: Mutex<Settings>,
    settings_path: PathBuf,
    job: Arc<Mutex<Job>>,
    server: Mutex<Option<Server>>,
    /// Speed tests per model, tokens per second.
    measured: Mutex<HashMap<String, f64>>,
    port: u16,
    /// Secret of this run that every `/api` request must carry, so other
    /// users and programs on the machine cannot drive the studio.
    token: String,
}

type Reply = (u16, String);

fn main() {
    if let Err(e) = run() {
        eprintln!("hotset-studio: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let (mut port, mut data, mut open) = (8070u16, settings::data_dir(), true);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" => port = args.next().and_then(|p| p.parse().ok()).ok_or(USAGE)?,
            "--data" => data = args.next().map(PathBuf::from).ok_or(USAGE)?,
            "--no-open" => open = false,
            _ => return Err(USAGE.into()),
        }
    }
    let settings_path = data.join("settings.json");
    let http = tiny_http::Server::http(("127.0.0.1", port))
        .map_err(|e| format!("port {port}: {e}; pass --port to use another"))?;
    let app = Arc::new(App {
        settings: Mutex::new(Settings::load(&settings_path)?),
        settings_path,
        job: Arc::default(),
        server: Mutex::default(),
        measured: Mutex::default(),
        port,
        token: new_token(),
    });
    // The fragment reaches the page's script but never the server's logs.
    let url = format!("http://127.0.0.1:{port}/#{}", app.token);
    println!("hotset studio on {url} (Ctrl+C stops it and its model server)");
    if open {
        open_browser(&url);
    }
    let watcher = app.clone();
    std::thread::spawn(move || watch(&watcher));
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
    if !host_allowed(header("Host").as_deref(), app.port) {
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
        (true, "/api/files") => {
            #[derive(Deserialize)]
            struct Link {
                link: String,
            }
            let (repo, file) = hf::parse(&parse::<Link>(&body)?.link).map_err(bad)?;
            let choices = hf::list(&repo).map_err(|e| (502, e))?;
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
            if app.job.lock().unwrap().running {
                return Err((409, "wait for the running task or cancel it".into()));
            }
            start_server(app, &model).map_err(bad)?;
            Ok(Page::Json(json!({})))
        }
        (true, "/api/stop") => {
            stop_server(app);
            Ok(Page::Json(json!({})))
        }
        (true, "/api/measure") => {
            let model = match app.server.lock().unwrap().as_ref() {
                Some(s) if s.view.status == "ready" => s.view.model.clone(),
                _ => return Err((409, "start a model and wait until it is ready".into())),
            };
            let a = app.clone();
            start_job(app, format!("Speed test {model}"), move |ctx| {
                measure(&a, ctx, &model)
            })
        }
        (true, "/api/cancel") => {
            let job = app.job.lock().unwrap();
            job.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            Ok(Page::Json(json!({})))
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
    if app.job.lock().unwrap().running {
        return Err((409, "another task is running".into()));
    }
    let dir = app.settings_path.with_file_name("logs");
    std::fs::create_dir_all(&dir).map_err(|e| (500, format!("{}: {e}", dir.display())))?;
    let log = dir.join("task.log");
    std::fs::write(&log, "").map_err(|e| (500, format!("{}: {e}", log.display())))?;
    Ctx::spawn(&app.job, title, log, work);
    Ok(Page::Json(json!({})))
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
    let job = app.job.lock().unwrap().clone();
    let job_log = job::tail(&job.log, 12);
    let server = app.server.lock().unwrap().as_ref().map(|s| {
        let mut v = serde_json::to_value(&s.view).expect("view serializes");
        v["log"] = json!(job::tail(&s.log, 12));
        v
    });
    json!({
        "settings": settings,
        "models": models,
        "catalog": catalog,
        "job": if job.title.is_empty() { Value::Null } else { json!({ "log": job_log, "job": job }) },
        "server": server,
        "api": format!("http://127.0.0.1:{}/v1", settings.api_port),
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
            // Every server uses the same port: only the one polled takes it.
            if let Some(s) = app.server.lock().unwrap().as_mut().filter(|s| s.id() == id) {
                s.update(polled);
            }
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn start_server(app: &App, model: &str) -> Result<(), String> {
    stop_server(app);
    let settings = app.settings.lock().unwrap().clone();
    let auto = models::read_auto(&settings.models_dir, model)
        .ok_or_else(|| format!("prepare {model} first"))?;
    // Another server on the port would answer the health checks for ours.
    TcpListener::bind(("127.0.0.1", settings.api_port)).map_err(|e| {
        format!(
            "API port {}: {e}; choose another in the settings",
            settings.api_port
        )
    })?;
    let log = work_dir(&settings.models_dir, model).join("server.log");
    let server = Server::start(
        &settings.program("hotset-server"),
        &auto.serve,
        model,
        settings.api_port,
        log,
    )?;
    *app.server.lock().unwrap() = Some(server);
    Ok(())
}

/// Runs `work` with the server stopped, since hotset plans for the memory
/// free now, and starts it again afterwards, also when `work` failed.
fn paused(app: &App, work: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    let was = stop_server(app);
    let done = work();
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
    let remote: Vec<hf::RemoteFile> = hf::list(repo)?.into_iter().flat_map(|c| c.files).collect();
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
            // shortcut: no Hugging Face login, so gated models do not download;
            // pass a token header here when users ask for them.
            let mut curl = Command::new("curl");
            curl.args([
                "-fL",
                "-sS",
                "--retry",
                "5",
                "-C",
                "-",
                "-A",
                "hotset-studio",
                "-o",
            ])
            .arg(&part)
            .arg(hf::url(repo, &f.path));
            ctx.run(curl, Some((&part, base)))?;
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
    ctx.run(auto, None)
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
        ctx.run(generate, None)?;
        files.push(trace);
    }
    ctx.step("joining the traces", n, n);
    let mut merge = Command::new(settings.program("hotset"));
    merge
        .arg("merge")
        .arg("--out")
        .arg(work.join("own.hst"))
        .args(&files);
    ctx.run(merge, None)?;
    prepare(app, ctx, model)
}

fn measure(app: &App, ctx: &Ctx, model: &str) -> Result<(), String> {
    let port = app.settings.lock().unwrap().api_port;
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
