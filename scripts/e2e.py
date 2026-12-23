"""End-to-end test: the studio downloads a tiny MoE model, prepares it with
`hotset auto` and answers a chat completion through hotset-server.

Usage: python scripts/e2e.py --studio target/release/hotset-studio --bin-dir tools

`--bin-dir` holds hotset, hotset-server and hotset-generate. Needs network
access to Hugging Face and curl on the PATH (the studio downloads with it).
"""

import argparse
import glob
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request

REPO = "ggml-org/stories15M_MOE"
FILE = "stories15M_MOE-Q8_0.gguf"  # 39 MB, 4 experts per layer
MODEL = FILE.removesuffix(".gguf")


def log(msg):
    print(f"e2e: {msg}", flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(url, body=None, token=None, timeout=30):
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if token:
        headers["X-Studio-Token"] = token
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url}: HTTP {e.code}: {e.read().decode(errors='replace')}")


def server_processes(marker):
    """Command lines of running hotset-server processes that mention `marker`."""
    if sys.platform == "win32":
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='hotset-server.exe'\""
             " | ForEach-Object { $_.CommandLine }"],
            capture_output=True, text=True, timeout=60).stdout.splitlines()
    elif os.path.isdir("/proc"):
        out = []
        for path in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                with open(path, "rb") as f:
                    out.append(f.read().replace(b"\0", b" ").decode(errors="replace"))
            except OSError:
                pass  # the process ended while listing
    else:
        out = subprocess.run(["ps", "-axww", "-o", "command="],
                             capture_output=True, text=True, timeout=60).stdout.splitlines()
    marker = marker.lower()
    return [c for c in out if "hotset-server" in c and marker in c.lower()]


def wait(what, check, timeout, every=1.0):
    deadline = time.monotonic() + timeout
    while True:
        result = check()
        if result:
            return result
        if time.monotonic() > deadline:
            raise RuntimeError(f"timed out after {timeout} s waiting for {what}")
        time.sleep(every)


class Studio:
    def __init__(self, program, data):
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = subprocess.Popen(
            [program, "--no-open", "--port", str(self.port), "--data", data],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        lines = queue.Queue()

        def pump():
            for line in self.proc.stdout:
                print(f"studio: {line.rstrip()}", flush=True)
                lines.put(line)
            lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        pattern = re.compile(rf"hotset studio on http://127\.0\.0\.1:{self.port}/#(\S+) ")
        deadline = time.monotonic() + 30
        while True:
            try:
                line = lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                raise RuntimeError("studio printed no URL within 30 s")
            if line is None:
                raise RuntimeError(f"studio exited with {self.proc.wait()}")
            if m := pattern.search(line):
                self.token = m.group(1)
                return

    def get(self, path):
        return http(self.base + path, token=self.token)

    def post(self, path, body):
        return http(self.base + path, body, token=self.token)

    def wait_task(self, task_id, timeout):
        seen = None

        def done():
            nonlocal seen
            task = next((t for t in self.get("/api/state")["tasks"] if t["id"] == task_id), None)
            if task is None:
                raise RuntimeError(f"task {task_id} is not in the state")
            now = (task["state"], task.get("step"))
            if now != seen:
                seen = now
                log(f"  {task['title']}: {task['state']} {task.get('step') or ''}")
            if task["state"] in ("failed", "cancelled"):
                raise RuntimeError(f"task {task['title']} {task['state']}: {task.get('error')}")
            return task["state"] == "done"

        wait(f"task {task_id}", done, timeout)


def dump(path):
    for f in sorted(glob.glob(path)):
        if os.path.isfile(f):
            print(f"----- {f}", flush=True)
            with open(f, errors="replace") as fh:
                print(fh.read()[-20000:], flush=True)


def run(studio, bin_dir, root):
    data, models = os.path.join(root, "data"), os.path.join(root, "models")
    os.makedirs(models)
    s = Studio(studio, data)
    log(f"studio on port {s.port}")
    try:
        api_port = free_port()
        s.post("/api/settings", {"models_dir": models, "bin_dir": bin_dir, "memory": "",
                                 "context": 512, "api_port": api_port, "lan": False})

        log(f"download {REPO}/{FILE}")
        s.wait_task(s.post("/api/download", {"repo": REPO, "files": [FILE]})["id"], 600)
        assert os.path.getsize(os.path.join(models, FILE)) > 0, "downloaded file is empty"

        log("prepare")
        s.wait_task(s.post("/api/prepare", {"model": FILE})["id"], 300)
        model = next((m for m in s.get("/api/state")["models"] if m["file"] == FILE), None)
        assert model and model["auto"] is not None, f"model not prepared: {model}"

        api = s.get("/api/state")["api"].rstrip("/")
        assert api.endswith(f":{api_port}/v1"), f"API URL {api} is not on port {api_port}"
        ids = [m["id"] for m in http(api + "/models")["data"]]
        assert MODEL in ids, f"/v1/models lists {ids}, not {MODEL}"

        log("chat completion (loads the model)")
        reply = http(api + "/chat/completions", {
            "model": MODEL, "max_tokens": 16, "temperature": 0,
            "messages": [{"role": "user", "content": "Once upon a time"}]}, timeout=300)
        text = reply["choices"][0]["message"]["content"]
        assert text.strip(), f"empty answer: {reply}"
        log(f"  answer: {text.strip()!r}")

        server = s.get("/api/state")["server"]
        assert server and server["status"] == "ready", f"server not ready: {server}"
        marker = os.path.basename(root)
        assert server_processes(marker), "no hotset-server process found while it serves"

        log("stop")
        s.post("/api/stop", {})
        wait("server stop", lambda: (s.get("/api/state")["server"] or {}).get("status", "stopped") == "stopped", 30)
    finally:
        s.proc.kill()
        s.proc.wait(timeout=30)
    wait("hotset-server to exit", lambda: not server_processes(os.path.basename(root)), 30)
    log("passed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--studio", required=True, help="hotset-studio program")
    p.add_argument("--bin-dir", required=True, help="folder with hotset, hotset-server, hotset-generate")
    args = p.parse_args()
    studio = shutil.which(args.studio)  # adds .exe on Windows
    if not studio:
        sys.exit(f"e2e: {args.studio} not found")
    root = tempfile.mkdtemp(prefix="hotset-e2e-")
    try:
        run(os.path.abspath(studio), os.path.abspath(args.bin_dir), root)
    except Exception:
        traceback.print_exc()
        log("FAILED")
        dump(os.path.join(root, "data", "logs", "*"))
        dump(os.path.join(root, "models", ".hotset", "*", "*.log"))
        sys.exit(1)
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
