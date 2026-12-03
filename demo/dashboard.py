"""Local dashboard: drop an aerial video, get the mission report, and read what the model wrote.

    .venv/bin/python -I demo/dashboard.py [--port 8765] [--work /tmp/airgap_dashboard] [--related NUMBERS_TEX]

then open http://127.0.0.1:8765. One page with no outside resources, bound to 127.0.0.1; a request whose Host or
Origin names another machine is refused, and an upload must carry the page's X-Filename header, so another site
open in the browser cannot start a run. Plain python3 works too (standard library only); the .venv adds the
model's tokenizer (`tokenizers`), so the page can show subword tokens.

- A dropped video is copied into --work (outside results/, so no committed result is touched) and captioned by
  the frozen demo, unchanged: `unshare -rn .venv/bin/python -I demo/run_mission.py --video V --offline --out D`.
  That needs the model in models/ and the .venv; one run at a time (one GPU).
- Saved runs (results/demo/*/run.json and earlier dashboard runs) open without the model or a GPU, so the
  dashboard can be shown on any machine. Results/ is only read.
- The text panels come from demo/text_diagnostics.py, which is post hoc (see its docstring): presentation aids,
  not evaluations. The three demo videos' saved runs also show their E3 judgments (results/e3) and event lists
  (eval/e3_events).
- The GPU kernels, Memory & bus and Math tabs (demo/dashboard_extra.js) chart measured and simulated numbers
  and run small "toy" models in the browser to show a mechanism; toys are labelled and are not results. Measured
  numbers are read from paper/generated/numbers.tex and the committed evaluation (results/e1, e2).
- Memory & bus, and the bus part of Math, need the companion DMA-Sense study
  (https://github.com/charithra754-boop/dma_sense): --related points at its paper/generated/numbers.tex
  (default ~/Projects/dma_sense), and its config/params.toml is read from the same checkout. Without it those
  parts say what they need and the rest of the page works.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import text_diagnostics  # noqa: E402

MODEL = ROOT / "models" / "SmolVLM2-500M-Video-Instruct"
VENV_PY = ROOT / ".venv" / "bin" / "python"
VIDEO_EXT = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"}
MIME = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska",
        ".mov": "video/quicktime", ".avi": "video/x-msvideo"}
LOCAL_HOSTS = {"127.0.0.1", "localhost"}  # any port, so a forwarded port still works
PAGE = Path(__file__).resolve().parent / "dashboard.html"
EXTRA_JS = Path(__file__).resolve().parent / "dashboard_extra.js"
_tokenizer = None


def tokenizer():
    """The model's own tokenizer, if the `tokenizers` package and the model files are here; else None."""
    global _tokenizer
    if _tokenizer is None:
        try:
            from tokenizers import Tokenizer
            _tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        except Exception:  # noqa: BLE001 - no package or no model: the page shows words instead
            _tokenizer = False
    return _tokenizer or None


def tokenize(text: str) -> dict | None:
    tok = tokenizer()
    if not tok:
        return None
    enc = tok.encode(text, add_special_tokens=False)
    return {"tokens": [t.replace("Ġ", "␣").replace("Ċ", "⏎") for t in enc.tokens], "ids": enc.ids}


def clock(s: float) -> str:  # as run_mission.clock
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def summary_prompt(run: dict) -> str | None:
    """The summary prompt exactly as run_mission.py filled it in."""
    tmpl = run["summary"].get("prompt") if isinstance(run["summary"], dict) else None
    if not tmpl:
        return None
    lines = "\n".join(f"{clock(w['start_s'])}-{clock(w['end_s'])}: {w['caption']}"
                      for w in run["windows"] if "caption" in w)
    return tmpl.format(lines=lines)


def read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


PAPER_NUMBERS = ROOT / "paper" / "generated" / "numbers.tex"
RELATED_NUMBERS = Path.home() / "Projects" / "dma_sense" / "paper" / "generated" / "numbers.tex"  # --related


def tex_macros(path: Path | None) -> dict:
    """{name: {"value", "src"}} from a generated numbers.tex (\\newcommand{\\Name}{value}  % source)."""
    if not path or not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*%\s*(.*)$", line)
        if m:
            v = re.sub(r"\\ensuremath\{(.*)\}", r"\1", m[2]).replace("{,}", ",").replace("$\\times$", "×")
            out[m[1]] = {"value": v, "src": m[3].strip()}
    return out


def evaluation(related: Path | None = None) -> dict:
    """The committed numbers the concept cards quote, read from their result files: the evaluation (results/),
    the paper's generated macros, and, if present, a related project's generated macros."""
    e1, e2 = read_json(ROOT / "results/e1/scores_test.json"), read_json(ROOT / "results/e2/scores_test.json")
    e3, unc = read_json(ROOT / "results/e3/scores.json"), read_json(ROOT / "demo/uncertainty.json")
    out = {}
    if e1:
        diag = read_json(ROOT / "results/e1/diagnostics_test.json") or {}
        out["e1"] = {"scores": e1["scores"], "controls": e1["controls"], "outputs": e1["outputs"],
                     "clips": e1["clips_scored"], "selection": e1["selection"]["candidates"],
                     "length_gap": diag.get("mean_length_gap_words"),
                     "cider_no_length_penalty": diag.get("corpus_cider_no_length_penalty"),
                     "src": "results/e1/scores_test.json"}
    if e2:
        out["e2"] = {"strict": e2["strict"], "baselines": e2["baselines"], "clips": e2.get("clips"),
                     "selection": e2["selection"]["candidates"], "src": "results/e2/scores_test.json"}
    if e3:
        out["e3"] = {"total": e3["total"], "scorer": e3["reference_and_scorer"], "src": "results/e3/scores.json"}
    if unc:
        out["uncertainty"] = unc | {"src": "demo/uncertainty.json"}
    out["events"] = [{"label": label, "pattern": rx.pattern} for label, rx in text_diagnostics.EVENT_RES]
    out["paper"] = tex_macros(PAPER_NUMBERS)
    out["related"] = tex_macros(related)
    out["related_params"] = related_params(related)
    return out


def related_params(numbers: Path | None) -> dict:
    """The related project's committed parameter file (config/params.toml), for the bus and power simulations."""
    if not numbers:
        return {}
    path = numbers.resolve().parents[2] / "config" / "params.toml"
    try:
        import tomllib
        return tomllib.loads(path.read_text())
    except (OSError, ImportError, ValueError):
        return {}


def e3_for(run_id: str) -> dict | None:
    """For a committed demo run: its E3 event list and judgments."""
    if not run_id.startswith("saved/"):
        return None
    name = run_id.split("/", 1)[1]
    judg = read_json(ROOT / "results/e3" / f"{name}_judgments.json")
    events = read_json(ROOT / "eval/e3_events" / f"{name}.json")
    scores = read_json(ROOT / "results/e3/scores.json")
    if not (judg and events):
        return None
    vid = next((v for v in (scores or {}).get("videos", []) if v["video"] == name), None)
    return {"events": [e | judg["events"].get(str(e["id"]), {}) for e in events["events"]],
            "timeline": judg["timeline"], "notable": judg["notable"], "summary": judg["summary"],
            "scores": vid, "scorer": judg["scorer"], "events_written": events["written"],
            "src": f"results/e3/{name}_judgments.json, eval/e3_events/{name}.json"}


def unshare_works() -> bool:
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class State:
    def __init__(self, work: Path, related: Path | None = None):
        self.work = work
        self.related = related
        self.lock = threading.Lock()
        self.job: dict | None = None
        self.unshare = unshare_works()

    def runs(self) -> dict[str, Path]:
        """Run id -> run folder: committed demo runs first, then this dashboard's runs, newest first."""
        out = {f"saved/{p.parent.name}": p.parent for p in sorted((ROOT / "results" / "demo").glob("*/run.json"))}
        new = sorted(self.work.glob("*/run.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        out |= {f"new/{p.parent.name}": p.parent for p in new}
        return out

    def video_for(self, run_dir: Path, run: dict) -> Path | None:
        local = [p for p in run_dir.iterdir() if p.suffix.lower() in VIDEO_EXT]
        if local:
            return local[0]
        p = Path(run["video"]["path"])
        p = p if p.is_absolute() else ROOT / p
        return p if p.is_file() else None

    def snapshot(self) -> dict | None:
        """The current job for /api/status, copied under the lock (the run thread keeps changing it)."""
        with self.lock:
            return self.job and {k: list(v) if k == "log" else v for k, v in self.job.items() if k != "dir"}

    def start(self, name: str, body_reader, length: int) -> str:
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:60] or "video"
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_EXT:
            raise ValueError(f"not a video file type this dashboard accepts: {ext or '(none)'}")
        if length <= 0:
            raise ValueError("the upload is empty")
        with self.lock:  # a job is busy from its first byte, so two drops cannot both reach the GPU
            if self.job and self.job["state"] in ("uploading", "running"):
                raise RuntimeError("a run is already in progress")
            base = f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}"
            d, k = self.work / base, 1
            while d.exists():
                d, k = self.work / f"{base}-{k}", k + 1
            d.mkdir(parents=True)
            job = self.job = {"state": "uploading", "name": name, "dir": d, "log": [], "run_id": None}
        video = d / f"{stem}{ext}"
        try:
            with open(video, "wb") as f:
                left = length
                while left:
                    chunk = body_reader.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            if left:
                raise ValueError(f"the upload stopped after {length - left:,} of {length:,} bytes; nothing was run")
        except BaseException as e:  # a short body, a full disk or a dropped connection: release the job
            shutil.rmtree(d, ignore_errors=True)
            with self.lock:
                job |= {"state": "failed", "error": str(e) or type(e).__name__}
            raise
        cmd = (["unshare", "-rn"] if self.unshare else []) + [
            str(VENV_PY), "-I", str(ROOT / "demo" / "run_mission.py"), "--video", str(video), "--offline",
            "--out", str(d)]
        with self.lock:
            job |= {"state": "running", "cmd": " ".join(cmd), "started": time.time()}
        threading.Thread(target=self._run, args=(job, cmd, d), daemon=True).start()
        return f"new/{d.name}"

    def _run(self, job: dict, cmd, d: Path):
        proc, error = None, None
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    errors="replace", bufsize=1)
            for line in proc.stdout:
                with self.lock:
                    job["log"].append(line.rstrip())
                    del job["log"][:-400]
            proc.wait()
        except Exception as e:  # noqa: BLE001 - whatever happens, the job must end, or no video can be run again
            error = f"the dashboard lost the run: {e!r}"
            if proc and proc.poll() is None:
                proc.kill()
                proc.wait()
        finally:
            rc = proc.returncode if proc else None
            ok = error is None and rc == 0 and (d / "run.json").is_file()
            with self.lock:
                job |= {"state": "done" if ok else "failed", "returncode": rc, "run_id": f"new/{d.name}" if ok else None,
                        "seconds": round(time.time() - job["started"], 1)} | ({"error": error} if error else {})


def make_handler(state: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body: bytes, ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def json(self, obj, code=200):
            self.send(code, json.dumps(obj).encode())

        def run_dir(self, q) -> Path | None:
            return state.runs().get(q.get("id", [""])[0])

        def local(self) -> bool:
            """Serve only requests addressed to this machine by name (no DNS rebinding) and, when the browser
            says where they come from, sent by a page on this machine."""
            host = urlparse("//" + self.headers.get("Host", "")).hostname
            origin = self.headers.get("Origin")
            if host in LOCAL_HOSTS and (origin is None or urlparse(origin).hostname in LOCAL_HOSTS):
                return True
            self.json({"error": "this dashboard only answers requests to 127.0.0.1 or localhost from its own page"},
                      403)
            return False

        def do_GET(self):
            if not self.local():
                return
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/extra.js":
                return self.send(200, EXTRA_JS.read_bytes(), "text/javascript; charset=utf-8")
            if u.path == "/api/status":
                return self.json({"model": MODEL.is_dir(), "venv": VENV_PY.is_file(), "unshare": state.unshare,
                                  "tokenizer": tokenizer() is not None, "work": str(state.work),
                                  "job": state.snapshot()})
            if u.path == "/api/evaluation":
                return self.json(evaluation(state.related))
            if u.path == "/api/tokenize":
                return self.json(tokenize(q.get("text", [""])[0][:4000]))
            if u.path == "/api/runs":
                return self.json([{"id": k, "label": ("saved: " if k.startswith("saved/") else "new: ") + p.name}
                                  for k, p in state.runs().items()])
            if u.path == "/api/run":
                d = self.run_dir(q)
                if not d:
                    return self.json({"error": "unknown run"}, 404)
                run = json.loads((d / "run.json").read_text())
                diag = text_diagnostics.analyse(run)
                sp = summary_prompt(run)
                toks = {"caption_prompt": tokenize(run["settings"]["prompt"]),
                        "summary_prompt_count": len(tokenize(sp)["ids"]) if sp and tokenizer() else None,
                        "summary": tokenize(diag["summary"]["raw"]) if diag["summary"]["raw"] else None,
                        "captions": [len(t["ids"]) for t in map(tokenize, (w["caption"] for w in diag["timeline"]))]
                        if tokenizer() else None}
                summ = run["summary"] if isinstance(run["summary"], dict) else {}  # older runs: the text only
                return self.json({"id": q["id"][0], "video": run["video"], "settings": run["settings"],
                                  "uncertainty": run.get("uncertainty"), "summary_cfg": {
                                      k: v for k, v in summ.items() if k in ("max_new_tokens", "truncated",
                                                                             "prompt_tokens")},
                                  "summary_prompt": sp, "tokens": toks, "e3": e3_for(q["id"][0]),
                                  "timing_s": run["timing_s"], "env": run.get("env", {}),
                                  "per_window_s": run.get("per_window_s"), "memory_mib": run.get("memory_mib"),
                                  "offline_guard": run.get("offline_guard"),
                                  "has_video": state.video_for(d, run) is not None,
                                  "diag": diag,
                                  "report_md": (d / "report.md").read_text() if (d / "report.md").is_file() else ""})
            if u.path == "/video":
                d = self.run_dir(q)
                v = d and state.video_for(d, json.loads((d / "run.json").read_text()))
                if not v:
                    return self.json({"error": "no video for this run"}, 404)
                return self.send_video(v)
            self.json({"error": "not found"}, 404)

        do_HEAD = do_GET

        def send_video(self, path: Path):
            size = path.stat().st_size
            ctype = MIME.get(path.suffix.lower(), "application/octet-stream")
            # One range, "bytes=a-b", "bytes=a-" or "bytes=-n"; anything else (several ranges) gets the whole file.
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            partial = bool(m and (m[1] or m[2]))
            start, end = 0, size - 1
            if partial:
                if m[1]:
                    start, end = int(m[1]), min(int(m[2]), size - 1) if m[2] else size - 1
                else:
                    start = max(0, size - int(m[2]))
                if start >= size or start > end:  # also "bytes=-0", and any range of an empty file
                    return self.send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, b"", ctype,
                                     {"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"})
            n = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(n))
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with open(path, "rb") as f:
                f.seek(start)
                while n > 0:
                    chunk = f.read(min(n, 1 << 20))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    n -= len(chunk)

        def do_POST(self):
            if not self.local():
                return
            if urlparse(self.path).path != "/api/upload":
                return self.json({"error": "not found"}, 404)
            # The page sends the file name URL-encoded in this header. A custom header also means a page on another
            # site cannot send this request without a CORS preflight, which this server never answers.
            name = unquote(self.headers.get("X-Filename", ""))
            if not name:
                return self.json({"error": "missing X-Filename header"}, 400)
            if not (MODEL.is_dir() and VENV_PY.is_file()):
                return self.json({"error": f"cannot caption here: needs the model in {MODEL.relative_to(ROOT)} "
                                           f"and the .venv (uv sync). Saved runs still open."}, 409)
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self.json({"error": "missing Content-Length"}, 411)
            try:
                rid = state.start(name, self.rfile, length)
            except (ValueError, RuntimeError, OSError) as e:
                return self.json({"error": str(e)}, 409)
            self.json({"run_id": rid})

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--work", type=Path, default=Path("/tmp/airgap_dashboard"),
                    help="where dropped videos and their runs go (keep it outside results/)")
    ap.add_argument("--related", type=Path, default=RELATED_NUMBERS,
                    help="the DMA-Sense study's paper/generated/numbers.tex (github.com/charithra754-boop/dma_sense), "
                         "for the Memory & bus tab and the bus part of the Math tab")
    a = ap.parse_args()
    work = a.work.resolve()
    if (ROOT / "results") in [work, *work.parents]:
        sys.exit("--work must be outside results/: runs there would mix with the committed results")
    work.mkdir(parents=True, exist_ok=True)
    state = State(work, a.related if a.related.is_file() else None)
    print(f"model: {'found' if MODEL.is_dir() else 'missing'}; .venv: {'found' if VENV_PY.is_file() else 'missing'}; "
          f"network namespace (unshare -rn): {'yes' if state.unshare else 'no, --offline guard only'}")
    if not (MODEL.is_dir() and VENV_PY.is_file()):
        print("new videos cannot be captioned here; saved runs still open")
    print(f"related numbers: {a.related if state.related else 'not found (clone github.com/charithra754-boop/dma_sense to ~/Projects/dma_sense, or pass --related); the Memory & bus tab will say what it needs'}")
    if shutil.which("unshare") is None:
        print("unshare not found")
    print(f"open http://127.0.0.1:{a.port}  (runs go to {work})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(state)).serve_forever()


if __name__ == "__main__":
    main()
