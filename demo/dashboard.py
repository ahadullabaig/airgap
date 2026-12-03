"""Local dashboard: drop an aerial video, get the mission report, and read what the model wrote.

    .venv/bin/python -I demo/dashboard.py [--port 8765] [--work /tmp/airgap_dashboard]

then open http://127.0.0.1:8765. One page with no outside resources, bound to 127.0.0.1. Plain python3 works too
(standard library only); the .venv adds the model's tokenizer (`tokenizers`), so the page can show subword tokens.

- A dropped video is copied into --work (outside results/, so no committed result is touched) and captioned by
  the frozen demo, unchanged: `unshare -rn .venv/bin/python -I demo/run_mission.py --video V --offline --out D`.
  That needs the model in models/ and the .venv; one run at a time (one GPU).
- Saved runs (results/demo/*/run.json and earlier dashboard runs) open without the model or a GPU, so the
  dashboard can be shown on any machine. Results/ is only read.
- The GPU kernels, Memory & bus and Math tabs (demo/dashboard_extra.js) chart measured and simulated numbers
  and run small "toy" models in the browser to show a mechanism; toys are labelled and are not results.
- The panels come from demo/text_diagnostics.py, which is post hoc (see its docstring): presentation aids, not
  evaluations. The concept cards quote the committed evaluation (results/e1, e2, e3) and the generated macros of
  paper/ and of a related project (--related), read from their files; and the
  three demo videos' saved runs also show their E3 judgments (results/e3) and event lists (eval/e3_events).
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
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import text_diagnostics  # noqa: E402

MODEL = ROOT / "models" / "SmolVLM2-500M-Video-Instruct"
VENV_PY = ROOT / ".venv" / "bin" / "python"
VIDEO_EXT = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"}
MIME = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska",
        ".mov": "video/quicktime", ".avi": "video/x-msvideo"}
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

    def start(self, name: str, body_reader, length: int) -> str:
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:60] or "video"
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_EXT:
            raise ValueError(f"not a video file type this dashboard accepts: {ext or '(none)'}")
        with self.lock:
            if self.job and self.job["state"] == "running":
                raise RuntimeError("a run is already in progress")
            d = self.work / f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}"
            d.mkdir(parents=True)
            self.job = {"state": "uploading", "name": name, "dir": d, "log": [], "run_id": None}
        video = d / f"{stem}{ext}"
        with open(video, "wb") as f:
            left = length
            while left:
                chunk = body_reader.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        cmd = (["unshare", "-rn"] if self.unshare else []) + [
            str(VENV_PY), "-I", str(ROOT / "demo" / "run_mission.py"), "--video", str(video), "--offline",
            "--out", str(d)]
        self.job |= {"state": "running", "cmd": " ".join(cmd), "started": time.time()}
        threading.Thread(target=self._run, args=(cmd, d), daemon=True).start()
        return f"new/{d.name}"

    def _run(self, cmd, d: Path):
        job = self.job
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1)
        for line in proc.stdout:
            job["log"].append(line.rstrip())
            del job["log"][:-400]
        proc.wait()
        ok = proc.returncode == 0 and (d / "run.json").is_file()
        job |= {"state": "done" if ok else "failed", "returncode": proc.returncode,
                "run_id": f"new/{d.name}" if ok else None, "seconds": round(time.time() - job["started"], 1)}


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

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/extra.js":
                return self.send(200, EXTRA_JS.read_bytes(), "text/javascript; charset=utf-8")
            if u.path == "/api/status":
                job = state.job and {k: v for k, v in state.job.items() if k != "dir"}
                return self.json({"model": MODEL.is_dir(), "venv": VENV_PY.is_file(), "unshare": state.unshare,
                                  "tokenizer": tokenizer() is not None, "work": str(state.work), "job": job})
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
                return self.json({"id": q["id"][0], "video": run["video"], "settings": run["settings"],
                                  "uncertainty": run.get("uncertainty"), "summary_cfg": {
                                      k: v for k, v in run["summary"].items() if k in ("max_new_tokens", "truncated",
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
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            start, end = 0, size - 1
            if m and (m[1] or m[2]):
                start, end = (int(m[1]), int(m[2]) if m[2] else size - 1) if m[1] else (size - int(m[2]), size - 1)
                end = min(end, size - 1)
            n = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT if m else HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(n))
            if m:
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
            if urlparse(self.path).path != "/api/upload":
                return self.json({"error": "not found"}, 404)
            if not (MODEL.is_dir() and VENV_PY.is_file()):
                return self.json({"error": f"cannot caption here: needs the model in {MODEL.relative_to(ROOT)} "
                                           f"and the .venv (uv sync). Saved runs still open."}, 409)
            try:
                rid = state.start(self.headers.get("X-Filename", "video.mp4"), self.rfile,
                                  int(self.headers.get("Content-Length", 0)))
            except (ValueError, RuntimeError) as e:
                return self.json({"error": str(e)}, 409)
            self.json({"run_id": rid})

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--work", type=Path, default=Path("/tmp/airgap_dashboard"),
                    help="where dropped videos and their runs go (keep it outside results/)")
    ap.add_argument("--related", type=Path, default=RELATED_NUMBERS,
                    help="a related project's generated numbers.tex, quoted by the memory and bus concept cards")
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
    print(f"related numbers: {a.related if state.related else 'not found; those cards show the concept only'}")
    if shutil.which("unshare") is None:
        print("unshare not found")
    print(f"open http://127.0.0.1:{a.port}  (runs go to {work})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(state)).serve_forever()


if __name__ == "__main__":
    main()
