#!/usr/bin/env python3
"""Vidu S3 Studio: a browser UI for Vidu S3 Avatar Mini on one local GPU.

Run with the Vidu S3 workspace's Python (start.sh does this). The page polls /api/state; one worker
thread runs the queued generations through pipeline.Pipeline, which keeps the models loaded.
"""

import argparse
from datetime import datetime
import fcntl
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import random
import re
import shutil
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from urllib.parse import parse_qs, unquote, urlparse
import uuid

import agent
from pipeline import supports_bf16

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
DATA = Path(os.environ.get("VIDU_STUDIO_DATA") or HERE / "data").expanduser().resolve()
UPLOADS = DATA / "uploads"
VERSION = (HERE / "VERSION").read_text().strip()
INSTANCE = uuid.uuid4().hex
LAUNCH_ARGS = []
AGENT = agent.Agent(DATA)

DEFAULTS = {
    "port": 8775,
    "workspace": "",
    "runner_repo": "",
    "output_dir": "",          # empty: <workspace>/outputs/studio
    "quant_cache_dir": "",     # empty: <workspace>/quant_cache_ada, else <workspace>/quant_cache
    "bf16_dir": "",            # empty: found under <workspace>
    "voice_port": 8093,        # Mondovoca; the voice panel proxies it, it rejects foreign Origin headers
    "mondovoca_dir": "",
    "agent_port": 8081,        # the prompt writer's loopback port
    "agent_launch": "",        # empty: connect to an already-running writer
    "agent_idle_s": 120,       # the writer is freed this many seconds after its last job
}

BACKBONE, BACKBONE_BF16 = Path("avatar-mini/backbone/quantized"), Path("avatar-mini/backbone/bf16")
REFINER = Path("refiner/avatar/quantized")
SILENT_AUDIO = "silence"   # the audio id of a silent take; never an upload id, which is hex
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def log(*parts):
    print(datetime.now().strftime("%H:%M:%S"), *parts, flush=True)


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


# ----- configuration ------------------------------------------------------------------------

def load_config():
    config = dict(DEFAULTS)
    try:
        saved = json.loads((DATA / "config.json").read_text())
        if isinstance(saved, dict):
            config.update(saved)
    except (OSError, ValueError):
        pass
    return config


def location(value, *choices, marker):
    if value:
        return Path(value).expanduser().resolve()
    return next((path.resolve() for path in choices if (path / marker).exists()), choices[0])


def workspace_path(config):
    return location(os.environ.get("VIDU_S3_ROOT") or config["workspace"],
                    HERE.parent / "vidu-s3-workspace", Path.home() / "vidu-s3-workspace",
                    marker="Vidu-S3")


def runner_path(config):
    workspace = workspace_path(config)
    names = ("vidu-s3-single-gpu-nvfp4", "vidu-s3-single-gpu")
    siblings = [parent / name for parent in (HERE.parent, workspace.parent) for name in names]
    return location(os.environ.get("VIDU_STUDIO_RUNNER") or config["runner_repo"],
                    *siblings, Path.home() / names[1], marker="scripts/run_avatar_mini.py")


def voice_checkout(config):
    return location(config["mondovoca_dir"], HERE.parent / "mondovoca", Path.home() / "mondovoca",
                    marker="scripts/mondovoca_service.py")


def paths(config):
    workspace = workspace_path(config)
    output = config["output_dir"]
    cache = config["quant_cache_dir"]
    return (workspace, workspace / "models",
            Path(output).expanduser().resolve() if output else workspace / "outputs" / "studio",
            Path(cache).expanduser().resolve() if cache else quant_cache(workspace))


def quant_cache(workspace):
    legacy = workspace / "quant_cache_ada"
    return legacy if legacy.is_dir() else workspace / "quant_cache"


def bf16_path(config):
    workspace, model_root, _, _ = paths(config)
    return location(config["bf16_dir"], model_root / BACKBONE_BF16, workspace / "bf16-models" / BACKBONE_BF16,
                    marker="config.json")


def model_notes(config):
    workspace, model_root, _, _ = paths(config)
    notes = []
    if not (runner_path(config) / "scripts/run_avatar_mini.py").is_file():
        notes.append(f"Avatar Mini runner missing at {runner_path(config)}. Follow the README setup and set VIDU_STUDIO_RUNNER.")
    if not (model_root / BACKBONE / "config.json").is_file():
        notes.append(f"FP8 needs the INT8 weights at {model_root / BACKBONE}. Run the runner's Avatar Mini downloader.")
    if not (workspace / "Vidu-S3").is_dir():
        notes.append(f"Upstream checkout missing at {workspace / 'Vidu-S3'}. Run the runner's environment setup.")
    if not supports_bf16(runner_path(config)):
        notes.append("BF16 requires a runner with Avatar Mini CPU block offload. The published runner supports FP8 in Studio.")
    elif config["bf16_dir"] and not (bf16_path(config) / "config.json").is_file():
        notes.append(f"BF16 checkpoint missing at {bf16_path(config)}. Check the BF16 backbone folder in Options.")
    return notes


def variants(config):
    """The backbone versions on disk. FP8 is converted from the INT8 export when it loads."""
    workspace, model_root, _, _ = paths(config)
    found = {}
    int8 = model_root / BACKBONE
    if (int8 / "config.json").is_file():
        found["fp8"] = {
            "label": "Avatar Mini · FP8", "backend": "fp8", "dir": int8, "kv_default": 10,
            "tooltip": "Rowwise FP8 weights made from the downloaded INT8 export. The converted weights are "
                       "kept in the quantization cache folder, so later loads skip the conversion. "
                       "Runs entirely on the GPU.",
        }
    bf16 = bf16_path(config)
    if supports_bf16(runner_path(config)) and (bf16 / "config.json").is_file():
        found["bf16"] = {
            "label": "Avatar Mini · BF16", "backend": "bf16", "dir": bf16, "kv_default": 19,
            "tooltip": "The downloaded BF16 export at its original precision. Its transformer blocks stay in "
                       "RAM and stream to the GPU for every step, so each chunk takes longer than FP8.",
        }
    return found


# ----- uploads ------------------------------------------------------------------------------

def output_hw(image: Path, resolution: int):
    """The video's (height, width), as upstream's resolve_resolution computes it."""
    import math
    from PIL import Image
    with Image.open(image) as img:
        width, height = img.size
    ratio = width / height
    height = math.sqrt(resolution * resolution / ratio)
    width = height * ratio
    return [max(16, round(height / 16) * 16), max(16, round(width / 16) * 16)]


def media_info(path: Path):
    if path.suffix.lower() in IMAGE_TYPES:
        from PIL import Image
        with Image.open(path) as image:
            return "image", {"width": image.width, "height": image.height}
    import soundfile as sf
    info = sf.info(str(path))
    return "audio", {"seconds": info.frames / info.samplerate, "rate": info.samplerate, "channels": info.channels}


def to_wav(source: Path, target: Path):
    from imageio_ffmpeg import get_ffmpeg_exe
    subprocess.run([get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-i", str(source), "-vn",
                    "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(target)], check=True)


def store_upload(name: str, body: bytes):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(body).hexdigest()[:20]
    suffix = Path(name).suffix.lower()[:8] or ".bin"
    meta_path = UPLOADS / f"{digest}.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        meta["name"] = name
        return meta
    path = UPLOADS / f"{digest}{suffix}"
    path.write_bytes(body)
    try:
        kind, info = media_info(path)
    except Exception:
        # Not an image and not readable as audio by libsndfile: take its audio track with ffmpeg.
        wav = UPLOADS / f"{digest}.wav"
        try:
            to_wav(path, wav)
        except (subprocess.CalledProcessError, OSError):
            path.unlink(missing_ok=True)
            raise ValueError(f"{name} is not an image or audio file this studio can read")
        path.unlink(missing_ok=True)
        path = wav
        kind, info = media_info(path)
    meta = {"id": digest, "name": name, "kind": kind, "file": path.name, "info": info}
    atomic_write(meta_path, json.dumps(meta))
    return meta


def upload_path(upload_id: str) -> Path:
    if not upload_id or not all(c in "0123456789abcdef" for c in upload_id):
        raise ValueError("Unknown upload")
    meta = json.loads((UPLOADS / f"{upload_id}.json").read_text())
    return UPLOADS / meta["file"]


# ----- Mondovoca voice proxy ------------------------------------------------------------------
# Mondovoca binds loopback and rejects foreign Origin headers, so the page talks to it through
# here. Stateless: one urllib call per request, no lock held while waiting.

VOICE_ENGINES = ("tiny-voca", "qwen3-tts", "robin")   # what the voice panel offers; AuK and Fish are out of scope
TAKE_ID = re.compile(r"^[a-f0-9]{32}$")
VOICE_MAX_BYTES = 64 * 1024 * 1024   # a generous ceiling for one take WAV; bounds what the studio buffers


class VoiceOffline(Exception):
    """Mondovoca could not be reached; the panel renders dimmed with this."""


class VoiceTimeout(Exception):
    """Mondovoca accepted the connection but was too slow. Distinct from offline so a slow clip is not labelled offline."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The proxy target is loopback; return a 3xx as-is instead of following it somewhere else."""
    def http_error_301(self, req, fp, code, msg, headers):
        return fp
    http_error_302 = http_error_301
    http_error_303 = http_error_301
    http_error_307 = http_error_301
    http_error_308 = http_error_301


# A dedicated opener: HTTP(S)_PROXY must not leak take text to a proxy, and redirects are not followed.
_voice_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def voice_port(config) -> int:
    """The Mondovoca port. config.json may be hand-edited, so validate on read, not just on save."""
    value = config.get("voice_port")
    if isinstance(value, bool) or value in (None, ""):
        return int(DEFAULTS["voice_port"])
    try:
        port = int(value)
    except (TypeError, ValueError):
        return int(DEFAULTS["voice_port"])
    return port if 1 <= port <= 65535 else int(DEFAULTS["voice_port"])


def _capped_read(response, limit=VOICE_MAX_BYTES):
    data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"The response is larger than the {limit // (1024 * 1024)} MB limit")
    return data


def voice_call(port, method, path, body=None, timeout=15):
    """One request to Mondovoca. Returns (status, content_type, bytes); its 4xx/5xx bodies come back as JSON."""
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    if body is not None:
        request.data = json.dumps(body).encode()
        request.add_header("Content-Type", "application/json")
    try:
        with _voice_opener.open(request, timeout=timeout) as response:
            return response.status, response.headers.get("Content-Type", ""), _capped_read(response)
    except urllib.error.HTTPError as exc:
        payload = _capped_read(exc, 1024 * 1024)
        try:
            message = json.loads(payload).get("error") or payload.decode("utf-8", "replace")
        except (ValueError, AttributeError):
            message = payload.decode("utf-8", "replace") or f"Mondovoca returned {exc.code}"
        return exc.code, "application/json", json.dumps({"error": str(message).strip()}).encode()
    except OSError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError):
            raise VoiceTimeout(f"Mondovoca timed out: {exc}") from exc
        raise VoiceOffline(f"Mondovoca is offline: {exc}") from exc


def voice_online(port) -> bool:
    try:
        status, _, _ = voice_call(port, "GET", "/api/health", timeout=1.5)
        return status == 200
    except (OSError, VoiceOffline, VoiceTimeout):
        return False


def voice_start(config) -> dict:
    """Idempotent: mondovoca_service.py start owns this project's process under a lock and no-ops when it runs."""
    port = voice_port(config)
    if voice_online(port):
        return {"online": True}
    script = voice_checkout(config) / "scripts" / "mondovoca_service.py"
    if not script.is_file():
        return {"online": False, "error": f"Mondovoca was not found at {script.parent.parent}. Set the Mondovoca checkout in Options or run a compatible instance on port {port}."}
    python = shutil.which("python3") or sys.executable
    env = dict(os.environ, MONDOVOCA_PORT=str(port))   # the service binds this port, not a hard-coded 8093
    try:
        proc = subprocess.run([python, str(script), "start"], capture_output=True, text=True, timeout=180, env=env)
    except subprocess.TimeoutExpired:
        return {"online": False, "error": f"Starting Mondovoca timed out. See {voice_checkout(config) / '.mondovoca/server.log'}."}
    online = voice_online(port)
    detail = " ".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
    return {"online": online, "output": proc.stdout.strip(),
            "error": None if online else (detail or "Mondovoca did not become ready.")}


def voice_take_request(port, body):
    """Light validation, then straight to Mondovoca, which validates every setting itself."""
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    model = str(body.get("model") or "")
    if model not in VOICE_ENGINES:
        raise ValueError("Choose the voice engine Tiny Voca, Qwen3-TTS or Robin")
    text = str(body.get("text") or "").strip()
    if not text:
        raise ValueError("Write the script the voice should say")
    forward = {"model": model, "input": text}
    if model == "tiny-voca":
        forward["voice"] = str(body.get("voice") or "F2")   # the panel default; Mondovoca's own default is M2
    elif model == "qwen3-tts":
        mode = body.get("mode") or "design"
        if mode not in ("custom", "design"):
            raise ValueError("Choose the custom or design mode")
        forward.update(mode=mode, language=body.get("language") or "English")
        if body.get("instruct"):
            forward["instruct"] = str(body["instruct"])
        if mode == "design" and not forward.get("instruct", "").strip():
            raise ValueError("Design mode needs a voice description")
        if mode == "custom" and body.get("voice"):
            forward["voice"] = str(body["voice"])
    else:  # robin; language codes differ from Qwen's full names on purpose
        forward["language"] = body.get("language") or "en"
        if body.get("instruct"):
            forward["instruct"] = str(body["instruct"])
        # Every other setting that shapes the voice goes through untouched; Mondovoca validates it.
        for key in ("mode", "sampler", "temperature", "top_k", "top_p", "cfg", "steps", "as_written", "lora"):
            if body.get(key) is not None:
                forward[key] = body[key]
    seed = body.get("seed")
    if seed is not None and seed != "":
        forward["seed"] = _seed_int(seed)
    return forward


def _error_text(raw, default):
    try:
        return json.loads(raw).get("error") or default
    except (ValueError, AttributeError):
        return default


def _seed_int(value):
    """Seeds are whole numbers (Mondovoca enforces 0..2^31-1). int() alone would silently truncate
    1.5 and accept True, so reject bools and non-whole numbers and take digits-only strings."""
    if isinstance(value, bool):
        raise ValueError("The seed must be a whole number")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise ValueError("The seed must be a whole number")


def voice_job(port, take_id):
    if not TAKE_ID.fullmatch(take_id or ""):
        raise ValueError("Unknown take")
    status, _, raw = voice_call(port, "GET", f"/api/jobs/{take_id}", timeout=5)
    if status != 200:
        raise ValueError(_error_text(raw, "Unknown take"))
    job = json.loads(raw)
    return job if isinstance(job, dict) else {}


def voice_clip(port, take_id, timeout=60):
    job = voice_job(port, take_id)
    if job.get("state") != "done":
        raise ValueError("The take is not finished")
    status, _, raw = voice_call(port, "GET", f"/clips/{take_id}.wav", timeout=timeout)
    if status != 200:
        raise ValueError(_error_text(raw, "The clip is missing"))
    return raw


# ----- jobs ---------------------------------------------------------------------------------

class Studio:
    def __init__(self):
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.config = load_config()
        self.jobs = []              # every job, oldest first
        self.history_rev = 0
        self.pipeline = None
        self.pipeline_error = None
        self.cancel_ids = set()
        self.loaded = []
        self.writer_starting = False
        self._load_history()
        threading.Thread(target=self._worker, name="generator", daemon=True).start()

    # history
    def _load_history(self):
        try:
            self.jobs = json.loads((DATA / "history.json").read_text())
        except (OSError, ValueError):
            self.jobs = []
        # A force stop restarts the studio and leaves the ids it found waiting; only those resume.
        try:
            requeue = set(json.loads((DATA / "requeue.json").read_text()))
        except (OSError, ValueError, TypeError):
            requeue = set()
        (DATA / "requeue.json").unlink(missing_ok=True)
        for job in self.jobs:
            if job["status"] == "queued" and job["id"] in requeue:
                continue
            if job["status"] in ("queued", "running"):
                job.update(status="failed", error="The studio stopped before this generation finished.")

    def _save_history(self):
        self.history_rev += 1
        atomic_write(DATA / "history.json", json.dumps(self.jobs, indent=1))

    def state(self, since):
        with self.lock:
            active = [j for j in self.jobs if j["status"] in ("queued", "running")]
            out = {"instance": INSTANCE, "version": VERSION, "history_rev": self.history_rev,
                   "active": active, "loaded": self.loaded, "busy": bool(active)}
            if since != self.history_rev:
                out["jobs"] = self.jobs
            return out

    def active_jobs(self):
        with self.lock:
            return [j for j in self.jobs if j["status"] in ("queued", "running")]

    def public_config(self):
        workspace, model_root, output, cache = paths(self.config)
        found = variants(self.config)
        return {
            "version": VERSION, "instance": INSTANCE,
            "model_notes": model_notes(self.config),
            "variants": [{"id": k, "label": v["label"], "tooltip": v["tooltip"], "kv_default": v["kv_default"],
                          "dir": str(v["dir"])} for k, v in found.items()],
            "refiner": (model_root / REFINER / "config.json").is_file(),
            "settings": {**{k: self.config[k] for k in DEFAULTS},
                         "workspace": str(workspace), "runner_repo": str(runner_path(self.config)),
                         "mondovoca_dir_effective": str(voice_checkout(self.config)),
                         "output_dir_effective": str(output), "quant_cache_effective": str(cache)},
            "voice": {"port": voice_port(self.config),
                      "autostart": os.environ.get("VIDU_STUDIO_VOICE_AUTOSTART", "1") != "0"},
            "example": (workspace / "Vidu-S3" / "assets" / "avatar_example_image.png").is_file(),
        }

    def save_settings(self, body):
        with self.lock:
            for key in ("output_dir", "quant_cache_dir", "bf16_dir", "mondovoca_dir"):
                if key in body:
                    self.config[key] = str(body[key]).strip()
            if "voice_port" in body:
                try:
                    port = int(body["voice_port"])
                except (TypeError, ValueError):
                    raise ValueError("The Mondovoca port must be a number")
                if not 1 <= port <= 65535:
                    raise ValueError("The Mondovoca port must be between 1 and 65535")
                self.config["voice_port"] = port
            if "agent_port" in body:
                try:
                    port = int(body["agent_port"])
                except (TypeError, ValueError):
                    raise ValueError("The prompt writer port must be a number")
                if not 1 <= port <= 65535:
                    raise ValueError("The prompt writer port must be between 1 and 65535")
                self.config["agent_port"] = port
            if "agent_launch" in body:
                launch = body["agent_launch"]
                agent.agent_launch({"agent_launch": launch})
                self.config["agent_launch"] = launch
            if "agent_idle_s" in body:
                try:
                    idle = int(body["agent_idle_s"])
                except (TypeError, ValueError):
                    raise ValueError("The writer idle timeout must be a number of seconds")
                if idle < 0:
                    raise ValueError("The writer idle timeout cannot be negative")
                self.config["agent_idle_s"] = idle
            atomic_write(DATA / "config.json", json.dumps(self.config, indent=2))
            if self.pipeline is not None:
                _, _, _, cache = paths(self.config)
                self.pipeline.quant_cache_dir = cache
                self.pipeline.variants = variants(self.config)
        return self.public_config()

    def submit(self, body):
        found = variants(self.config)
        if body.get("variant") not in found:
            raise ValueError("Choose a model version that is on disk")
        # Silent: no upload. The pipeline writes silence as long as the duration, so the video is a
        # silent image-to-video take driven by the caption alone.
        silent = body.get("audio") == SILENT_AUDIO
        image = upload_path(body.get("image"))
        audio = None if silent else upload_path(body.get("audio"))
        caption = str(body.get("caption") or "").strip()
        if not caption:
            raise ValueError("Write a caption")
        duration = float(body.get("duration") or 0)
        if duration < 1 or not (2 * duration).is_integer():
            raise ValueError("Duration must be at least 1 second, in half-second steps")
        resolution = int(body.get("resolution") or 768)
        if resolution < 1:
            raise ValueError("Resolution must be a whole number above 0")
        output = body.get("output") or "both"
        if output not in ("both", "refined", "mini"):
            raise ValueError("Unknown output choice")
        _, model_root, _, _ = paths(self.config)
        if output != "mini" and not (model_root / REFINER / "config.json").is_file():
            output = "mini"
        kv = int(body.get("kv_cache_max_frames") or found[body["variant"]]["kv_default"])
        if kv < 7 or (kv - 4) % 3:
            raise ValueError("The attention window keeps 4 head frames plus whole 3-frame chunks: 7, 10, 13, 16, 19 …")
        timesteps = body.get("timesteps") or None
        if timesteps:
            timesteps = [float(t) for t in str(timesteps).replace(" ", "").split(",")]
            if len(timesteps) < 2 or timesteps[0] != 0 or timesteps[-1] != 1 or any(
                    a >= b for a, b in zip(timesteps, timesteps[1:])):
                raise ValueError("Timesteps must rise strictly from 0 to 1, for example 0,0.75,0.953125,1")
        references = []
        for row in body.get("references") or []:
            images = [str(upload_path(i)) for i in row.get("images", [])][:3]
            if images:
                references.append({"start": float(row["start"]), "images": images})
        references.sort(key=lambda r: r["start"])
        count = max(1, int(body.get("count") or 1))
        seed = body.get("seed")
        seed = None if seed in (None, "") else int(seed)
        low_hw = output_hw(image, resolution)
        batch = uuid.uuid4().hex[:10]
        created = time.time()
        jobs = []
        for n in range(count):
            settings = {
                "variant": body["variant"], "variant_label": found[body["variant"]]["label"],
                "image": body["image"], "audio": body["audio"], "image_path": str(image), "audio_path": "" if silent else str(audio),
                "image_name": body.get("image_name") or image.name,
                "audio_name": "Silence" if silent else body.get("audio_name") or audio.name, "silent": silent,
                "caption": caption, "duration": duration, "resolution": resolution, "output": output,
                "low_hw": low_hw,
                "seed": seed + n if seed is not None else random.randrange(2**32),
                "kv_cache_max_frames": kv, "timesteps": timesteps, "cuda_graph": bool(body.get("cuda_graph")),
                "references": references, "reference_ids": body.get("references") or [],
            }
            jobs.append({"id": uuid.uuid4().hex[:12], "batch": batch, "created": created, "status": "queued",
                         "stage": "Waiting", "done": 0, "total": 0, "settings": settings, "outputs": {}})
        with self.lock:
            if self.writer_starting:
                raise ValueError("Wait for the prompt writer to finish starting before generating.")
            self.jobs.extend(jobs)
            self._save_history()
            self.wake.notify()
        return {"ids": [j["id"] for j in jobs]}

    def cancel(self, ids):
        with self.lock:
            for job in self.jobs:
                if job["id"] in ids and job["status"] in ("queued", "running"):
                    if job["status"] == "queued":
                        job.update(status="cancelled", stage="Stopped", finished=time.time())
                    else:
                        self.cancel_ids.add(job["id"])
                        job["stage"] = "Stopping"
            self._save_history()

    def force_stop(self, ids):
        """End a running generation that Stop cannot reach (a block that never returns) by
        restarting the studio. The process exits, which frees every model it holds; a detached
        helper starts it again through start.sh once this pid is gone. Jobs waiting in the queue
        are queued again after the restart."""
        with self.lock:
            running = [j for j in self.jobs if j["id"] in ids and j["status"] == "running"]
            if not running:
                raise ValueError("No running generation to force-stop")
            for job in running:
                job.update(status="cancelled", stage="Stopped", finished=time.time(),
                           error="Force-stopped: the studio restarted and unloaded its models.")
            queued = [j["id"] for j in self.jobs if j["status"] == "queued"]
            atomic_write(DATA / "requeue.json", json.dumps(queued))
            self._save_history()
        log(f"Job(s) {', '.join(j['id'] for j in running)} force-stopped; restarting the studio")
        with open(DATA / "studio.log", "ab") as out:
            subprocess.Popen([str(HERE / "start.sh"), *LAUNCH_ARGS, "--wait-for", str(os.getpid())],
                             stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT, start_new_session=True)

        def leave():
            time.sleep(0.3)   # let the HTTP reply go out first
            AGENT.stop_if_owned()
            os._exit(0)
        threading.Thread(target=leave, daemon=True).start()

    def remove(self, ids=None, failed=False):
        with self.lock:
            keep = []
            for job in self.jobs:
                gone = job["status"] in ("failed", "cancelled") if failed else job["id"] in (ids or ())
                if not gone or job["status"] in ("queued", "running"):
                    keep.append(job)
            self.jobs = keep
            self._save_history()

    def unload(self):
        with self.lock:
            busy = any(j["status"] == "running" for j in self.jobs)
        if busy:
            raise ValueError("Wait for the running generation to finish")
        if self.pipeline is not None:
            self.pipeline.unload()
            self.loaded = self.pipeline.loaded()

    def start_writer(self):
        port = agent.agent_port(self.config)
        with self.lock:
            if self.writer_starting or any(j["status"] in ("running", "queued") for j in self.jobs):
                raise agent.AgentBusy("Wait for the current generation or writer startup to finish.")
            self.writer_starting = True
        try:
            if not AGENT.probe(port):
                agent.launch_argv(self.config, port)
                self.unload()
            return {**AGENT.start(self.config), "loaded": self.loaded}
        finally:
            with self.lock:
                self.writer_starting = False

    def output_file(self, job_id, name):
        with self.lock:
            job = next((j for j in self.jobs if j["id"] == job_id), None)
        if job is None or name not in job.get("outputs", {}):
            raise FileNotFoundError(name)
        return Path(job["outputs"][name]["path"])

    # worker
    def _make_pipeline(self):
        from pipeline import Pipeline
        workspace, model_root, _, cache = paths(self.config)
        if not (workspace / "Vidu-S3").is_dir():
            raise FileNotFoundError(f"Missing {workspace / 'Vidu-S3'}. Run the runner's environment setup.")
        refiner = model_root / REFINER
        return Pipeline(workspace=workspace, runner_repo=runner_path(self.config),
                        vidu_root=workspace / "Vidu-S3", model_root=model_root, variants=variants(self.config),
                        refiner_dir=refiner if (refiner / "config.json").is_file() else None,
                        quant_cache_dir=cache, log=log)

    def _job_dir(self, job):
        _, _, output, _ = paths(self.config)
        stamp = datetime.fromtimestamp(job["created"]).strftime("%Y%m%d-%H%M%S")
        base = f"{stamp}_{job['settings']['variant']}_seed{job['settings']['seed']}"
        target, n = output / base, 1
        while target.exists():          # never reuse an existing folder
            n += 1
            target = output / f"{base}_{n}"
        target.mkdir(parents=True)
        return target

    def _worker(self):
        while True:
            with self.lock:
                job = next((j for j in self.jobs if j["status"] == "queued"), None)
                if job is None:
                    self.wake.wait()
                    continue
                job.update(status="running", stage="Starting", started=time.time())
                self._save_history()
            self._run(job)

    def _run(self, job):
        # The writer and the avatar models are never in memory together: free the writer before
        # the pipeline builds. Only a process the studio started is ever stopped here.
        if AGENT.stop_if_owned():
            log(f"Job {job['id']}: the prompt writer was freed before the pipeline builds")

        def progress(stage, done, total):
            with self.lock:
                job.update(stage=stage, done=done, total=total)

        def cancelled():
            return job["id"] in self.cancel_ids

        try:
            if self.pipeline is None:
                progress("Starting the model worker", 0, 0)
                self.pipeline = self._make_pipeline()
            out_dir = self._job_dir(job)
            job["dir"] = str(out_dir)
            log(f"Job {job['id']}: {job['settings']['variant_label']}, {job['settings']['resolution']}, "
                f"{job['settings']['duration']} s, seed {job['settings']['seed']} -> {out_dir}")
            report = self.pipeline.generate(job, out_dir, progress, cancelled)
            outputs = {name: {"path": info["path"], "width": info["width"], "height": info["height"],
                              "seconds": info["duration_seconds"]} for name, info in report["outputs"].items()}
            atomic_write(out_dir / "studio_job.json", json.dumps({**report, "job_id": job["id"]}, indent=2,
                                                                 default=str))
            with self.lock:
                job.update(status="done", stage="Done", outputs=outputs, finished=time.time(),
                           wall_ms=report["wall_ms"])
        except Exception as exc:
            from pipeline import Cancelled
            if isinstance(exc, Cancelled):
                log(f"Job {job['id']} stopped")
                with self.lock:
                    job.update(status="cancelled", stage="Stopped", finished=time.time())
            else:
                traceback.print_exc()
                message = str(exc) or type(exc).__name__
                if type(exc).__name__ == "OutOfMemoryError":
                    message = "The GPU ran out of memory. Try a lower resolution or a smaller attention window."
                with self.lock:
                    job.update(status="failed", stage="Failed", error=message, finished=time.time())
                try:
                    import torch
                    if torch.cuda.is_available():
                        import gc
                        gc.collect()
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        finally:
            with self.lock:
                self.cancel_ids.discard(job["id"])
                if self.pipeline is not None:
                    self.loaded = self.pipeline.loaded()
                self._save_history()


STUDIO = None


class Handler(BaseHTTPRequestHandler):
    server_version = "ViduStudio"

    def log_message(self, fmt, *args):
        pass

    def send_json(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, cache=False):
        if not path.is_file():
            return self.send_json({"error": "Not found"}, 404)
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        header = self.headers.get("Range")
        if header and header.startswith("bytes="):
            first, _, last = header[6:].split(",")[0].partition("-")
            if first:
                start, end = int(first), int(last) if last else size - 1
            else:
                start = max(0, size - int(last))
            end = min(end, size - 1)
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-cache")
        query = parse_qs(urlparse(self.path).query)
        if "download" in query:
            self.send_header("Content-Disposition", f'attachment; filename="{query["download"][0]}"')
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = stream.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def do_GET(self):
        url = urlparse(self.path)
        path = unquote(url.path)
        query = parse_qs(url.query)
        try:
            if path in ("/", "/index.html"):
                return self.send_file(STATIC / "index.html")
            if path in ("/themes.css", "/themes.js", "/tooltips.js", "/favicon.ico"):
                return self.send_file(STATIC / path[1:], cache=False)
            if path == "/api/health":
                return self.send_json({"instance": INSTANCE, "version": VERSION, "pid": os.getpid(),
                                       "launcher": launcher_id()})
            if path == "/api/state":
                since = int(query.get("since", ["-1"])[0])
                return self.send_json(STUDIO.state(since))
            if path == "/api/config":
                return self.send_json(STUDIO.public_config())
            if path.startswith("/uploads/"):
                return self.send_file(upload_path(path.split("/")[2]), cache=True)
            if path.startswith("/media/"):
                _, _, job_id, name = path.split("/", 3)
                return self.send_file(STUDIO.output_file(job_id, name))
            if path == "/api/upload-info":
                upload_id = query.get("id", [""])[0]
                upload_path(upload_id)
                return self.send_json(json.loads((UPLOADS / f"{upload_id}.json").read_text()))
            if path == "/api/example":
                return self.send_json(self.example())
            if path.startswith("/api/voice/"):
                return self.voice_get(path)
            if path.startswith("/api/agent/"):
                return self.agent_get(path)
            self.send_json({"error": "Not found"}, 404)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            self.send_json({"error": str(exc) or "Not found"}, 404)

    def voice_get(self, path):
        port = voice_port(STUDIO.config)
        try:
            if path == "/api/voice/health":
                if not voice_online(port):
                    return self.send_json({"online": False})
                status, _, raw = voice_call(port, "GET", "/api/health", timeout=3)
                health = json.loads(raw) if status == 200 else {}
                if not isinstance(health, dict):
                    health = {}
                return self.send_json({**health, "online": status == 200})
            if path == "/api/voice/config":
                status, _, raw = voice_call(port, "GET", "/api/config", timeout=5)
                if status != 200:
                    return self.send_json(json.loads(raw), status)
                catalog = json.loads(raw)
                models = catalog.get("models", []) if isinstance(catalog, dict) else []
                return self.send_json({"models": [m for m in models if isinstance(m, dict) and m.get("id") in VOICE_ENGINES],
                                       "tiny_voices": catalog.get("tiny_voices", []) if isinstance(catalog, dict) else []})
            if path == "/api/voice/takes":
                status, _, raw = voice_call(port, "GET", "/api/jobs", timeout=5)
                if status != 200:
                    return self.send_json(json.loads(raw), status)
                history = json.loads(raw)
                takes = []
                for job in (history if isinstance(history, list) else [])[:12]:
                    controls = job.get("controls") or {}
                    takes.append({"id": job["id"], "state": job["state"], "model": controls.get("model"),
                                  "seed": controls.get("seed", 0), "created": job.get("created"),
                                  "error": job.get("error")})
                return self.send_json({"takes": takes})
            found = re.fullmatch(r"/api/voice/take/([a-f0-9]{32})(/wav)?", path)
            if found:
                if found.group(2):
                    return self.stream_clip(port, found.group(1))
                return self.send_json(voice_job(port, found.group(1)))
            return self.send_json({"error": "Not found"}, 404)
        except VoiceOffline as exc:
            return self.send_json({"error": str(exc), "offline": True}, 503)
        except VoiceTimeout as exc:
            return self.send_json({"error": str(exc)}, 504)
        except (ValueError, KeyError) as exc:
            return self.send_json({"error": str(exc) or "Not found"}, 404)
        except Exception:
            return self.send_json({"error": "The voice proxy failed"}, 500)

    def stream_clip(self, port, take_id):
        """Serve a finished take's WAV by streaming it, so a long clip is not buffered whole."""
        job = voice_job(port, take_id)
        if job.get("state") != "done":
            raise ValueError("The take is not finished")
        request = urllib.request.Request(f"http://127.0.0.1:{port}/clips/{take_id}.wav", method="GET")
        try:
            upstream = _voice_opener.open(request, timeout=60)
        except urllib.error.HTTPError as exc:
            raise ValueError(_error_text(exc.read(1 << 20), "The clip is missing"))
        except OSError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError):
                raise VoiceTimeout(f"Mondovoca timed out: {exc}") from exc
            raise VoiceOffline(f"Mondovoca is offline: {exc}") from exc
        with upstream:
            if upstream.status != 200:
                # The no-redirect opener hands a 3xx (or any non-200) back as a normal response; never
                # play a body that is not the clip. Raised before headers, so voice_get still returns JSON.
                raise ValueError(_error_text(upstream.read(1 << 20), "The clip is missing"))
            try:
                declared = int(upstream.headers.get("Content-Length")) if upstream.headers.get("Content-Length") else None
            except ValueError:
                declared = None
            if declared is not None and declared > VOICE_MAX_BYTES:
                raise ValueError("The clip is larger than the size limit")
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            if declared is not None:
                self.send_header("Content-Length", str(declared))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            remaining = VOICE_MAX_BYTES
            while remaining > 0:
                chunk = upstream.read(min(1 << 20, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break

    def voice_post(self, path, body):
        port = voice_port(STUDIO.config)
        try:
            if path == "/api/voice/start":
                return self.send_json(voice_start(STUDIO.config))
            if path == "/api/voice/takes":
                forward = voice_take_request(port, body)
                if forward.get("model") != "tiny-voca":
                    # Free the Studio-owned writer before the voice backend loads a CUDA model.
                    if AGENT.busy():
                        return self.send_json({"error": "The prompt writer is busy. Wait for it, "
                                                        "then make the take."}, 409)
                    if AGENT.stop_if_owned():
                        log("The prompt writer was freed for a CUDA voice take.")
                status, _, raw = voice_call(port, "POST", "/api/jobs", forward, timeout=30)
                return self.send_json(json.loads(raw), 200 if status == 202 else status)
            if path == "/api/voice/ingest":
                take_id = str(body.get("take_id") or "") if isinstance(body, dict) else ""
                job = voice_job(port, take_id)
                controls = job.get("controls") or {}
                name = f"mondovoca-{controls.get('model', 'voice')}-{controls.get('seed', 0)}.wav"
                return self.send_json(store_upload(name, voice_clip(port, take_id)))
            return self.send_json({"error": "Not found"}, 404)
        except VoiceOffline as exc:
            return self.send_json({"error": str(exc), "offline": True}, 503)
        except VoiceTimeout as exc:
            return self.send_json({"error": str(exc)}, 504)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return self.send_json({"error": str(exc) or "Not found"}, 400)
        except Exception:
            return self.send_json({"error": "The voice proxy failed"}, 500)

    def agent_get(self, path):
        try:
            if path == "/api/agent/health":
                return self.send_json(AGENT.status(STUDIO.config))
            found = re.fullmatch(r"/api/agent/job/([a-f0-9]{12})", path)
            if found:
                return self.send_json(AGENT.job(found.group(1)))
            return self.send_json({"error": "Not found"}, 404)
        except ValueError as exc:
            return self.send_json({"error": str(exc) or "Not found"}, 404)
        except Exception:
            return self.send_json({"error": "The writer could not be read"}, 500)

    def agent_post(self, path, body):
        try:
            if path == "/api/agent/start":
                return self.send_json(STUDIO.start_writer())
            if path == "/api/agent/stop":
                return self.send_json(AGENT.stop())
            if path == "/api/agent/write":
                request = agent.write_request(body, upload_path)
                return self.send_json({"job": AGENT.begin_write(STUDIO.config, request)["id"]})
            if path == "/api/agent/voice":
                request = agent.voice_request(body, upload_path)
                return self.send_json({"job": AGENT.begin_voice(STUDIO.config, request)["id"]})
            if path == "/api/agent/cancel":
                return self.send_json(AGENT.cancel_write())
            return self.send_json({"error": "Not found"}, 404)
        except agent.AgentOffline as exc:
            return self.send_json({"error": str(exc), "offline": True}, 503)
        except agent.AgentBusy as exc:
            return self.send_json({"error": str(exc)}, 409)
        except agent.AgentTimeout as exc:
            return self.send_json({"error": str(exc)}, 504)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return self.send_json({"error": str(exc) or "Not found"}, 400)
        except Exception:
            return self.send_json({"error": "The writer failed"}, 500)

    def example(self):
        workspace, _, _, _ = paths(STUDIO.config)
        assets = workspace / "Vidu-S3" / "assets"
        image_path, audio_path, prompt_path = (assets / f"avatar_example_{name}" for name in
                                                ("image.png", "audio.wav", "prompt.json"))
        for path in (image_path, audio_path, prompt_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Set the workspace and run the runner's setup.")
        image = store_upload(image_path.name, image_path.read_bytes())
        audio = store_upload(audio_path.name, audio_path.read_bytes())
        caption = prompt_path.read_text(encoding="utf-8")
        return {"image": image, "audio": audio, "caption": caption}

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/upload":
                name = unquote(self.headers.get("X-File-Name") or "upload")
                return self.send_json(store_upload(name, self.body()))
            body = json.loads(self.body() or b"{}")
            if path.startswith("/api/voice/"):
                return self.voice_post(path, body)
            if path.startswith("/api/agent/"):
                return self.agent_post(path, body)
            if path == "/api/generate":
                return self.send_json(STUDIO.submit(body))
            if path == "/api/cancel":
                STUDIO.cancel(set(body.get("ids") or []))
                return self.send_json({"ok": True})
            if path == "/api/force-stop":
                STUDIO.force_stop(set(body.get("ids") or []))
                return self.send_json({"ok": True})
            if path == "/api/remove":
                STUDIO.remove(set(body.get("ids") or []), failed=bool(body.get("failed")))
                return self.send_json({"ok": True})
            if path == "/api/unload":
                STUDIO.unload()
                return self.send_json({"ok": True, "loaded": STUDIO.loaded})
            if path == "/api/settings":
                return self.send_json(STUDIO.save_settings(body))
            self.send_json({"error": "Not found"}, 404)
        except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
            self.send_json({"error": str(exc)}, 400)


def launcher_id():
    return hashlib.sha256(os.fsencode(HERE) + b"\0" + os.fsencode(DATA)).hexdigest()


def process_args(pid):
    try:
        proc = Path("/proc") / str(pid)
        if proc.stat().st_uid == os.getuid():
            return [os.fsdecode(part) for part in (proc / "cmdline").read_bytes().split(b"\0") if part]
    except OSError:
        pass
    return []


def owned(pid, args, *, from_health=False):
    argv = process_args(pid)
    if len(argv) < 2:
        return False
    script = Path(argv[1])
    try:
        if not script.is_absolute():
            script = (Path("/proc") / str(pid) / "cwd").readlink() / script
        if script.resolve() != HERE / "server.py":
            return False
    except OSError:
        return False
    if from_health:
        return True
    return argv[2:8] == launch_identity(args)


def launch_identity(args):
    return ["--data", str(DATA), "--port", str(args.port), "--host", args.host]


def launch_options(args, python):
    return [*launch_identity(args), "--workspace", str(workspace_path(args.config)),
            "--runner", str(runner_path(args.config)), "--python", python]


def launch_python(args):
    value = args.python or os.environ.get("VIDU_STUDIO_PYTHON")
    if not value:
        return str(workspace_path(args.config) / "venv/bin/python")
    value = os.path.expanduser(value)
    return os.path.abspath(value) if "/" in value else shutil.which(value) or value


def listener(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(url + "/api/health", timeout=0.5) as response:
            info = json.loads(response.read(4096))
        if isinstance(info, dict) and info.get("launcher") == launcher_id():
            pid = info.get("pid")
            if type(pid) is int and pid > 0:
                return pid
    except (OSError, ValueError):
        pass
    return None


def manage(args):
    url_host = "127.0.0.1" if args.host in ("", "0.0.0.0") else args.host
    url = f"http://{url_host}:{args.port}"
    if args.wait_for:
        while owned(args.wait_for, args, from_health=True):
            time.sleep(0.1)
    # Serialize wrapper operations for a data root. The HTTP socket also protects the port.
    with (DATA / "studio.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return manage_locked(args, url)


def manage_locked(args, url):
    pidfile = DATA / "studio.pid"
    pid = listener(url)
    verified_by_http = pid is not None and owned(pid, args, from_health=True)
    try:
        recorded_pid = int(pidfile.read_text())
    except (OSError, ValueError):
        recorded_pid = None
    if not verified_by_http:
        pid = recorded_pid if recorded_pid and recorded_pid > 0 and owned(recorded_pid, args) else None
    if args.action == "stop":
        if pid is None:
            print("Vidu S3 Studio is not running for these settings.")
        else:
            # The Linux pidfd keeps a recycled PID from receiving a signal.
            try:
                fd = os.pidfd_open(pid)
                try:
                    if owned(pid, args, from_health=verified_by_http):
                        for sig, timeout in ((signal.SIGTERM, 20), (signal.SIGKILL, None)):
                            signal.pidfd_send_signal(fd, sig)
                            if select.select([fd], [], [], timeout)[0]:
                                break
                finally:
                    os.close(fd)
            except ProcessLookupError:
                pass
            print("Vidu S3 Studio stopped.")
        if recorded_pid == pid or not recorded_pid or not owned(recorded_pid, args, from_health=True):
            pidfile.unlink(missing_ok=True)
        return 0
    if pid is not None and (verified_by_http or listener(url) == pid):
        print(f"Vidu S3 Studio is already running (pid {pid}). Open {url}")
        return 0
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((args.host, args.port))
        except OSError as exc:
            raise ValueError(f"Cannot bind {args.host}:{args.port}: {exc}. Check the port or select another with --port.")
    python = launch_python(args)
    if not os.path.isfile(python) or not os.access(python, os.X_OK):
        raise ValueError(f"Missing executable Python at {python}. Run the runner's environment setup "
                         "or set VIDU_S3_ROOT / VIDU_STUDIO_PYTHON.")
    logpath = DATA / "studio.log"
    with logpath.open("ab") as out:
        proc = subprocess.Popen([python, str(HERE / "server.py"), *launch_options(args, python)],
                                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
    deadline = time.monotonic() + 30
    while proc.poll() is None and time.monotonic() < deadline:
        if listener(url) == proc.pid:
            atomic_write(pidfile, str(proc.pid))
            print(f"Vidu S3 Studio is running (pid {proc.pid}). Open {url}")
            return 0
        time.sleep(0.2)
    if proc.poll() is None:
        proc.terminate()
    raise ValueError(f"Vidu S3 Studio failed to start. See {logpath}.")


def main():
    global STUDIO, DATA, UPLOADS, AGENT, LAUNCH_ARGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--data")
    parser.add_argument("--workspace")
    parser.add_argument("--runner")
    parser.add_argument("--python")
    parser.add_argument("--wait-for", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--start", dest="action", action="store_const", const="start", help=argparse.SUPPRESS)
    parser.add_argument("--stop", "--kill", dest="action", action="store_const", const="stop")
    args = parser.parse_args()
    if args.data:
        DATA = Path(args.data).expanduser().resolve()
    UPLOADS = DATA / "uploads"
    AGENT = agent.Agent(DATA)
    args.config = load_config()
    try:
        port = args.port if args.port is not None else os.environ.get("PORT") or args.config["port"]
        args.port = int(port)
        if not 1 <= args.port <= 65535:
            raise ValueError
    except (TypeError, ValueError):
        parser.error("port must be between 1 and 65535")
    for value, variable in ((args.workspace, "VIDU_S3_ROOT"), (args.runner, "VIDU_STUDIO_RUNNER")):
        if value:
            os.environ[variable] = value
    DATA.mkdir(parents=True, exist_ok=True)
    if args.action:
        try:
            return manage(args)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
    LAUNCH_ARGS = launch_options(args, args.python or sys.executable)
    os.environ["VIDU_S3_ROOT"] = str(workspace_path(args.config))
    # Protect queue and settings when two processes try to serve the same data on different ports.
    with (DATA / "studio.instance.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another Studio process is using {DATA}. Choose another --data folder.\n")
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        try:
            STUDIO = Studio()
            log(f"Vidu S3 Studio {VERSION} on http://{args.host}:{args.port}")

            def _term(*_):
                # The owned writer runs in a separate process group.
                AGENT.stop_if_owned()
                os._exit(0)

            signal.signal(signal.SIGTERM, _term)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            AGENT.stop_if_owned()


if __name__ == "__main__":
    sys.exit(main())
