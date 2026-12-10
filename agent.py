#!/usr/bin/env python3
"""The prompt-writing agent: a local vision LLM that turns one sentence into a Vidu S3 caption.

The studio sends the portrait, reference images and instruction to a compatible loopback writer and
validates the JSON plan it gets back against the studio's caption contract. Its second duty is a
voice description for Mondovoca, written for the subject in the portrait (begin_voice).

The writer and Vidu S3's avatar models are never in memory together. The panel unloads the avatar
models before the writer starts (inline confirm), Studio._run() stops the writer at the top before
the pipeline builds, and the writer is freed after the job: an idle timeout plus a Free the model
button. The studio only stops a process it started — a server already answering on the port is used,
never stopped. Stdlib only, plus PIL for the image downscale.
"""

from datetime import datetime
import base64
import io
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

DEFAULT_PORT = 8081
DEFAULT_IDLE_S = 120
MAX_TOKENS = 8192
CALL_TIMEOUT = 900              # a long caption with several refine turns can take minutes
MAX_ATTEMPTS = 2                # one automatic retry with the complaint appended
MAX_HISTORY_TURNS = 4
CONTEXT_TOKEN_BUDGET = 26_000   # rough token estimate kept under the 32K window with room for the reply
SKILL_RELATIVE = Path("Vidu-S3/.agents/skills/s3-avatar-prompt-writing/SKILL.md")
EXAMPLE_RELATIVE = Path("Vidu-S3/assets/avatar_example_prompt.json")
MIB = 1 << 20
GIB = 1 << 30
RELEASE_TOLERANCE = GIB         # what a stopped model may still leave resident before we call it "not released"

HEADINGS = ("Multimodal Input Description", "Visual Style", "Static Description", "Retention Analysis",
            "Shot Overview", "Dynamic Description", "Frame Overlays")

SYSTEM_PROMPT = """You write video-generation captions for Vidu S3 Avatar Mini. You are given the avatar's first frame
(the portrait) as an image, optionally up to three reference images, and one instruction from the
user. Reply with one JSON object and nothing else.

Every segment's caption has exactly these seven # headings, in this order, body text under each:
Multimodal Input Description, Visual Style, Static Description, Retention Analysis, Shot Overview,
Dynamic Description, Frame Overlays.

- The portrait is the first frame and the character's identity. It is never <Image1>.
- A segment with no active reference image writes the word None in Multimodal Input Description and
  in Retention Analysis. A segment with reference images lists each one as "<Image1>: …" describing
  what is visible in it, at most three.
- Static Description defines subjects as <Subject1>, <Subject2>, … then scenes as <Scene1>, …
  appearance, attire and placement only, no transient actions. Never <ObjectN>.
- Retention Analysis binds each new garment, prop or scene to its source image and names what
  carries over, as "<Subject3>: <Image1> fully_preserved — …", or partially_preserved, or
  weak_reference.
- Shot Overview is one or two sentences using those labels.
- Dynamic Description is about 200 English words in present tense, opening with
  "At 0.0-T seconds, " where T is that segment's length to one decimal. Unfold the action through
  concrete physical changes. Camera framing, then the release of any leftover pose, then the action.
- Frame Overlays: subtitles, watermarks, graphics, or one sentence saying the frame is clean.
- Number <SubjectN> and <SceneN> again inside every segment. Keep the caller's <ImageN> numbering.
- Lip sync comes from the audio, not from text. Never write spoken words, music or sound effects
  into a caption. While speaking, describe natural mouth and jaw articulation; when silent, relaxed
  closed lips with the hands still free.
- Segments: one segment when the total is 5 seconds or less. Above 5 seconds split into consecutive
  3-5 second segments that sum to the total, with boundaries at action transitions. A reference image
  takes effect only from its own time onward: start that segment 0.5 s early, show the original
  state, and fire the change at local "At 0.5 seconds, ". Carry only persistent changes (a newly
  worn garment, a prop still present, a replaced background) into the next segment's Static
  Description, and open the next Dynamic Description by releasing the previous pose.

Reply shape:
{"duration": <total seconds>,
 "segments": [{"time_range": [<start>, <end>], "prompt": "<seven sections>"}],
 "reference_changes": [{"start": <body seconds>, "image": <1-based image number>}],
 "notes": "<one short sentence about anything you chose yourself>"}
Times are body seconds from 0. Segments must not overlap and must end at duration."""

# The writer's second duty: a voice description for Mondovoca, written for the subject in the portrait.
# Byte-stable like SYSTEM_PROMPT; everything per-request (the engine's shape, the script, earlier
# descriptions) goes in the user turn.
VOICE_SYSTEM_PROMPT = """You cast voices. You are shown the first frame of a talking-avatar video and write the
description a text-to-speech engine will use to give this character a voice. Reply with one JSON
object and nothing else.

Work from what is actually visible in this image, not from a default voice:
- apparent age and gender presentation; body size and build (a big chest and neck carry a deeper,
  more resonant voice; a slight frame a lighter one); face, expression and energy;
- attire, grooming, profession or role cues, era and setting (a drill sergeant, a grandmother in a
  kitchen, a teenage gamer, a news anchor, a medieval knight, a cartoon fox, a robot);
- the style of the image: photoreal people get natural voices, stylized, cartoon, anime, fantasy or
  non-human characters get a voice that fits that style.
Name an accent only when the attire, setting, text in the image or the script clearly points to
one. Never infer an accent from skin colour or facial features alone; otherwise leave accent out.
If a script is given, its words set the emotion, energy and pace of the delivery.

Describe sound only: pitch, timbre and texture (gravelly, breathy, nasal, husky, reedy, booming,
velvety, thin, raspy), resonance, age in the voice, pace and rhythm, articulation, emotion and
energy, accent when justified. The engine cannot see: never mention the image, the photo, clothing,
colours, hair or the background in the description itself.

Do not write a voice that would fit anyone. Words like "clear", "pleasant", "natural", "friendly",
"warm and engaging" or "professional" may appear only when they are truly the most distinctive
trait, and never as the whole description. At least two traits must follow from something you can
see in this image. When earlier descriptions for other characters are listed, yours must not reuse
their wording unless this subject genuinely sounds the same.

Reply shape:
{"observations": "<one sentence: the visible cues you used>",
 "description": "<the voice description, in the shape the user turn asks for>",
 "speaker": "<only when the user turn lists preset speakers: the key of the closest one>"}"""

VOICE_SHAPES = {
    "design": ("Engine: Qwen3-TTS VoiceDesign, which builds a new voice from the description alone. Write "
               "2 to 4 sentences, 30 to 80 words, in this order: gender and age; pitch and timbre; accent "
               "or speech style; pace and rhythm; the emotion and energy of the delivery for this line.",
               15, 120),
    "custom": ("Engine: Qwen3-TTS CustomVoice, a preset speaker. Choose the preset whose sex, age and "
               "character fit this subject best and put its key in \"speaker\". The description is "
               "delivery instructions only, 1 to 2 sentences, 8 to 40 words: emotion, energy, pace, "
               "emphasis, accent or attitude. The preset already fixes the timbre, so do not describe it.",
               4, 60),
    "robin": ("Engine: Robin, which appends the description to the tags \"speech, spoken word\". Write one "
              "lower-case phrase of comma-separated traits, 8 to 25 words, no full sentences, in the "
              "style of \"a warm, low voice, unhurried and close to the mic\": timbre and pitch, age in "
              "the voice, pace, energy, and mic closeness or room when it fits the character.",
              4, 40),
}
VOICE_MAX_TOKENS = 1024
VOICE_MAX_RECENT = 8
VOICE_SIMILAR = 0.6             # word-set overlap with another character's description that counts as a copy
VOICE_LEAKS = re.compile(r"\b(image|photo|photograph|picture|portrait|pictured|wearing|wears|shirt|hair|"
                         r"background)\b", re.I)

# Built once per server run and reused byte-for-byte, so --cache-reuse 256 actually hits and the
# refine loop's prefix stays stable. The upstream skill and one shipped example segment are read at
# runtime when they exist — never pasted into this repo (the Vidu S3 checkout is under a different
# license than this one).
_system_cache = None


def log(*parts):
    print(datetime.now().strftime("%H:%M:%S"), *parts, flush=True)


class AgentOffline(Exception):
    """Nothing answered on the writer port; the panel renders dimmed with this."""


class AgentTimeout(Exception):
    """The writer accepted the connection but was too slow."""


class AgentBusy(Exception):
    """One write at a time: -np 1 means one slot."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The writer is loopback; return a 3xx as-is instead of following it somewhere else."""
    def http_error_301(self, req, fp, code, msg, headers):
        return fp
    http_error_302 = http_error_301
    http_error_303 = http_error_301
    http_error_307 = http_error_301
    http_error_308 = http_error_301


# A dedicated opener: HTTP(S)_PROXY must not leak caption text to a proxy, and redirects are not followed.
_agent_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


# ----- configuration ----------------------------------------------------------------------------

def agent_port(config) -> int:
    """The writer port. config.json may be hand-edited, so validate on read, like voice_port."""
    value = config.get("agent_port")
    if isinstance(value, bool) or value in (None, ""):
        return int(DEFAULT_PORT)
    try:
        port = int(value)
    except (TypeError, ValueError):
        return int(DEFAULT_PORT)
    return port if 1 <= port <= 65535 else int(DEFAULT_PORT)


def agent_launch(config):
    """Decode the saved argv. An empty value means attach-only mode."""
    value = config.get("agent_launch")
    if isinstance(value, str):
        if not value.strip():
            return []
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError("Set Writer launch in Options to a JSON array of arguments.") from None
    if value is None or value == []:
        return []
    if not isinstance(value, list) or not all(isinstance(part, str) and part.strip() for part in value):
        raise ValueError("Writer launch in Options needs a JSON array of non-empty argument strings.")
    return value


def agent_idle_s(config) -> int:
    value = config.get("agent_idle_s")
    if isinstance(value, bool) or value in (None, ""):
        return int(DEFAULT_IDLE_S)
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return int(DEFAULT_IDLE_S)


def launch_argv(config, port):
    argv = [os.path.expanduser(arg) for arg in agent_launch(config)]
    if not argv:
        raise ValueError(f"No compatible writer on 127.0.0.1:{port}. Configure Writer launch in Options "
                         "or start a compatible vision writer on that port.")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            raise ValueError(f"Port {port} is already in use by a service that is not a ready writer.")
    except OSError:
        pass
    executable = shutil.which(argv[0])
    if executable is None:
        raise ValueError(f"Cannot execute the writer at {argv[0]}. Check Writer launch in Options.")
    argv[0] = os.path.abspath(executable)
    # Validate common llama-server file arguments before unloading or loading any models.
    for index, arg in enumerate(argv[1:], start=1):
        flag, equals, value = arg.partition("=")
        if flag not in ("-m", "--model", "--mmproj", "--host", "--port"):
            continue
        value = os.path.expanduser(value if equals else (argv[index + 1] if index + 1 < len(argv) else ""))
        if flag == "--host" and value != "127.0.0.1":
            raise ValueError("Set the writer's --host to 127.0.0.1.")
        if flag == "--port" and value != str(port):
            raise ValueError(f"Set the writer's --port to {port} to match Options.")
        if flag in ("-m", "--model", "--mmproj") and not Path(value).is_file():
            raise ValueError(f"Writer {flag} file missing at {value or '(empty path)'}. Check Writer launch in Options.")
        if equals:
            argv[index] = f"{flag}={value}"
    return argv


# ----- GPU memory ----------------------------------------------------------------------------

def gpu_free_bytes(environ=None):
    """(free_bytes, total_bytes) of the GPU CUDA would use, or None when it cannot be measured."""
    environ = os.environ if environ is None else environ
    value = environ.get("CUDA_VISIBLE_DEVICES")
    index = 0
    if value is not None:
        first = value.split(",")[0].strip()
        index = int(first) if first.isdigit() else None
    if index is None:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if (len(parts) == 3 and all(p.isdigit() for p in parts)
                and int(parts[0]) == index and int(parts[2]) > 0):
            return int(parts[1]) * MIB, int(parts[2]) * MIB
    return None


def wait_released(baseline, timeout=45, interval=2):
    """After the avatar models unload: True once free memory is back within tolerance of the baseline.

    A missing baseline or reading cannot be verified and returns None; False means still held after
    the timeout. All three cases proceed — an unmeasurable reading is never "confirmed free".
    """
    if baseline is None:
        return None
    deadline = time.monotonic() + timeout
    while True:
        now = gpu_free_bytes()
        if now is None:
            return None
        if now[0] >= baseline[0] - RELEASE_TOLERANCE:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval)


# ----- the writer's process ----------------------------------------------------------------------

class Agent:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self._lock = threading.Lock()
        self.proc = None               # the llama-server we started; None when not owned
        self._idle_timer = None
        self._job_lock = threading.Lock()
        self._job = None               # one write job at a time
        self._call_lock = threading.Lock()
        self._call = None              # the in-flight chat response, so cancel can abort it

    # ---- lifecycle ----
    def model_id(self, port, timeout=2.0):
        """Recognize a compatible writer before sending any images or prompts."""
        try:
            with _agent_opener.open(f"http://127.0.0.1:{port}/health", timeout=timeout) as response:
                if response.status != 200:
                    return None
            with _agent_opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as response:
                listing = json.loads(_capped_read(response, 1 << 20))
            models = listing.get("data") if isinstance(listing, dict) else None
            if isinstance(models, list) and models and isinstance(models[0], dict):
                model = models[0].get("id")
                if isinstance(model, str) and model:
                    return model
        except (OSError, ValueError):
            pass
        return None

    def probe(self, port, timeout=2.0):
        return self.model_id(port, timeout) is not None

    def status(self, config) -> dict:
        port = agent_port(config)
        with self._lock:
            owned = self.proc is not None and self.proc.poll() is None
        return {"online": self.probe(port), "owned": owned, "port": port,
                "log": str(self.data_dir / "agent-service.log")}

    def start(self, config) -> dict:
        """Idempotent: when something already answers on the port, use it and never stop it."""
        port = agent_port(config)
        with self._lock:
            if self.proc is not None and self.proc.poll() is not None:
                self.proc = None
            if self.probe(port):
                return {"online": True, "owned": self.proc is not None and self.port == port, "port": port}
            if self.proc is not None:
                return {"online": False, "error": "A Studio-owned writer is starting or uses another port. "
                                                  "Wait for it, or free it before starting a new writer."}
            try:
                argv = launch_argv(config, port)
            except ValueError as exc:
                return {"online": False, "error": str(exc)}
            baseline = gpu_free_bytes()
            released = wait_released(baseline)
            note = None
            if released is None:
                note = "GPU memory could not be measured; starting anyway."
            elif released is False:
                note = "GPU memory had not returned to its baseline; starting anyway."
            logpath = self.data_dir / "agent-service.log"
            stream = open(logpath, "ab")   # the child keeps this open for its whole life
            try:
                proc = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            except OSError as exc:
                stream.close()
                return {"online": False, "error": f"The writer could not start: {exc}"}
            self.proc = proc
            self.port = port
        # Model load takes tens of seconds; no fixed deadline, but abort the moment the child exits.
        while True:
            if proc.poll() is not None:
                with self._lock:
                    if self.proc is proc:
                        self.proc = None
                if self.probe(port):
                    # The child died — usually a port clash. Someone else is answering: use it.
                    return {"online": True, "owned": False, "port": port}
                return {"online": False, "port": port,
                        "error": f"The writer exited while loading. See {logpath}."}
            if self.probe(port):
                return {"online": True, "owned": True, "port": port, "note": note}
            time.sleep(1)

    def stop(self) -> dict:
        with self._lock:
            proc = self.proc
            self.proc = None
            if self._idle_timer:       # a leftover timer would free the next writer early
                self._idle_timer.cancel()
            self._idle_timer = None
        if proc is None:
            return {"stopped": False}
        self._terminate(proc)
        return {"stopped": True}

    def stop_if_owned(self) -> bool:
        with self._lock:
            owned = self.proc is not None
        return self.stop()["stopped"] if owned else False

    def _terminate(self, proc):
        """SIGTERM to the process group we started, then SIGKILL if it lingers. Never pkill."""
        for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            try:
                os.killpg(proc.pid, sig)
            except OSError:
                try:
                    proc.send_signal(sig)
                except OSError:
                    pass
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                continue
            break
        log(f"The prompt writer was freed (pid {proc.pid}).")

    def schedule_idle(self, idle_s):
        with self._lock:
            if self._idle_timer:
                self._idle_timer.cancel()
            self._idle_timer = None
            if self.proc is None or idle_s < 0:
                return
            self._idle_timer = threading.Timer(idle_s, self._idle_fire)
            self._idle_timer.daemon = True
            self._idle_timer.start()

    def cancel_idle(self):
        with self._lock:
            if self._idle_timer:
                self._idle_timer.cancel()
            self._idle_timer = None

    def _idle_fire(self):
        with self._lock:
            self._idle_timer = None
        log("The prompt writer was idle; freeing it.")
        self.stop()

    # ---- the write job ----
    def job(self, job_id):
        with self._job_lock:
            current = self._job
            if current is None or current["id"] != job_id:
                raise ValueError("Unknown job")
            return dict(current)

    def begin_write(self, config, request) -> dict:
        return self._begin(config, request, "caption", self._write_job)

    def begin_voice(self, config, request) -> dict:
        return self._begin(config, request, "voice", self._voice_job)

    def busy(self) -> bool:
        with self._job_lock:
            return bool(self._job and self._job["state"] == "running")

    def _begin(self, config, request, kind, target) -> dict:
        """One job at a time, caption or voice: -np 1 means one slot."""
        port = agent_port(config)
        if not self.probe(port):
            raise AgentOffline("The writer is offline; start it first.")
        with self._job_lock:
            if self._job and self._job["state"] == "running":
                raise AgentBusy("The writer is busy; one job at a time.")
            job = {"id": uuid.uuid4().hex[:12], "kind": kind, "state": "running", "stage": "Starting",
                   "instruction": request.get("instruction", ""), "created": time.time()}
            self._job = job
            with self._call_lock:
                self._call = None
        self.cancel_idle()
        threading.Thread(target=target, args=(config, request, job),
                         daemon=True, name=f"prompt-writer-{kind}").start()
        return job

    def _finish(self, config, job):
        with self._job_lock:
            finished = job["state"] in ("done", "error", "cancelled")
        if finished:
            self.cancel_idle()
            self.schedule_idle(agent_idle_s(config))

    def _voice_job(self, config, request, job):
        port = agent_port(config)
        try:
            portrait = prepare_image(request["portrait"])
            job["stage"] = "Listening to the portrait — writing the voice"
            feedback = None
            for attempt in range(1, MAX_ATTEMPTS + 1):
                if job["state"] != "running":
                    return
                messages = build_voice_messages(portrait, request, feedback)
                content = self._chat(port, messages, VOICE_MAX_TOKENS)
                if job["state"] != "running":
                    return
                voice, complaints = parse_voice(content, request)
                if not complaints:
                    with self._job_lock:
                        job.update(state="done", stage="Done", voice=voice)
                    return
                if attempt < MAX_ATTEMPTS:
                    feedback = (content, complaints)
                    continue
                with self._job_lock:
                    if voice is not None:
                        # Still usable after the retry: hand it over and say what is off.
                        job.update(state="done", stage="Done", voice=voice, complaints=complaints)
                    else:
                        job.update(state="error", stage="Failed",
                                   error="The writer gave no usable voice description: " + "; ".join(complaints))
                return
        except Exception as exc:   # noqa: BLE001 — the job reports its own failure
            with self._job_lock:
                if job["state"] == "running":
                    job.update(state="error", stage="Failed", error=str(exc) or type(exc).__name__)
            return
        finally:
            self._finish(config, job)

    def cancel_write(self) -> dict:
        with self._job_lock:
            job = self._job
            if not job or job["state"] != "running":
                return {"ok": False, "error": "No write is running"}
            job["state"] = "cancelled"
            job["stage"] = "Stopped"
        with self._call_lock:
            response = self._call
            self._call = None
        if response is not None:
            try:
                response.close()
            except OSError:
                pass
        with self._lock:
            if self.proc is not None:
                # The honest cancel for a process we started: stop it; the request dies with it.
                self.stop()
        return {"ok": True}

    def _write_job(self, config, request, job):
        port = agent_port(config)
        workspace = str(config.get("workspace") or "")
        try:
            portrait = prepare_image(request["portrait"])
            references = request["references"]
            reference_urls = [prepare_image(r["path"]) for r in references]
            reference_lines = [f"<Image{n}> takes effect from {r['start']:g} s (row {r['row']})."
                               for n, r in enumerate(references, 1)]
            meta = meta_text(reference_lines, request["duration"], request["audio_seconds"],
                             request.get("silent", False))
            job["stage"] = "Writing — reading the images first"
            feedback = None
            for attempt in range(1, MAX_ATTEMPTS + 1):
                if job["state"] != "running":
                    return
                messages = build_messages(workspace, portrait, reference_urls, meta,
                                          request["instruction"], request["history"], feedback)
                content = self._chat(port, messages)
                if job["state"] != "running":
                    return
                plan, complaints = parse_plan(content, len(reference_urls))
                if plan is not None:
                    with self._job_lock:
                        job.update(state="done", stage="Done", plan=plan)
                    return
                if attempt < MAX_ATTEMPTS:
                    feedback = (content, complaints)
                    continue
                with self._job_lock:
                    job.update(state="done", stage="Done", raw=content,
                               complaints=complaints)
                return
        except Exception as exc:   # noqa: BLE001 — the job reports its own failure
            with self._job_lock:
                if job["state"] == "running":
                    job.update(state="error", stage="Failed",
                               error=str(exc) or type(exc).__name__)
            return
        finally:
            self._finish(config, job)

    def _chat(self, port, messages, max_tokens=MAX_TOKENS) -> str:
        """One blocking chat completion. Returns the assistant's text."""
        model = self.model_id(port)
        if model is None:
            raise AgentOffline("The compatible writer is offline. Check the writer port and launch in Options.")
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=json.dumps({"model": model, "messages": messages,
                                                          "max_tokens": max_tokens}).encode(),
                                         method="POST")
        request.add_header("Content-Type", "application/json")
        try:
            with _agent_opener.open(request, timeout=CALL_TIMEOUT) as response:
                with self._call_lock:
                    self._call = response   # cancel() closes it to abort a server we do not own
                payload = json.loads(_capped_read(response, 16 << 20))
        except urllib.error.HTTPError as exc:
            payload = json.loads(_capped_read(exc, 1 << 20))
            detail = payload.get("error") if isinstance(payload, dict) else None
            raise ValueError(str(detail) or f"The writer returned {exc.code}") from exc
        except TimeoutError as exc:
            raise AgentTimeout(f"The writer timed out: {exc}") from exc
        except OSError as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise AgentTimeout(f"The writer timed out: {exc}") from exc
            raise
        finally:
            with self._call_lock:
                self._call = None
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not choices:
            raise ValueError("The writer returned no completion")
        content = (choices[0].get("message") or {}).get("content")
        return content if isinstance(content, str) else ""


def _capped_read(response, limit):
    data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"The response is larger than the {limit // (1024 * 1024)} MB limit")
    return data


# ----- images and messages ------------------------------------------------------------------------

def prepare_image(path):
    """The upload as a data: URL the chat API accepts: max side 896 px, JPEG quality 85.

    Stored portraits are ~1 MB PNGs; base64 of those would bloat the body for nothing.
    """
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((896, 896))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def system_prompt(workspace) -> str:
    """The byte-stable system prompt: the condensed contract, plus the upstream skill and one shipped
    example segment when they exist on disk (read at runtime, never pasted into this repo)."""
    global _system_cache
    if _system_cache is not None:
        return _system_cache
    text = SYSTEM_PROMPT
    root = Path(workspace).expanduser() if workspace else None
    if root is not None:
        try:
            skill = root / SKILL_RELATIVE
            if skill.is_file():
                text += ("\n\n---\n\nThe authoritative reference this contract summarizes, appended "
                         "verbatim (it wins over the summary above where they differ):\n\n"
                         + skill.read_text(encoding="utf-8"))
        except OSError:
            pass
        try:
            example = root / EXAMPLE_RELATIVE
            if example.is_file():
                segment = json.loads(example.read_text(encoding="utf-8"))[0]
                text += ("\n\nOne segment of a shipped example caption, in the exact reply shape. The "
                         "full example covers 0-30 s as ten 3 s segments; yours covers only the "
                         "duration you are given:\n" + json.dumps(segment, ensure_ascii=False))
        except (OSError, ValueError, IndexError, KeyError, TypeError):
            pass
    _system_cache = text
    return text


def meta_text(reference_lines, duration, audio_seconds, silent=False) -> str:
    lines = ["First frame: the portrait image above.",
             "Reference images: " + ("; ".join(reference_lines) if reference_lines else "none."),
             f"Duration: {duration:.1f} body seconds."]
    if silent:
        lines.append("Audio: silent on purpose. This is a silent-film take: the character never speaks, "
                     "keeps relaxed closed lips throughout, and the whole video is the physical action the "
                     "instruction asks for. Give every second visible movement.")
    elif audio_seconds and audio_seconds < duration - 0.25:
        lines.append(f"Audio: {audio_seconds:.1f} s of speech, then silence to the end, so the avatar speaks "
                     f"for the first {audio_seconds:.1f} s and is quiet after that.")
    elif audio_seconds:
        lines.append(f"Audio: {audio_seconds:.1f} s of speech, so the avatar is speaking throughout.")
    else:
        lines.append("Audio: none supplied; describe relaxed closed lips unless the instruction says otherwise.")
    return "\n".join(lines)


def _user_message(portrait, reference_urls, meta, instruction):
    parts = [{"type": "image_url", "image_url": {"url": portrait}}]
    parts += [{"type": "image_url", "image_url": {"url": url}} for url in reference_urls]
    parts.append({"type": "text", "text": meta + f"\nInstruction: {instruction}"})
    return {"role": "user", "content": parts}


def build_messages(workspace, portrait, reference_urls, meta, instruction, history, feedback=None):
    """System first (byte-stable), then the refine turns, then the new instruction.

    feedback is (previous_reply, complaints) for the one automatic retry: the instruction goes back
    as a user turn, the bad reply as the assistant turn that answers it, and the complaint as the
    last user turn, so the model corrects itself in place.
    """
    system = {"role": "system", "content": system_prompt(workspace)}
    turns = [t for t in (history or [])[-MAX_HISTORY_TURNS:]
             if isinstance(t, dict) and t.get("instruction") and isinstance(t.get("plan"), dict)]
    while True:
        text_size = len(system["content"])
        messages = [system]
        for turn in turns:
            messages.append(_user_message(portrait, reference_urls, meta, turn["instruction"]))
            assistant = json.dumps(turn["plan"], ensure_ascii=False)
            messages.append({"role": "assistant", "content": assistant})
            text_size += len(meta) + len(turn["instruction"]) + len(assistant)
        messages.append(_user_message(portrait, reference_urls, meta, instruction))
        text_size += len(meta) + len(instruction)
        if feedback:
            complaint = ("Your reply did not satisfy the caption contract:\n- "
                         + "\n- ".join(feedback[1])
                         + "\nReply again with one JSON object and nothing else.")
            messages.append({"role": "assistant", "content": feedback[0]})
            messages.append({"role": "user", "content": complaint})
            text_size += len(feedback[0]) + len(complaint)
        # Rough: ~3 characters per token, ~1k tokens per image, plus the reply's own budget.
        estimate = text_size // 3 + (len(reference_urls) + 1) * 1024 + MAX_TOKENS
        if estimate <= CONTEXT_TOKEN_BUDGET or not turns:
            return messages
        turns.pop(0)


# ----- JSON repair and plan validation -------------------------------------------------------------

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)


def extract_json_object(raw):
    """Strip …think… blocks and fenced wrappers, then take the outermost balanced JSON object.

    Adapted from Mondo Music Video's writer JSON parser.
    """
    text = THINK_BLOCK.sub("", str(raw or "")).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    start = text.find("{")
    if start < 0:
        return text
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                # Another object after this one means this may be an example, not the answer:
                # let it fail as broken JSON.
                return text if "{" in text[idx + 1:] else text[start:idx + 1]
    return text[start:]


def parse_plan(content, n_images):
    """(plan_or_None, complaints). Empty complaints means the plan may be used."""
    try:
        plan = json.loads(extract_json_object(content))
    except ValueError:
        return None, ["the reply is not valid JSON"]
    return validate_plan(plan, n_images)


def _section(prompt, heading):
    """The body text under a '# heading' line, or None."""
    match = re.search(r"^#\s+" + re.escape(heading) + r"\s*$", prompt, re.M)
    if match is None:
        return None
    rest = prompt[match.end():]
    next_heading = re.search(r"^#\s+", rest, re.M)
    return rest[:next_heading.start()] if next_heading else rest


def _check_segment(n, prompt, start, end, n_images):
    problems = []
    positions = []
    missing = []
    for heading in HEADINGS:
        match = re.search(r"^#\s+" + re.escape(heading) + r"\s*$", prompt, re.M)
        if match is None:
            missing.append(heading)
        else:
            positions.append(match.start())
    if missing:
        problems.append(f"segment {n}: missing the heading(s) {', '.join(missing)}")
    elif any(a >= b for a, b in zip(positions, positions[1:])):
        problems.append(f"segment {n}: the seven headings are out of order")
    body = _section(prompt, "Dynamic Description")
    if body is not None:
        expected = f"At 0.0-{end - start:.1f} seconds, "
        if not body.lstrip().startswith(expected):
            problems.append(f"segment {n}: Dynamic Description must open with {expected!r}")
    used = sorted({int(m) for m in re.findall(r"<Image(\d+)>", prompt)})
    if len(used) > 3:
        problems.append(f"segment {n}: uses {len(used)} reference images, at most 3")
    for number in used:
        if number > n_images:
            problems.append(f"segment {n}: refers to <Image{number}> but only {n_images} "
                            "reference image(s) were supplied")
    return problems


def validate_plan(plan, n_images):
    """(clean_plan_or_None, complaints) against the studio's caption contract, before
    engine/timeline.py ever sees it. A segment dict must contain exactly time_range and prompt —
    any other key makes the parser JSON-encode the whole dict as the caption."""
    complaints = []
    if not isinstance(plan, dict):
        return None, ["the reply is not a JSON object"]
    duration = plan.get("duration")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        complaints.append("duration must be a number")
        duration = None
    else:
        duration = float(duration)
        if duration <= 0 or not math.isfinite(duration):
            complaints.append("duration must be a positive number")
            duration = None
    segments = plan.get("segments")
    clean = []
    if not isinstance(segments, list) or not 1 <= len(segments) <= 6:
        complaints.append("segments must be a list of 1 to 6 segments")
        segments = []
    previous_end = None
    for n, segment in enumerate(segments, 1):
        if not isinstance(segment, dict) or set(segment) != {"time_range", "prompt"}:
            complaints.append(f"segment {n} must be an object with exactly the keys "
                              "time_range and prompt")
            continue
        rng, prompt = segment.get("time_range"), segment.get("prompt")
        if not isinstance(rng, list) or len(rng) != 2:
            complaints.append(f"segment {n}: time_range must be [start, end]")
            continue
        start, end = rng
        if (isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, (int, float)) or not isinstance(end, (int, float))):
            complaints.append(f"segment {n}: time_range must be two numbers")
            continue
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start or start < 0:
            complaints.append(f"segment {n}: invalid range [{start}, {end}]")
            continue
        if duration is not None and end > duration + 1e-6:
            complaints.append(f"segment {n}: ends at {end} s, past the duration {duration} s")
            continue
        if previous_end is not None and start < previous_end - 1e-6:
            complaints.append(f"segment {n}: overlaps the previous segment")
            continue
        if not isinstance(prompt, str) or not prompt.strip():
            complaints.append(f"segment {n}: prompt must be a non-empty string")
            continue
        problems = _check_segment(n, prompt, start, end, n_images)
        if problems:
            complaints.extend(problems)
            continue
        previous_end = end
        clean.append({"time_range": [start, end], "prompt": prompt})
    if clean and duration is not None and abs(clean[-1]["time_range"][1] - duration) > 1e-6:
        complaints.append(f"the last segment must end at the duration ({duration} s)")
        clean = []
    changes = plan.get("reference_changes") or []
    if not isinstance(changes, list):
        complaints.append("reference_changes must be a list")
        changes = []
    for n, change in enumerate(changes, 1):
        if not isinstance(change, dict):
            complaints.append(f"reference_changes item {n} must be an object")
            continue
        start, image = change.get("start"), change.get("image")
        if n_images == 0:
            complaints.append("reference_changes names images but none were supplied")
            continue
        if isinstance(image, bool) or not isinstance(image, int) or not 1 <= image <= n_images:
            complaints.append(f"reference_changes item {n}: image must be between 1 and {n_images}")
            continue
        if (isinstance(start, bool) or not isinstance(start, (int, float))
                or not math.isfinite(float(start)) or start < 0):
            complaints.append(f"reference_changes item {n}: start must be a number of seconds")
            continue
        if duration is not None and start > duration:
            complaints.append(f"reference_changes item {n}: start is past the duration")
        elif clean and not any(seg["time_range"][0] <= start <= seg["time_range"][1] for seg in clean):
            complaints.append(f"reference_changes item {n}: start {start} s is inside no segment")
    if complaints:
        return None, complaints
    return {"duration": duration, "segments": clean,
            "reference_changes": [{"start": float(c["start"]), "image": c["image"]} for c in changes],
            "notes": str(plan.get("notes") or "")}, []


# ----- the write request --------------------------------------------------------------------------

def write_request(body, resolve) -> dict:
    """Validate the page's write request and resolve upload ids to paths. resolve(id) -> Path."""
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    instruction = str(body.get("instruct") or "").strip()
    if not instruction:
        raise ValueError("Write what the character should do")
    image_id = body.get("image")
    portrait = resolve(image_id) if image_id else None
    if portrait is None:
        raise ValueError("Add a portrait image")
    try:
        duration = float(body.get("duration") or 0)
    except (TypeError, ValueError):
        raise ValueError("The duration must be a number of seconds")
    if duration <= 0 or not math.isfinite(duration):
        raise ValueError("The duration must be a positive number")
    references = []
    for row_number, row in enumerate(body.get("references") or [], 1):
        if not isinstance(row, dict):
            raise ValueError("Each reference change must be an object")
        try:
            start = float(row.get("start") or 0)
        except (TypeError, ValueError):
            raise ValueError("The reference change start must be a number")
        for upload_id in row.get("images") or []:
            if upload_id:
                references.append({"start": start, "path": resolve(upload_id), "row": row_number})
    audio_seconds = body.get("audio_seconds")
    if audio_seconds not in (None, ""):
        audio_seconds = float(audio_seconds)
    turns = []
    for turn in (body.get("history") or [])[-MAX_HISTORY_TURNS:]:
        if isinstance(turn, dict) and str(turn.get("instruction") or "").strip() \
                and isinstance(turn.get("plan"), dict):
            turns.append({"instruction": str(turn["instruction"]).strip(), "plan": turn["plan"]})
    return {"instruction": instruction, "portrait": portrait, "references": references,
            "duration": duration, "audio_seconds": audio_seconds, "silent": bool(body.get("silent")),
            "history": turns}

# ----- the voice description ----------------------------------------------------------------------

def _words(text):
    return set(re.findall(r"[a-z']+", str(text).lower()))


def voice_similarity(a, b) -> float:
    """Word-set overlap (Jaccard) of two descriptions: 1.0 is the same words."""
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def build_voice_messages(portrait, request, feedback=None):
    """System first (byte-stable), then the portrait with this request's engine shape, script and the
    earlier descriptions; on the retry, the bad reply and the complaint."""
    shape = VOICE_SHAPES[request["mode"]][0]
    lines = [shape]
    if request["mode"] == "custom":
        lines.append("Preset speakers (key: label): "
                     + "; ".join(f"{k}: {v}" for k, v in request["speakers"].items()))
    lines.append(f"Script the voice will say: {request['script']}" if request["script"]
                 else "Script: not written yet; set the delivery from the character alone.")
    if request["action"]:
        lines.append(f"What the character does in the video: {request['action']}")
    others = [r["description"] for r in request["recent"] if not r["same"]]
    same = [r["description"] for r in request["recent"] if r["same"]]
    if others:
        lines.append("Earlier descriptions for OTHER characters. Do not reuse their wording unless this "
                     "subject truly sounds the same:\n" + "\n".join(f"- {d}" for d in others))
    if same:
        lines.append("Earlier descriptions for THIS same portrait. Write a fresh alternative take that "
                     "still fits the character:\n" + "\n".join(f"- {d}" for d in same))
    messages = [{"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": portrait}},
                                             {"type": "text", "text": "\n\n".join(lines)}]}]
    if feedback:
        messages.append({"role": "assistant", "content": feedback[0]})
        messages.append({"role": "user", "content": "Your reply did not meet the brief:\n- "
                         + "\n- ".join(feedback[1]) + "\nReply again with one JSON object and nothing else."})
    return messages


def parse_voice(content, request):
    """(voice_or_None, complaints). A voice with complaints is still usable; None is not."""
    try:
        reply = json.loads(extract_json_object(content))
    except ValueError:
        return None, ["the reply is not valid JSON"]
    if not isinstance(reply, dict):
        return None, ["the reply is not a JSON object"]
    description = " ".join(str(reply.get("description") or "").split())
    if not description:
        return None, ["description is empty"]
    complaints = []
    mode = request["mode"]
    _, low, high = VOICE_SHAPES[mode]
    count = len(description.split())
    if count < low:
        complaints.append(f"the description has {count} words; write at least {low}")
    elif count > high:
        complaints.append(f"the description has {count} words; keep it to {high} at most")
    leak = VOICE_LEAKS.search(description)
    if leak:
        complaints.append(f"the description mentions what is seen ({leak.group(0)!r}); the engine only "
                          "hears, so describe sound only")
    for earlier in request["recent"]:
        if not earlier["same"] and voice_similarity(description, earlier["description"]) >= VOICE_SIMILAR:
            complaints.append("the description is nearly the same as one written for a different "
                              f"character ({earlier['description']!r}); describe THIS subject's voice")
            break
    voice = {"description": description, "observations": " ".join(str(reply.get("observations") or "").split())}
    if mode == "custom":
        speakers = request["speakers"]
        wanted = str(reply.get("speaker") or "").strip().lower()
        key = next((k for k, label in speakers.items()
                    if wanted in (k.lower(), str(label).lower(), str(label).split("·")[0].strip().lower())), None)
        if key is None:
            complaints.append(f"speaker must be one of the keys {', '.join(speakers)}")
        else:
            voice["speaker"] = key
    return voice, complaints


def voice_request(body, resolve) -> dict:
    """Validate the page's voice-description request. resolve(id) -> Path."""
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    image_id = body.get("image")
    portrait = resolve(image_id) if image_id else None
    if portrait is None:
        raise ValueError("Add a portrait image")
    engine = str(body.get("engine") or "")
    if engine == "robin":
        mode = "robin"
    elif engine == "qwen3-tts":
        mode = "custom" if body.get("mode") == "custom" else "design"
    else:
        raise ValueError("Choose Qwen3-TTS or Robin; Tiny Voca has no voice description")
    speakers = {}
    if mode == "custom":
        raw = body.get("speakers")
        if isinstance(raw, dict):
            speakers = {str(k): str(v) for k, v in raw.items() if str(k).strip()}
        if not speakers:
            raise ValueError("Custom mode needs the preset speaker list")
    recent = []
    for item in (body.get("recent") or [])[-VOICE_MAX_RECENT:]:
        if isinstance(item, dict) and str(item.get("description") or "").strip():
            recent.append({"description": " ".join(str(item["description"]).split()),
                           "same": item.get("image") == image_id})
    return {"portrait": portrait, "mode": mode, "speakers": speakers,
            "script": str(body.get("script") or "").strip(),
            "action": str(body.get("action") or "").strip(), "recent": recent,
            "instruction": "voice description"}
