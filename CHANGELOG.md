# Changelog

## 0.6.3 — 2026-12-10

- Portable workspace, runner, interpreter and data paths with consistent start, stop and restart settings.
- Public-runner FP8 compatibility and UI gating for BF16 CPU block offload.
- Configurable local prompt writer and Mondovoca checkout.
- Project lead and owner: hodgemann. Existing Studio contributions: Claude Opus, Claude Sonnet and Qwen Code.

## 0.6.2 — 2026-12-09

- `stop.sh` no longer depends on the pid file alone. When `studio.pid` is missing or names a process
  that is not this studio, it finds the process listening on the studio's port and stops it only if
  it is `server.py` running from this folder; anything else on the port is left alone. A stale pid
  file that names an unrelated process (a reused pid) no longer gets that process killed.

## 0.6.1 — 2026-12-09

- A restart right after `./stop.sh` works. With models loaded, the studio can take more than
  `stop.sh`'s 10 seconds to exit; `stop.sh` then force-killed it and returned at once, while the old
  process still held port 8775 until the kernel freed its memory, so `./start.sh` failed with
  "Address already in use". `stop.sh` now returns only when the process is gone, and `start.sh` waits
  while the port is still held (saying so once; Ctrl-C gives up) instead of failing. If a studio
  already answers on the port, `start.sh` reports it as running.

## 0.6.0 — 2026-12-09

- The prompt writer has a second duty, **voice descriptions**. *Describe from portrait* in the
  Voice takes panel shows the writer the portrait and puts a voice for that subject in *Voice
  description*. The description is shaped for the engine: a full description for Qwen3-TTS Design;
  delivery notes plus the closest preset speaker (selected for you) for Custom; a short trait phrase
  for Robin. The script and the action sentence shape the delivery.
- Against generic voices: the writer lists the visible cues it used, stock filler words are ruled
  out, and the last eight descriptions are sent marked "this portrait" or "another one". The server
  sends a reply back for one rewrite when it overlaps another portrait's description by 60% of its
  words or more, describes what the image shows, or is outside the engine's word range.
- A Qwen3-TTS or Robin take frees the writer the studio started first, and waits while the writer is busy. A writer the user started is never stopped.
- `agent.py`: one job slot for both duties (`/api/agent/voice` beside `/api/agent/write`, polled at
  the same `/api/agent/job/<id>`). `tools/stub_writer.py` answers the voice duty, and
  `tools/ui_check.js` covers the request, the near-copy retry and Custom's speaker pick.

## 0.5.8 — 2026-12-09

- The prompt writer gained support for running its vision encoder on the GPU. A launch argv set in Options is used for model placement.

## 0.5.7 — 2026-12-09

- **Silent (no audio)**: a button under the driving-audio slot makes a silent take. The server sends
  no upload; the pipeline writes silence as long as Duration (`driving_silence.wav` in the job's
  scratch folder), so the avatar keeps closed lips and the caption alone drives the motion, like a
  silent image-to-video model. Duration is not changed by it. The prompt writer is told the take is
  a silent film and plans visible action for every second. Reuse restores it. `tools/ui_check.js`
  covers the slot, the hint, the reload and the request Generate sends.

## 0.5.6 — 2026-12-09

- A CUDA voice take (Qwen3-TTS, Robin) unloads loaded avatar models and starts in one click. The
  *Unload and generate* / *Cancel* row is gone, as the writer's was in 0.5.5. Tiny Voca runs beside
  them as before, and a queued or running generation still blocks a CUDA take.

## 0.5.5 — 2026-12-09

- Starting the prompt writer (or writing a caption) while avatar models are loaded unloads them and
  starts the writer in one click. It used to stop and ask with an *Unload and write* / *Cancel* row;
  that row is gone. A queued or running generation still blocks the writer, since unloading would
  only let the worker reload the models.

## 0.5.4 — 2026-12-09

- **Clear failed** shows how many failed and stopped generations it would remove ("Clear failed (3)"),
  and is disabled when there are none. `tools/ui_check.js` covers both.

## 0.5.3 — 2026-12-09

- A Duration longer than the audio renders: the generation pads the audio's copy with silence up to
  any duration. It padded only the half-second round-up, so a 2 s take at Duration 5 was refused with
  "only covers 2.0000 seconds". The cap was the studio's, not the model's, which needs only audio
  samples for every frame. The hint names the silent tail ("the last 3.00 s is silence").
- A prompt-writer plan keeps its own duration instead of being cut down to the audio, and the writer
  is told when the speech ends before the video does.

## 0.5.2 — 2026-12-09

- **Stop** now ends a generation at the next transformer block. It was checked only between chunks,
  and one chunk is a single model call, so a 1024 run whose last chunk never returned could not be
  stopped from the page. A forward pre-hook on the backbone's and the Refiner's blocks raises the stop
  (never during a CUDA-graph capture; graph replays skip hooks, so a CUDA-graph run still stops between
  chunks).
- **Force stop**: while a stop is pending, the button turns into *Force stop*. After a confirmation,
  `/api/force-stop` marks the job stopped, restarts the studio through `start.sh` (freeing every model),
  and re-queues generations that were waiting. `tools/ui_check.js` covers Stop and Force stop against
  a mocked running job.

## 0.5.1 — 2026-12-09

- **Unload and write** works. The writer's start code looked up `agentunload` while the row is
  `agent-unload`, so it threw before unloading anything or starting the writer. `.vrow` also set
  `display:flex` over the `hidden` attribute, so the writer's and the voice panel's unload rows never
  hid. `tools/ui_check.js` now covers starting the writer beside loaded avatar models.
- **Resolution** is a number field with a preset list (384, 512, 768, 1024), default 768. Any size is
  accepted; the sides round to multiples of 16 as upstream does. The server no longer refuses sizes
  outside 384/512/768, and the pipeline adds a typed size to upstream's `RESOLUTION_PRESETS` table,
  whose lookup would otherwise refuse it. Larger sizes need more GPU memory.

## 0.5.0 — 2026-12-09

Two fixes from the 2026-12-09 live run.

- Duration rounds **up** to the audio. It was floored to the half second below, so a 1.97 s take
  rendered at 1.5 s and lost its last words. New audio (an upload, the example, a voice take's *Use*)
  now sets Duration to its length rounded up to the next half second, at least 1 s, both up and down,
  so a value left from an earlier, shorter take no longer cuts the new line. A Duration typed afterwards
  is kept; a prompt-writer plan only moves it down, to the audio. The size hint names a silent tail
  ("the last 0.03 s is silence") and a cut ("the audio runs 1.00 s past the duration and is cut").
- The generation pads a temporary copy of the audio with silence up to the duration before the
  runner's input check, which refuses audio shorter than the duration. The upload is never changed;
  `studio_job.json` records `audio_padding_seconds`. Only the round-up is padded: audio short by half a
  second or more is still refused, as before.
- `tools/ui_check.js` no longer uses the shipped example assets: it generates a PNG and WAVs, and
  checks the example button against a mocked `/api/example`.
- The **Voice takes** panel has a *Voice guidance (cfg)* field for Robin (1–10, step 0.1, Mondovoca's
  default 1). Empty sends nothing. The proxy has forwarded `cfg` since 0.4.1, but the page had no field,
  so a take at cfg 3 could only be made in Mondovoca itself. The value is remembered like the seed.

## 0.4.2 — 2026-12-09

Two writer fixes from the first live run.

- Stopping the writer cancels its idle timer. The timer survived *Free the model* and a generation's
  stop, so a writer started again inside the idle window was freed early by the old timer.
- `POST /api/agent/start` refuses to start a writer while the avatar models are loaded. Only the page
  checked this before, so a stale tab or a direct call could have put both in memory.

## 0.4.1 — 2026-12-09

The voice proxy keeps a Robin take's settings.

- `POST /api/voice/takes` forwarded only the language, description and seed for Robin, so `cfg`,
  `temperature`, `top_k`, `top_p`, `steps` and `sampler` fell back to Mondovoca's defaults and a take
  made at cfg 3 could not be reproduced. They are now passed through when sent. Found on the first
  live run: the queued take read `cfg: 1.0` where 3.0 was asked.

## 0.4.0 — 2026-12-09

The prompt writer: one sentence becomes a Vidu S3 caption timeline.

- A **Prompt writer** fold box and a *Write the caption* button at the caption box. A local vision
  LLM sees the portrait, the reference images and the
  instruction and replies with a seven-section caption plan; *Use* loads it into the Caption box,
  moves Duration to the plan total and the Reference changes body times. A second sentence refines
  the last plan instead of starting over.
- `agent.py` owns the writer: it starts `llama-server` only when nothing answers on the port, only
  stops a process it started, waits for GPU memory to return after an unload (best-effort — an
  unmeasurable reading proceeds and says so), and validates the plan against the caption contract
  before the page may use it, retrying once with the complaint appended. The writer and the avatar
  models are never in memory together: the panel unloads the avatar models before the writer starts
  and every generation stops the writer before the pipeline builds.
- The writer is freed after the job (idle timeout plus *Free the model*), and the studio frees it on
  exit and on `./stop.sh`. The port, the idle timeout and the launch argv are options.
- `tools/ui_check.js` checks the offline case and the whole loop against a stub writer, without a GPU.

## 0.3.1 — 2026-12-09

The audio players open as quietly as the videos.

- The page set 40% on the generated videos only. The driving-audio player and the voice takes players
  started at 100%, so a take could be much louder than the tile beside it. Every media element now
  opens at 40%. It is still set on `loadedmetadata`, which fires before playback starts, because a
  new media resource resets the volume to 1.
- `tools/ui_check.js` forces the driving-audio player to load its metadata and asserts the volume.

## 0.3.0 — 2026-12-09

Every generation is written twice from the same frames.

- The shareable file: x264 CRF 18, 4:2:0, AAC. Beside it a lossless copy (`*_high.mp4`):
  libx264rgb CRF 0 with PCM audio, so nothing sets a bitrate cap. Measured on a 3.04 s clip:
  532 kb/s against 19 Mb/s.
- The page plays the shareable file and offers the lossless one as *High bitrate*.
- ffmpeg writes a dot-partial, it is probed, then renamed, so a failed encode leaves no half-file
  behind. A name already taken gains `_2`, `_3` rather than being overwritten.

## 0.2.0 — 2026-12-09

The hybrid: Mondovoca voice takes inside the studio page, so portrait → voice → talking avatar is
one flow instead of a handoff between two programs.

- A **Voice takes** fold box: script, engine (Tiny Voca / Qwen3-TTS / Robin), mode, voice, voice
  description and seed. *Use* drops the finished take into the driving audio slot.
- `server.py` proxies `/api/voice/*` to Mondovoca on 8093. The page never calls 8093 directly,
  because Mondovoca rejects foreign `Origin` headers.
- Takes are copied into `data/uploads` as ordinary audio uploads, so they survive if Mondovoca's
  clips are deleted.
- The panel dims with a note when Mondovoca is offline, starts it once per page load unless
  `VIDU_STUDIO_VOICE_AUTOSTART=0`, and offers to unload the avatar models before a CUDA take.

## 0.1.1 — 2026-12-08

The encoders and the VAEs stop evicting the backbone.

- The text and audio encoders stay in RAM and visit the GPU to encode, falling back to the CPU on
  out-of-memory.
- The VAEs no longer force the backbone or the Refiner out to RAM.

## 0.1.0 — 2026-12-08

First release: a Mondocraft-style browser UI for Vidu S3 Avatar Mini on one local GPU.

- FP8 and BF16 backbone picker, caption timeline, portrait and audio slots, reference changes,
  resolution, duration, output, seed, generations and advanced options.
- Models stay loaded between generations; *Unload* frees them. Offline dimming as in Mondocraft.
