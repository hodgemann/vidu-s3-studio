"""Vidu S3 Avatar Mini with resident models.

The command-line runner loads every model, uses it once and frees it.
This module runs the same stages, reusing the runner's own helpers, but keeps each model
loaded between generations:

- CPU encoders (T5Gemma, DAC, wav2vec) stay in RAM, as upstream runs them on the CPU.
  Encoded captions are remembered by their text.
- The FP8 backbone and Refiner alternate on the GPU. The idle model is parked in RAM.
- Only `unload()` (the Unload button) or stopping the studio frees them.
"""

from dataclasses import replace
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

FPS, RATE = 24, 48_000
DEVICE = "cuda:0"
DEFAULT_TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)


class Cancelled(Exception):
    """The user stopped this generation."""


def unused_path(path: Path) -> Path:
    """A path that does not exist yet. An existing file keeps its name; the new one gains _2, _3, …"""
    if not path.exists():
        return path
    n = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def encode_mp4(probe, raw: Path, wav: Path, target: Path, hw, expected: int, video_args, audio_codec: str):
    """Write an MP4 from the raw frames. No watermark and no other video filter."""
    from imageio_ffmpeg import get_ffmpeg_exe

    h, w = hw
    if raw.stat().st_size != expected * h * w * 3:
        raise ValueError(f"Decoded RGB length disagrees with {expected} frames at {w}x{h}")
    target = unused_path(target)
    partial = target.with_name(f".{target.stem}.partial.mp4")
    subprocess.run([
        get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", f"{w}x{h}", "-framerate", str(FPS),
        "-i", str(raw), "-i", str(wav),
        "-map", "0:v:0", "-map", "1:a:0",
        *video_args,
        "-c:a", audio_codec,
        "-t", f"{expected / FPS:.12f}",
        "-movie_timescale", str(RATE),
        "-movflags", "+faststart",
        str(partial),
    ], check=True)
    try:
        info = probe(partial, hw, expected)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)
    info["path"] = str(target)
    return info


def write_shareable_mp4(probe, raw: Path, wav: Path, target: Path, hw, expected: int):
    """x264 CRF 18, 4:2:0, AAC. No bitrate cap and no watermark."""
    return encode_mp4(probe, raw, wav, target, hw, expected,
                       ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"], "aac")


def write_lossless_mp4(probe, raw: Path, wav: Path, target: Path, hw, expected: int):
    """Lossless RGB and PCM audio from the same frames. No bitrate cap and no watermark."""
    return encode_mp4(probe, raw, wav, target, hw, expected,
                       ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"], "pcm_s16le")


def pad_audio(source: Path, duration: float, scratch: Path):
    """The driving audio, long enough for `duration`. Whenever the audio ends before the duration
    (the page's half-second round-up, or a longer Duration chosen on purpose), the rest becomes
    silence in a copy in `scratch`, so the avatar falls quiet after the line. The model only needs
    audio samples for every frame; silence is valid input. The upload itself is never changed.
    Returns (path, padded seconds)."""
    import numpy as np
    import soundfile as sf

    info = sf.info(str(source))
    covered = round(info.frames * RATE / info.samplerate)   # the runner's own coverage test
    needed = round(duration * RATE)
    if covered >= needed:
        return source, 0.0
    data, rate = sf.read(str(source), always_2d=True, dtype="float32")
    frames = math.ceil(duration * rate)
    padded = np.concatenate([data, np.zeros((frames - len(data), data.shape[1]), dtype=data.dtype)])
    target = scratch / "driving_padded.wav"
    sf.write(str(target), padded, rate, subtype="FLOAT")   # float: the original samples stay exact
    return target, (frames - len(data)) / rate


def silent_audio(duration: float, scratch: Path):
    """Silence as long as `duration`, for a take with no driving audio: the avatar keeps its lips
    still and the caption alone drives the motion, as in a silent image-to-video model. Upstream
    already encodes a silent head before every body, so silence is valid input to DAC and wav2vec.
    Returns (path, silent seconds)."""
    import numpy as np
    import soundfile as sf

    frames = math.ceil(duration * RATE)
    target = scratch / "driving_silence.wav"
    sf.write(str(target), np.zeros((frames, 2), dtype="float32"), RATE, subtype="FLOAT")
    return target, frames / RATE


def supports_bf16(runner_repo: Path):
    """Check for the runner's BF16 offload implementation without importing torch."""
    return (runner_repo / "vidu_s3_nvfp4" / "block_offload.py").is_file()


def load_runner(runner_repo: Path):
    """Import scripts/run_avatar_mini.py from the runner repo as a module."""
    path = runner_repo / "scripts" / "run_avatar_mini.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing the Avatar Mini runner at {path}. Follow the README setup and set VIDU_STUDIO_RUNNER.")
    if str(runner_repo) not in sys.path:
        sys.path.insert(0, str(runner_repo))
    spec = importlib.util.spec_from_file_location("run_avatar_mini", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _move(model, device):
    """Move a resident transformer between GPU and RAM, dropping CUDA graphs that hold GPU addresses."""
    runner = getattr(model, "avatar_cuda_graph_runner", None)
    if runner is not None:
        _drop_graph_runner(model)
    if hasattr(model, "clear_cuda_graphs"):
        model.clear_cuda_graphs()
    model.reset()
    model.to(device)


class _StopBetweenBlocks:
    """Check for Stop before every transformer block of `model`, not only between chunks.

    One chunk is a single `infer` call, and a slow one (a high resolution, or VRAM spilling into
    shared memory) can run for minutes. A forward pre-hook on each block raises Cancelled at the
    next block boundary instead. The hook never raises while a CUDA graph is being captured, since
    that would leave the stream mid-capture; graph replays skip hooks anyway, so a CUDA-graph run
    still stops between chunks."""

    def __init__(self, model, cancelled):
        self.handles = []
        blocks = getattr(model, "vidu_blocks", None)
        if blocks is None:
            return
        import torch

        def check(*_):
            if cancelled() and not torch.cuda.is_current_stream_capturing():
                raise Cancelled()
        self.handles = [block.register_forward_pre_hook(check) for block in blocks]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def _drop_graph_runner(model):
    runner = getattr(model, "avatar_cuda_graph_runner", None)
    if runner is None:
        return
    runner.clear()
    # enable_avatar_cuda_graph() shadows these two methods on the instance.
    for name in ("infer", "release", "avatar_cuda_graph_runner"):
        model.__dict__.pop(name, None)


class Pipeline:
    def __init__(self, *, workspace: Path, runner_repo: Path, vidu_root: Path, model_root: Path,
                 variants: dict, refiner_dir: Path | None, quant_cache_dir: Path | None, log=print):
        self.workspace, self.vidu_root, self.model_root = workspace, vidu_root, model_root
        self.variants, self.refiner_dir, self.quant_cache_dir = variants, refiner_dir, quant_cache_dir
        self.log = log
        self.lock = threading.RLock()
        self._setup_environment()
        sys.path.insert(0, str(vidu_root))
        self.R = load_runner(runner_repo)
        # CPU-resident encoders
        self.text = self.dac = self.speech = None
        self.captions = {}
        # GPU-resident models (parked in RAM when the GPU needs their room)
        self.vae_enc = self.vae_light = self.vae_feedback = None
        self.backbone = self.backbone_key = None
        self.backbone_on_gpu = False
        self.graph_key = None
        self.refiner = None
        self.refiner_on_gpu = False

    def _setup_environment(self):
        cache = self.workspace / "cache"
        os.environ.setdefault("XDG_CACHE_HOME", str(cache))
        for key, name in (("HF_HOME", "huggingface"), ("TRITON_CACHE_DIR", "triton"),
                          ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "cuda")):
            os.environ.setdefault(key, str(cache / name))
        os.environ["HF_HUB_OFFLINE"] = "1"

    # ----- what is loaded -------------------------------------------------------------------
    def loaded(self):
        items = []
        if self.backbone is not None:
            variant = self.variants[self.backbone_key[0]]
            where = "GPU" if self.backbone_on_gpu else "RAM"
            if variant["backend"] == "bf16":
                where = "GPU + RAM"
            items.append(f"{variant['label']} backbone ({where})")
        if self.refiner is not None:
            items.append(f"Refiner ({'GPU' if self.refiner_on_gpu else 'RAM'})")
        if self.text is not None:
            items.append("T5Gemma text encoder (RAM)")
        if self.dac is not None:
            items.append("Audio encoders (RAM)")
        vaes = [v for v in (self.vae_enc, self.vae_light, self.vae_feedback) if v is not None]
        if vaes:
            items.append(f"{len(vaes)} VAE{'s' if len(vaes) > 1 else ''}")
        return items

    def unload(self):
        with self.lock:
            import torch
            for name in ("backbone", "refiner"):
                model = getattr(self, name)
                if model is not None:
                    _drop_graph_runner(model)
                    model.release()
                setattr(self, name, None)
            self.backbone_key = self.graph_key = None
            self.backbone_on_gpu = self.refiner_on_gpu = False
            for name in ("vae_enc", "vae_light", "vae_feedback", "text", "dac", "speech"):
                model = getattr(self, name)
                if model is not None:
                    model.release()
                setattr(self, name, None)
            self.captions.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ----- model residency ------------------------------------------------------------------
    def _free_cuda(self):
        import torch
        gc.collect()
        torch.cuda.empty_cache()

    def _park_backbone(self):
        if self.backbone is None or not self.backbone_on_gpu:
            return
        if self.variants[self.backbone_key[0]]["backend"] == "bf16":
            return  # The offloaded BF16 backbone keeps only its small parts on the GPU.
        self.log("Parking the backbone in RAM")
        _move(self.backbone, "cpu")
        self.graph_key = None
        self.backbone_on_gpu = False
        self._free_cuda()

    def _park_refiner(self):
        if self.refiner is None or not self.refiner_on_gpu:
            return
        if self.backbone is not None and self.variants[self.backbone_key[0]]["backend"] == "bf16":
            return  # Both fit beside the offloaded BF16 backbone.
        self.log("Parking the Refiner in RAM")
        _move(self.refiner, "cpu")
        self.refiner_on_gpu = False
        self._free_cuda()

    def _cached_kv(self, variant, timesteps):
        """KV window of an existing FP8 cache with these weights. The window only sets the model's
        rolling-cache length (window_chunks), so any cached window serves every window."""
        if variant["backend"] not in ("fp8", "nvfp4") or self.quant_cache_dir is None:
            return False, None
        for meta_path in sorted(self.quant_cache_dir.glob(f"backbone_avatar_{variant['backend']}_*.meta.json")):
            try:
                meta = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                continue
            if meta.get("timesteps") != list(timesteps):
                continue
            extra = dict(meta.get("extra") or {})
            kv = extra.pop("kv_cache_max_frames", None)
            if extra not in ({}, {"dtype": "bf16"}):
                continue
            if meta_path.with_suffix("").with_suffix(".safetensors").is_file():
                return True, kv
        return False, None

    def _ensure_backbone(self, variant_id, timesteps):
        import torch
        from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone

        key = (variant_id, tuple(timesteps))
        if self.backbone is not None and self.backbone_key != key:
            self.log("Releasing the previous backbone")
            _drop_graph_runner(self.backbone)
            self.backbone.release()
            self.backbone = self.backbone_key = self.graph_key = None
            self.backbone_on_gpu = False
            self._free_cuda()
        self._park_refiner()
        if self.backbone is not None:
            if not self.backbone_on_gpu:
                self.log("Moving the backbone back to the GPU")
                self.backbone.to(DEVICE)
                self.backbone_on_gpu = True
            return {"load_ms": 0.0, "resident": True}
        variant = self.variants[variant_id]
        backend = variant["backend"]
        hit, kv = self._cached_kv(variant, timesteps)
        options = {}
        if kv is not None:
            options["kv_cache_max_frames"] = kv
        if backend == "bf16":
            options["offload"] = True
        use_cache = self.quant_cache_dir is not None and backend in ("fp8", "nvfp4")
        self.log(f"Loading the {variant['label']} backbone from {variant['dir']}"
                 + (" (quantization cache)" if hit else ""))
        model, info = load_or_convert_backbone(
            variant["dir"], backend=backend, device=DEVICE, timesteps=list(timesteps),
            cache_dir=self.quant_cache_dir if use_cache else None,
            load_cache=use_cache, save_cache=use_cache, **options)
        self.backbone, self.backbone_key, self.backbone_on_gpu = model, key, True
        torch.cuda.reset_peak_memory_stats(0)
        return info

    def _ensure_refiner(self):
        from vidu_s3_nvfp4.quant_backends import load_or_convert_refiner

        self._park_backbone()
        if self.refiner is not None:
            if not self.refiner_on_gpu:
                self.log("Moving the Refiner back to the GPU")
                self.refiner.to(DEVICE)
                self.refiner_on_gpu = True
            return {"load_ms": 0.0, "resident": True}
        self.log(f"Loading the Refiner from {self.refiner_dir}")
        model, info = load_or_convert_refiner(self.refiner_dir, backend="int8", device=DEVICE)
        self.refiner, self.refiner_on_gpu = model, True
        return info

    def _vae(self, name, **options):
        processor = getattr(self, name)
        if processor is None:
            processor = self.R.make_vae(self.model_root, **options)
            setattr(self, name, processor)
        elif next(processor.model.parameters()).device.type != "cuda":
            processor.resume()
        return processor

    def _sleep_vaes(self):
        for name in ("vae_enc", "vae_light", "vae_feedback"):
            processor = getattr(self, name)
            if processor is not None and next(processor.model.parameters()).device.type == "cuda":
                processor.sleep()

    def _encoders(self):
        from engine.audio_vae import DacAudioVAE
        from engine.text_encoder import T5GemmaTextEncoder
        from engine.wav2vec import Wav2Vec2Encoder
        R = self.R
        if self.text is None:
            self.log("Loading the T5Gemma text encoder into RAM")
            self.text = T5GemmaTextEncoder(str(self.model_root / R.TEXT), device="cpu", dtype="bf16",
                                           pipeline_parallel=False, tensor_parallel=False)
        if self.dac is None:
            self.log("Loading the DAC and wav2vec audio encoders into RAM")
            self.dac = DacAudioVAE(str(self.model_root / R.DAC), device="cpu", dtype="fp32")
            self.speech = Wav2Vec2Encoder(str(self.model_root / R.WAV2VEC), device="cpu", dtype="bf16")

    def _encoder_modules(self):
        return ((self.text, self.text.encoder), (self.speech, self.speech.model), (self.dac, self.dac))

    def _encoders_to(self, device, *, text):
        import torch
        for owner, module in self._encoder_modules():
            if owner is self.text and not text:
                continue
            module.to(device)
            owner.device = torch.device(device)

    def _encode(self, texts, audio, duration, progress, cancelled):
        """Encode new captions and the audio. The encoders live in RAM and visit the GPU to encode:
        T5Gemma only when there is a new caption, after the backbone and the Refiner
        move to RAM. If the GPU runs out of memory, the same work runs on the CPU."""
        import torch
        from engine.apps.media import _build_avatar_audio
        if texts:
            self._park_backbone()
            self._park_refiner()
        for device in (DEVICE, "cpu"):
            try:
                if device != "cpu":
                    progress("Moving the encoders to the GPU", 0, 0)
                    self._encoders_to(device, text=bool(texts))
                for n, text in enumerate(texts):
                    self._check(cancelled)
                    if text in self.captions:
                        continue
                    progress("Encoding captions", n, len(texts))
                    hidden, mask = self.text.encode(text, return_attention_mask=True)
                    tokens = int(mask[0].sum())
                    self.captions[text] = (hidden[:, :tokens].cpu().contiguous(), mask[:, :tokens].cpu().contiguous())
                progress("Encoding the audio", 0, 0)
                return _build_avatar_audio(audio, duration, self.dac, self.speech, torch.device("cpu"))
            except torch.OutOfMemoryError:
                if device == "cpu":
                    raise
                self.log("The encoders did not fit on the GPU; encoding on the CPU")
            finally:
                if device != "cpu":
                    self._encoders_to("cpu", text=True)
                    self._free_cuda()

    # ----- one generation -------------------------------------------------------------------
    def generate(self, job, out_dir: Path, progress, cancelled):
        """Run one job. `progress(stage, done, total)` reports; `cancelled()` is polled between chunks
        and before every transformer block."""
        with self.lock, tempfile.TemporaryDirectory(dir=out_dir, prefix=".scratch-") as scratch:
            return self._generate(job, out_dir, progress, cancelled, Path(scratch))

    def _check(self, cancelled):
        if cancelled():
            raise Cancelled()

    def _generate(self, job, out_dir, progress, cancelled, scratch):
        import torch
        from types import SimpleNamespace
        R = self.R
        if not torch.cuda.is_available():
            raise RuntimeError("Avatar inference needs a CUDA device")
        torch.cuda.set_device(0)
        s = job["settings"]
        variant = self.variants[s["variant"]]
        timesteps = tuple(s.get("timesteps") or DEFAULT_TIMESTEPS)
        refine = s["output"] in ("both", "refined") and self.refiner_dir is not None
        plain = s["output"] in ("both", "mini") or not refine
        work_root = out_dir
        reference_timeline = None
        if s.get("references"):
            reference_timeline = out_dir / "reference_timeline.json"
            reference_timeline.write_text(json.dumps(s["references"], indent=2))
        if s.get("silent"):
            audio_path, padding = silent_audio(float(s["duration"]), scratch)
            self.log("Silent take: no driving audio; the caption alone drives the motion")
        else:
            audio_path, padding = pad_audio(Path(s["audio_path"]), float(s["duration"]), scratch)
        if padding and not s.get("silent"):
            self.log(f"The audio ends {padding:.3f} s before the duration; that tail is silence")
        args = SimpleNamespace(
            image=Path(s["image_path"]), audio=audio_path, resolution=int(s["resolution"]),
            duration=float(s["duration"]), prompt=None, prompt_file=None, reference_timeline=reference_timeline,
            skip_refiner=not refine)
        caption_file = out_dir / "caption.txt"
        caption_file.write_text(s["caption"], encoding="utf-8")
        args.prompt_file = caption_file
        report = {"settings": s, "variant": variant["label"], "stages": {}, "outputs": {},
                  "audio_padding_seconds": padding}
        start = time.perf_counter()

        def stage(name):
            report["stages"][name] = {"started": time.perf_counter() - start}
            return report["stages"][name]

        def finish(record):
            record["wall_ms"] = (time.perf_counter() - start - record["started"]) * 1000

        with torch.inference_mode():
            progress("Checking inputs", 0, 0)
            # Upstream looks sizes up by name in RESOLUTION_PRESETS (384, 512, 768 and the p-names).
            # Its model_resolution takes any side, so add the typed one instead of refusing it.
            from engine.apps import media
            media.RESOLUTION_PRESETS.setdefault(str(args.resolution), args.resolution)
            data = R.inputs(args)
            chunks = len(data["schedule"])
            report["low_hw"], report["high_hw"] = data["low_hw"], data["high_hw"]

            # --- CPU conditioning (resident encoders, captions remembered by text)
            record = stage("cpu")
            from engine.apps.media import load_audio, load_avatar_reference, load_image
            progress("Loading the text and audio encoders" if self.text is None else "Encoding captions", 0, 0)
            self._encoders()
            self._check(cancelled)
            data["pixels"] = load_image(args.image, *data["low_hw"])
            if refine:
                data["hr_pixels"] = load_image(args.image, *data["high_hw"])
            paths = dict.fromkeys(p for change in data["avatar_reference_timeline"] for p in change.images)
            data["reference_pixels"] = {p: load_avatar_reference(p, str(args.resolution)) for p in paths}
            audio = load_audio(args.audio, RATE)[:, :2, :data["samples"]].contiguous()
            R.check_shape("driving audio", audio, (1, 2, data["samples"]))
            data["audio"] = audio
            unique = list(dict.fromkeys(data["schedule"]))
            new_texts = list(dict.fromkeys(data["timeline"][i].prompt for i in unique
                                           if data["timeline"][i].prompt not in self.captions))
            features = self._encode(new_texts, audio, args.duration, progress, cancelled)
            data["captions"] = {i: self.captions[data["timeline"][i].prompt] for i in unique}
            R.check_shape("audio features", features, (1, 832, 8 + 25 * round(2 * args.duration)))
            if features.dtype != torch.float32 or not torch.isfinite(features).all():
                raise ValueError("Invalid DAC/wav2vec conditioning")
            data["audio_ref"], data["speech_cond"] = features.split((64, 768), dim=1)
            finish(record)
            self._check(cancelled)

            with tempfile.TemporaryDirectory(dir=work_root, prefix=".avatar-") as work:
                work = Path(work)
                wav, raw = work / "driving.wav", work / "frames.rgb"
                R.write_audio(wav, data["audio"], data["expected_frames"])

                # --- reference latents
                record = stage("reference_vae")
                progress("Encoding the portrait", 0, 0)
                vae = self._vae("vae_enc")
                for pixels, name in (("pixels", "source_latent"), ("hr_pixels", "hr_reference")):
                    if pixels in data:
                        data[name] = R.encode_reference(vae, data.pop(pixels), name)
                data["reference_latents"] = {p: R.encode_reference(vae, image, str(p))
                                             for p, image in data.pop("reference_pixels").items()}
                self._sleep_vaes()
                finish(record)

                # --- backbone
                record = stage("backbone")
                progress(f"Loading the {variant['label']} backbone" if self.backbone_key != (s["variant"], timesteps)
                         or not self.backbone_on_gpu else "Generating", 0, chunks)
                record.update(self._ensure_backbone(s["variant"], timesteps))
                low = self._run_backbone(s, data, progress, cancelled, record)
                finish(record)

                outputs = []
                if plain:
                    outputs.append(("no_refiner", data["low_hw"]))
                if refine:
                    outputs.append(("full", data["high_hw"]))
                for name, hw in outputs:
                    record = stage(name)
                    if name == "full":
                        self._decode_refined(s, data, low, raw, progress, cancelled, record)
                    else:
                        self._decode_low(data, low, raw, progress, cancelled)
                    finish(record)
                    progress("Writing the MP4", 0, 0)
                    target = out_dir / f"avatar_mini_{name}.mp4"
                    report["outputs"][name] = write_shareable_mp4(
                        R.probe_video, raw, wav, target, hw, data["expected_frames"])
                    high = out_dir / f"avatar_mini_{name}_high.mp4"
                    report["outputs"][f"{name}_high"] = write_lossless_mp4(
                        R.probe_video, raw, wav, high, hw, data["expected_frames"])
                    raw.unlink(missing_ok=True)
        report["wall_ms"] = (time.perf_counter() - start) * 1000
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated(0) / 2**20
        return report

    def _run_backbone(self, s, data, progress, cancelled, record):
        import torch
        from engine.transformer import ViduS3AvatarBackboneRequest
        model = self.backbone
        model.reset()
        kv = s.get("kv_cache_max_frames")
        if kv:
            model.window_chunks = (int(kv) - 4) // 3
        graph_key = (model.window_chunks, bool(s.get("cuda_graph")))
        if self.graph_key != graph_key:
            _drop_graph_runner(model)
            self.graph_key = graph_key
        if s.get("cuda_graph") and self.variants[s["variant"]]["backend"] != "bf16":
            from vidu_s3_nvfp4.cuda_graph import enable_avatar_cuda_graph
            enable_avatar_cuda_graph(model)
        h, w = data["low_hw"]
        low, previous, chunks = [], None, len(data["schedule"])
        changes = iter(data["avatar_reference_timeline"])
        upcoming = next(changes, None)
        request = ViduS3AvatarBackboneRequest(
            audio_ref=data["audio_ref"], speech_cond=data["speech_cond"], resolution=(h, w),
            duration=float(s["duration"]), seed=int(s["seed"]), cache_references=True)
        times = []
        try:
            for index, segment in enumerate(data["schedule"]):
                self._check(cancelled)
                progress("Generating", index, chunks)
                hidden, mask = data["captions"][segment] if previous != segment else (None, None)
                request = replace(request, prompt=hidden, prompt_mask=mask, mode="decode" if index else "prefill",
                                  cond_video_latent=None if index else data["source_latent"])
                at = max(0, index - 1) * 0.5
                change = None
                while upcoming is not None and upcoming.start <= at:
                    change, upcoming = upcoming, next(changes, None)
                if change is not None:
                    request = replace(request, references=tuple(data["reference_latents"][p] for p in change.images))
                t0 = time.perf_counter()
                with _StopBetweenBlocks(model, cancelled):
                    latent = model.infer(request).video_latent
                self.R.check_shape("backbone", latent, (1, 48, 3 if index else 1, h // 16, w // 16))
                low.append(latent.cpu())
                times.append((time.perf_counter() - t0) * 1000)
                if not low[-1].isfinite().all():
                    raise ValueError(f"Non-finite backbone latent at chunk {index}")
                del latent
                previous = segment
        finally:
            model.reset()
        record["chunk_ms"] = times
        progress("Generating", chunks, chunks)
        return low

    def _decode_low(self, data, low, raw, progress, cancelled):
        vae = self._vae("vae_light", light=True)
        try:
            with raw.open("wb") as stream:
                for i, latent in enumerate(low):
                    self._check(cancelled)
                    progress("Decoding", i, len(low))
                    frames, _ = self.R.decode_chunk(vae, latent, data["low_hw"], i == 0, {})
                    self.R.spool(stream, frames)
                    del frames
        finally:
            vae.streaming_decode_finish()
            self._sleep_vaes()

    def _decode_refined(self, s, data, low, raw, progress, cancelled, record):
        import torch
        from engine.transformer import ViduS3AvatarRefinerRequest
        progress("Loading the Refiner" if self.refiner is None or not self.refiner_on_gpu else "Refining", 0, 0)
        record.update(self._ensure_refiner())
        vae = self._vae("vae_feedback", light=True, feedback=True)
        model = self.refiner
        model.reset()
        reference, start = data["hr_reference"], 0
        windows = [torch.cat(low[:2], dim=2), *low[2:]]
        h, w = data["high_hw"]
        try:
            with raw.open("wb") as stream:
                for i, window in enumerate(windows):
                    self._check(cancelled)
                    progress("Refining", i, len(windows))
                    pos = 8 + i * 25
                    request = ViduS3AvatarRefinerRequest(
                        video_latent=window, audio_ref=data["audio_ref"][..., pos:pos + 25],
                        reference_latent=reference, latent_start=start, seed=int(s["seed"]))
                    with _StopBetweenBlocks(model, cancelled):
                        refined = model.infer(request).video_latent
                    self.R.check_shape("refiner", refined, (1, 48, window.shape[2], h // 16, w // 16))
                    frames, reference = self.R.decode_chunk(vae, refined, (h, w), i == 0, {},
                                                            feedback=i + 1 < len(windows))
                    del refined
                    self.R.spool(stream, frames)
                    del frames, request
                    start += window.shape[2]
        finally:
            vae.streaming_decode_finish()
            model.reset()
            self._sleep_vaes()
