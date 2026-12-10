# Vidu S3 Studio

A local browser studio for [Vidu S3 Avatar Mini](https://github.com/shengshu-ai/Vidu-S3).
Bring a portrait, driving audio or silence, and a caption. Add timed reference images, queue
takes, and reuse settings from results. Model setup uses the separate
[single-GPU runner](https://github.com/microbluey/vidu-s3-single-gpu-nvfp4).

![Studio 0.6.3 with a portrait, caption, timing controls, and two simulated result previews](docs/screenshots/studio-overview.png)

![A stubbed writer plan fills the caption timeline and moves the reference change to 4.5 seconds](docs/animation/writer-plan.gif)

[Reproduce these fixture captures](docs/readme-visuals.md).

## Quickstart

The published runner targets Linux x86-64, an RTX 5090, a CUDA 13-compatible NVIDIA driver,
CPython 3.14 and PyTorch 2.11.0+cu130. On Windows, use a Linux checkout and CUDA-enabled WSL2.
Install Git, Bash, system Python 3.10+ (launcher and Linux pidfd support), and either `uv` or `conda`.
Keep the workspace on a Linux filesystem with room for downloaded and converted weights.

Clone Studio into any directory. Clone the runner separately and set the paths for your checkouts.

```bash
git clone https://github.com/microbluey/vidu-s3-single-gpu-nvfp4.git "single gpu runner"
export VIDU_STUDIO_RUNNER="$PWD/single gpu runner"
export VIDU_S3_ROOT="$PWD/vidu workspace"
cd "$VIDU_STUDIO_RUNNER"
git checkout --detach 211eeba03fed2e74f66367d4eb4d973bdc638c27

# Pin the upstream revision used by this runner's documentation.
mkdir -p "$VIDU_S3_ROOT"
git clone https://github.com/shengshu-ai/Vidu-S3.git "$VIDU_S3_ROOT/Vidu-S3"
git -C "$VIDU_S3_ROOT/Vidu-S3" checkout --detach 8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85
bash scripts/setup_env.sh
```

Download the weights separately after reviewing the publishers' terms. The default source is
Hugging Face. Accept the Google model terms and authenticate with a read token using
`"$VIDU_S3_ROOT/venv/bin/hf" auth login` if needed. Add `--dry-run` to preview the download,
or add `--skip-refiner` for Avatar Mini alone.
[Vidu weights and license](https://huggingface.co/GensPI/Vidu-S3) ·
[T5Gemma weights](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) ·
[Gemma Terms of Use](https://ai.google.dev/gemma/terms) ·
[Runner model terms](https://github.com/microbluey/vidu-s3-single-gpu-nvfp4/blob/211eeba03fed2e74f66367d4eb4d973bdc638c27/README.md#license-and-model-terms)

```bash
"$VIDU_S3_ROOT/venv/bin/python" scripts/download_avatar_mini.py --root "$VIDU_S3_ROOT"

cd "/path/to/vidu-s3-studio"
CUDA_VISIBLE_DEVICES=0 ./start.sh
# Open http://127.0.0.1:8775
./stop.sh
```

Studio is an unauthenticated local app. Keep it on loopback. To select another physical GPU,
set `CUDA_VISIBLE_DEVICES` to its index or UUID before Studio starts. Studio uses logical `cuda:0`.

FP8 converts the published INT8 backbone on first use and caches the converted weights.
The Refiner appears when its checkpoint is installed. Studio checks for the runner's CPU block
offload support before offering BF16. The pinned public runner provides FP8 and the INT8
Refiner interfaces, and BF16 stays hidden with that revision. Studio's runner and upstream
interface checks use fixtures. End-to-end CUDA validation with the published pair is pending.

## Settings

`start.sh` and `stop.sh` use the same settings. Pass the same `--data` and `--port` overrides
to both. `./start.sh --stop` and `./start.sh --kill` also stop the selected Studio.

| Setting | Selection and default |
| --- | --- |
| Data, settings, queue, uploads, logs and PID | `--data`, then `VIDU_STUDIO_DATA`, then `data/` beside the Studio source. |
| Port | `--port`, then `PORT`, then `port` in `config.json`, then 8775. |
| Workspace | `--workspace`, then `VIDU_S3_ROOT`, then saved `workspace`, then a sibling `vidu-s3-workspace/`. The older `~/vidu-s3-workspace` is also discovered. |
| Runner checkout | `--runner`, then `VIDU_STUDIO_RUNNER`, then saved `runner_repo`. Studio discovers `vidu-s3-single-gpu-nvfp4/` or `vidu-s3-single-gpu/` beside Studio or the workspace, with the older `~/vidu-s3-single-gpu` as a fallback. |
| Interpreter | `--python`, then `VIDU_STUDIO_PYTHON`, then `venv/bin/python` inside the workspace. |
| Output | Set `output_dir` in Options. Default is `outputs/studio/` inside the workspace. |
| Quantization cache | Set `quant_cache_dir` in Options. Default is `quant_cache/` inside the workspace. Existing `quant_cache_ada/` takes precedence for compatibility. |
| BF16 checkpoint | Set `bf16_dir` in Options. Automatic discovery checks `models/avatar-mini/backbone/bf16/` and the older `bf16-models/avatar-mini/backbone/bf16/` layout in the workspace. |

Run both wrappers from the same directory when using relative overrides or relative saved paths.
Use absolute paths in saved settings when launching from multiple directories. Options saves to
`config.json` in the effective data directory.

## Optional services

**Prompt writer.** Use a local vision model served by llama.cpp with a compatible GGUF and
matching projector. Set **Prompt writer port** and **Writer launch** in Options. For example,
with port 8081 and your own model and projector paths:

```json
["llama-server", "-m", "/path/to/model.gguf", "--mmproj", "/path/to/mmproj.gguf", "-c", "32768", "-np", "1", "--host", "127.0.0.1", "--port", "8081"]
```

Studio accepts executable paths, PATH entries, and home-relative paths. Leave the launch blank
to use a compatible writer already running on loopback. Studio releases its avatar models before
launching the writer and stops only writers it starts. The idle timeout is configurable, and
writer output goes to `agent-service.log` in the data directory.

**Voice takes.** Set the Mondovoca checkout and port in Options, then use **Start Mondovoca** or
connect to a compatible instance on the selected port (default 8093). The panel stays dimmed
while the backend is offline. Set `VIDU_STUDIO_VOICE_AUTOSTART=0` to disable launch when the
panel opens. Both services are optional.

## Checks

Run `bash -n start.sh stop.sh`, then `node tools/ui_check.js` with Chromium and the Python
media dependencies available. Set `VIDU_STUDIO_PYTHON` to the workspace interpreter or a test
virtual environment with Pillow, SoundFile and imageio-ffmpeg. The browser check uses synthetic inputs and stubbed services.

## License and credits

Studio source is under [Apache License 2.0](LICENSE). The runner has its own MIT license.
Upstream code and the published model weights retain their respective terms.

[hodgemann](https://github.com/hodgemann) created and leads Studio. Claude Opus, Claude Sonnet,
and Qwen Code contributed to the implementation. The shared theme, tooltip and goose icon assets
come from [Mondocraft](https://github.com/hodgemann/Mondocraft), also under Apache 2.0.
The README illustrations and simulated results were created for these documentation fixtures.
See the [changelog](CHANGELOG.md).
