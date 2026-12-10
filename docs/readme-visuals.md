# README visuals

[Back to the README](../README.md)

The overview shows Studio's caption, portrait, reference changes, generation settings and results.
The short loop shows the writer applying a caption plan with two segments and moving a reference
change to 4.5 seconds. Both use geometric illustrations and a simulated result. The writer returns
a fixture plan. The capture uses the app's real upload, writer, timeline and media views.

From a disposable checkout at the final release version, run:

```bash
VIDU_STUDIO_PYTHON=/path/to/test-venv/bin/python \
  node tools/ui_check.js --only-readme --shot /tmp/vidu-studio-readme
```

The check needs Node.js, Playwright Chromium, `ffmpeg` with libx264, and Python with Pillow,
SoundFile and imageio-ffmpeg. Set `PLAYWRIGHT_CORE` and `CHROME` if the browser installation
is outside their usual cache paths. The harness creates its own data directory, workspace and
model markers, uses spare loopback ports, disables voice autostart, and blocks browser requests
outside the fixture server. Capture mode allows only the reads, uploads and writer request
used by the recording. It checks the visible version against `VERSION`, asserts the plan
applied, and fails on page errors. No model loads or downloads are needed.

Review the still and every distinct GIF frame for correct rendering, visible paths and
private content, and inspect embedded metadata. Copy the reviewed `studio-overview.png`
and `writer-plan.gif` into `docs/screenshots/` and `docs/animation/`, respectively.
