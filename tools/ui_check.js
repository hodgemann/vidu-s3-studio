#!/usr/bin/env node
/* Browser check for Vidu S3 Studio. Starts its own server on a spare port with a temporary data folder,
   never presses Generate (no model loads, no GPU use), and checks the page, tooltips, uploads and how
   Duration follows the audio, the offline dimming on stop and restart, and the whole prompt-writer loop
   against a stub writer (tools/stub_writer.py) — the real llama-server is never started here.

   It never uses the shipped example assets: the portrait and the audio are small files it generates
   (a plain PNG and synthesized WAVs), and the example button is checked against a mocked /api/example.

     node tools/ui_check.js [--shot DIR] [--only-readme]

   Needs a Playwright Chrome build in ~/.cache/ms-playwright and playwright-core (found in the npx cache,
   or set PLAYWRIGHT_CORE=/path/to/playwright-core and CHROME=/path/to/chrome). */
'use strict';
const fs = require('fs');
const path = require('path');
const os = require('os');
const net = require('net');
const { spawn, execFileSync } = require('child_process');
const zlib = require('zlib');

const root = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const shotDir = args.includes('--shot') ? args[args.indexOf('--shot') + 1] : null;
const capture = args.includes('--only-readme');
if (capture && !shotDir) throw new Error('--only-readme requires --shot DIR');
const python = process.env.VIDU_STUDIO_PYTHON || 'python3';
const version = fs.readFileSync(path.join(root, 'VERSION'), 'utf8').trim();
let port;
// A port nothing listens on, so the voice panel's health probe fails and it renders dimmed offline.
function deadPort() {
  return new Promise(resolve => {
    const s = net.createServer();
    s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)); });
  });
}

function playwright() {
  if (process.env.PLAYWRIGHT_CORE) return require(process.env.PLAYWRIGHT_CORE);
  try { return require('playwright-core'); } catch {}
  const npx = path.join(os.homedir(), '.npm', '_npx');
  const found = fs.existsSync(npx) && fs.readdirSync(npx).map(d => path.join(npx, d, 'node_modules', 'playwright-core'))
    .find(p => fs.existsSync(p));
  if (!found) throw new Error('playwright-core not found; set PLAYWRIGHT_CORE');
  return require(found);
}
function chrome() {
  if (process.env.CHROME) return process.env.CHROME;
  const base = path.join(os.homedir(), '.cache', 'ms-playwright');
  const dirs = fs.readdirSync(base).filter(d => /^chromium-\d+$/.test(d)).sort().reverse();
  for (const d of dirs) {
    const exe = path.join(base, d, 'chrome-linux64', 'chrome');
    if (fs.existsSync(exe)) return exe;
  }
  throw new Error('No Playwright Chrome build found; set CHROME');
}

const fixtures = fs.mkdtempSync(path.join(os.tmpdir(), 'vidu-studio-fixtures-'));
const data = path.join(fixtures, 'data');
const workspace = path.join(fixtures, 'workspace');
const runner = path.join(fixtures, 'runner');
fs.mkdirSync(data);
fs.mkdirSync(path.join(workspace, 'Vidu-S3'), { recursive: true });
fs.mkdirSync(path.join(runner, 'scripts'), { recursive: true });
fs.writeFileSync(path.join(runner, 'scripts', 'run_avatar_mini.py'), 'raise RuntimeError("fixture only")');
for (const model of ['avatar-mini/backbone/quantized', 'avatar-mini/backbone/bf16', 'refiner/avatar/quantized']) {
  const dir = path.join(workspace, 'models', model);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'config.json'), '{}');
}
let server;
let stubWriter = null;
function startServer() {
  server = spawn(python, ['server.py', '--port', String(port), '--data', data,
    '--workspace', workspace, '--runner', runner], {
    cwd: root, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', VIDU_STUDIO_VOICE_AUTOSTART: '0' },
    stdio: ['ignore', 'ignore', 'inherit'] });
}
function stopServer() {
  if (server.exitCode !== null || server.signalCode !== null) return Promise.resolve();
  return new Promise(resolve => { server.once('exit', resolve); server.kill(); });
}
async function waitUp() {
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(`http://127.0.0.1:${port}/api/health`)).ok) return; } catch {}
    await new Promise(r => setTimeout(r, 150));
  }
  throw new Error('server did not start');
}
async function waitStubUp(stubPort) {
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(`http://127.0.0.1:${stubPort}/health`)).ok) return; } catch {}
    await new Promise(r => setTimeout(r, 150));
  }
  throw new Error('stub writer did not start');
}
function readCalls(file) {
  return fs.readFileSync(file, 'utf8').trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
}
async function waitForCalls(file, n, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (readCalls(file).length >= n) return;
    await new Promise(r => setTimeout(r, 250));
  }
  throw new Error(`the stub writer did not receive ${n} call(s)`);
}

// ---- generated fixtures: never the shipped example assets ----
function crc32(buf) {
  let c, crc = 0xffffffff;
  for (const b of buf) { c = (crc ^ b) & 0xff; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crc = (crc >>> 8) ^ c; }
  return (crc ^ 0xffffffff) >>> 0;
}
function pngChunk(type, body) {
  const len = Buffer.alloc(4); len.writeUInt32BE(body.length);
  const tb = Buffer.concat([Buffer.from(type), body]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(tb));
  return Buffer.concat([len, tb, crc]);
}
// A plain RGB PNG, portrait-shaped, a soft vertical gradient.
function writePng(file, w, h, pixels) {
  const rows = [];
  for (let y = 0; y < h; y++) {
    const row = Buffer.alloc(1 + 3 * w);
    for (let x = 0; x < w; x++) {
      const shade = 90 + Math.round(100 * y / h);
      const rgb = pixels ? pixels(x / w, y / h) : [shade, shade - 20, shade - 40];
      row.set(rgb, 1 + 3 * x);
    }
    rows.push(row);
  }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  fs.writeFileSync(file, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), pngChunk('IHDR', ihdr),
    pngChunk('IDAT', zlib.deflateSync(Buffer.concat(rows))), pngChunk('IEND', Buffer.alloc(0))]));
}
// A 48 kHz stereo 16-bit WAV of `frames` samples: a quiet 220 Hz tone (the pitch tells fixtures apart).
function writeWav(file, frames, hz = 220) {
  const rate = 48000, ch = 2, data = Buffer.alloc(frames * ch * 2);
  for (let i = 0; i < frames; i++) {
    const v = Math.round(6000 * Math.sin(2 * Math.PI * hz * i / rate));
    data.writeInt16LE(v, 4 * i); data.writeInt16LE(v, 4 * i + 2);
  }
  const h = Buffer.alloc(44);
  h.write('RIFF', 0); h.writeUInt32LE(36 + data.length, 4); h.write('WAVE', 8); h.write('fmt ', 12);
  h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(ch, 22); h.writeUInt32LE(rate, 24);
  h.writeUInt32LE(rate * ch * 2, 28); h.writeUInt16LE(ch * 2, 32); h.writeUInt16LE(16, 34);
  h.write('data', 36); h.writeUInt32LE(data.length, 40);
  fs.writeFileSync(file, Buffer.concat([h, data]));
}
const fx = {
  png: path.join(fixtures, 'portrait.png'),
  png2: path.join(fixtures, 'portrait_2.png'),   // a second subject for the voice duty's near-copy check
  wav197: path.join(fixtures, 'line_1.97s.wav'),   // the 2026-12-09 case: 1.97 s must render at 2.0 s
  wav120: path.join(fixtures, 'line_1.2s.wav'),
  wav200: path.join(fixtures, 'line_2.0s.wav'),     // exactly on a half second: no extra half second
  wav760: path.join(fixtures, 'line_7.6s.wav'),     // long enough for the stub writer's 7 s plan
};
writePng(fx.png, 320, 400); writePng(fx.png2, 300, 420);
writeWav(fx.wav197, 94560, 220); writeWav(fx.wav120, 57600, 247);
writeWav(fx.wav200, 96000, 262); writeWav(fx.wav760, 364800, 294);

// Geometric illustrations for the README only. The fixtures contain no real faces or audio.
function ellipse(x, y, cx, cy, rx, ry) {
  return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1;
}

function portrait(x, y, alternate = false) {
  if (ellipse(x, y, .50, .533, .043, .01)) return [110, 55, 55];
  if (ellipse(x, y, .50, .541, .027, .006)) return [185, 92, 88];
  for (const cx of [.419, .577]) {
    if (ellipse(x, y, cx, .443, .011, .013)) return [44, 37, 42];
    if (ellipse(x, y, cx, .441, .031, .013)) return [246, 227, 202];
    if (ellipse(x, y, cx, .403, .037, .006)) return [66, 39, 45];
  }
  if (ellipse(x, y, .5, .48, .018, .034)) return [204, 121, 97];
  if (ellipse(x, y, .5, .374 - .26 * (x - .38), .205, .099) ||
      ellipse(x, y, .323, .40, .047, .137)) return [65, 39, 49];
  if (ellipse(x, y, .5, .455, .166, .155)) return [237, 163 - y * 17, 119];
  if (ellipse(x, y, .5, .605, .075, .075)) return [197, 114, 95];
  if (ellipse(x, y, .5, .93, .36, .295)) {
    if (Math.abs(x - .5) < .09 - (y - .65) * .16) return [238, 224, 186];
    return alternate ? [72, 128, 114] : [164, 80, 73];
  }
  if (ellipse(x, y, .5, .425, .225, .228)) return [65, 39, 49];
  if (ellipse(x, y, .5, .48, .4, .328)) return [229, 178, 108];
  return [33 + y * 32, 95 + y * 16, 94 + y * 10];
}

async function recordReadme(page, recordFile) {
  const output = path.resolve(shotDir);
  fs.mkdirSync(output, { recursive: true });
  const fixtureWord = 'Simulated result · Portrait and jacket reference';
  const clips = [false, true].map((alternate, i) => {
    const image = path.join(fixtures, `fixture-preview-${i}.png`);
    writePng(image, alternate ? 640 : 320, alternate ? 800 : 400, (x, y) => portrait(x, y, alternate));
    const video = path.join(fixtures, `fixture-preview-${i}.mp4`);
    execFileSync('ffmpeg', ['-loglevel', 'error', '-loop', '1', '-i', image, '-t', '3',
      '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-threads', '1', video]);
    return video;
  });
  const initial = 'A seated presenter smiles and waves. At 4.5 seconds, a green jacket replaces her cardigan.';
  const job = {
    id: 'demopreview1', batch: 'readme', created: Date.UTC(2026, 11, 10, 12) / 1000,
    status: 'done', settings: { variant_label: 'Avatar Mini · FP8', caption: fixtureWord,
      image_name: 'presenter.png', audio_name: 'Silence', resolution: 384, duration: 3, output: 'both',
      seed: 42, kv_cache_max_frames: 10 },
    outputs: Object.fromEntries(['no_refiner', 'full'].map((name, i) =>
      [name, { path: clips[i], width: i ? 640 : 320, height: i ? 800 : 400, seconds: 3 }])),
  };
  fs.writeFileSync(path.join(data, 'history.json'), JSON.stringify([job]));
  startServer();
  await waitUp();
  await page.goto(`http://127.0.0.1:${port}/`);
  await page.waitForFunction(v => document.getElementById('version').textContent === `Vidu S3 Studio ${v}`, version);
  const presenter = path.join(fixtures, 'presenter.png');
  const jacket = path.join(fixtures, 'green-jacket.png');
  writePng(presenter, 320, 400, portrait);
  writePng(jacket, 160, 200, (x, y) => {
    const fabric = y > .18 && y < .85 && Math.abs(x - .5) < .32 + (.5 - y) * .18;
    return fabric && Math.abs(x - .5) > .025 ? [65, 126, 111] : [231, 190, 121];
  });
  const choose = async (selector, name) => {
    const opened = page.waitForEvent('filechooser');
    await page.locator(selector).click();
    await (await opened).setFiles(name);
  };
  await choose('#imageslot .drop', presenter);
  await page.locator('#imageslot img').waitFor();
  await page.click('#silent');
  await page.fill('#prompt', initial);
  await page.fill('#res', '384');
  await page.fill('#dur', '8');
  await page.click('#chgtoggle');
  await page.click('#chgadd');
  const reference = '[aria-label="Reference image 1"]';
  await choose(reference, jacket);
  await page.locator(`${reference} img`).waitFor();
  await page.waitForFunction(() => document.querySelectorAll('#out video').length === 2);
  await page.locator('#out video').evaluateAll(videos => Promise.all(videos.map(async video => {
    video.muted = true;
    await video.play();
    video.pause();
  })));
  await page.waitForFunction(() => [...document.querySelectorAll('#out video')].every(v => v.readyState >= 3));
  if (!(await page.locator('#out').innerText()).includes(fixtureWord)) throw new Error('Simulated result label missing');
  for (const selector of ['#prompt', '#imageslot img', '#output', '#version']) {
    const bounds = await page.locator(selector).boundingBox();
    if (!bounds || bounds.y < 0 || bounds.y + bounds.height > page.viewportSize().height)
      throw new Error(`${selector} must be fully visible in the overview`);
  }
  await page.mouse.move(410, 790);
  await page.screenshot({ path: path.join(output, 'studio-overview.png'), animations: 'disabled' });

  await page.click('#agent-write');
  await page.fill('#agent-instruct', 'She waves, then a green jacket replaces her cardigan.');
  const frameDir = path.join(fixtures, 'writer-frames');
  fs.mkdirSync(frameDir);
  // Show actual click positions in headless frames, where Chromium omits the system pointer.
  await page.evaluate(() => {
    const pointer = document.createElement('div');
    Object.assign(pointer.style, { position: 'fixed', pointerEvents: 'none', zIndex: 2147483647,
      width: '16px', height: '16px', border: '2px solid white', borderRadius: '50%',
      background: '#18a6afaa', transform: 'translate(-50%, -50%)', boxShadow: '0 0 4px #000' });
    document.body.append(pointer);
    document.addEventListener('mousemove', e => {
      pointer.style.left = `${e.clientX}px`;
      pointer.style.top = `${e.clientY}px`;
    });
  });
  const manifest = [];
  const frame = async seconds => {
    const file = `frame-${manifest.length}.png`;
    await page.screenshot({ path: path.join(frameDir, file), clip: { x: 0, y: 0, width: 400, height: 1060 },
      animations: 'disabled' });
    manifest.push({ file, seconds });
  };
  const moveTo = async selector => {
    const locator = page.locator(selector).first();
    await locator.scrollIntoViewIfNeeded();
    const box = await locator.boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    return locator;
  };
  const write = await moveTo('#agent-go');
  await frame(0.8);
  await write.click();
  await frame(0.3);
  await waitForCalls(recordFile, 1);
  const use = await moveTo('#agent-result .row button');
  await frame(1.1);
  await use.click();
  const plan = JSON.parse(await page.inputValue('#prompt'));
  if (plan.length !== 2 || +(await page.inputValue('#dur')) !== 7 ||
      +(await page.locator('.chgrow input').first().inputValue()) !== 4.5) throw new Error('Writer plan did not apply');
  await moveTo('#prompt');
  await frame(1.5);
  const concat = path.join(frameDir, 'frames.ffconcat');
  fs.writeFileSync(concat, 'ffconcat version 1.0\n' +
    manifest.map(f => `file '${f.file}'\nduration ${f.seconds}\n`).join('') +
    `file '${manifest.at(-1).file}'\n`);
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-filter_complex_threads', '1', '-i', concat,
    '-filter_complex', 'fps=10,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer',
    '-loop', '0', path.join(output, 'writer-plan.gif')]);
}

let failures = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) failures++; };

(async () => {
  port = await deadPort();
  const voicePort = await deadPort();
  const deadAgentPort = await deadPort();
  const offlineConfig = { voice_port: voicePort, agent_port: deadAgentPort, mondovoca_dir: path.join(fixtures, 'no-voice') };
  const configPath = path.join(data, 'config.json');
  const recordFile = path.join(data, 'agent-calls.jsonl');
  fs.writeFileSync(recordFile, '');
  const startStub = async () => {
    const stubPort = await deadPort();
    stubWriter = spawn(python, [path.join(__dirname, 'stub_writer.py'), recordFile, String(stubPort)], { stdio: 'ignore' });
    await waitStubUp(stubPort);
    return stubPort;
  };
  fs.writeFileSync(configPath, JSON.stringify(capture ? { ...offlineConfig, agent_port: await startStub() } : offlineConfig));
  if (!capture) { startServer(); await waitUp(); }
  const { chromium } = playwright();
  const browser = await chromium.launch({ executablePath: chrome() });
  const page = await browser.newPage({ viewport: capture ? { width: 1240, height: 1200 } : { width: 1500, height: 950 },
    locale: 'en-US', timezoneId: 'UTC', serviceWorkers: 'block' });
  const errors = [];
  const allowedPosts = new Set(['/api/upload', '/api/agent/write']);
  const captureReads = /^(\/$|\/(favicon\.ico|themes\.(css|js)|tooltips\.js)$|\/(uploads|media)\/|\/api\/(health|config|state|agent\/(health|job\/[^/]+))$)/;
  await page.route('**/*', route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== `http://127.0.0.1:${port}`) return route.abort();
    if (capture && !(request.method() === 'GET' && captureReads.test(url.pathname)) &&
        !(request.method() === 'POST' && allowedPosts.has(url.pathname))) return route.abort();
    if (url.pathname === '/api/generate') throw new Error('Unexpected generation request');
    return route.continue();
  });
  page.on('pageerror', e => errors.push(String(e)));
  try {
    if (capture) {
      await recordReadme(page, recordFile);
      if (errors.length) throw new Error(errors.join('; '));
      console.log(`Captured Studio ${version}: simulated results, reference upload, writer plan, no page errors`);
      return;
    }
    await page.goto(`http://127.0.0.1:${port}/`);
    await page.waitForFunction(() => document.getElementById('model').options.length > 0);
    const models = await page.$$eval('#model option', o => o.map(x => x.textContent));
    check(models.join() === 'Avatar Mini · FP8', 'FP8 is available and BF16 is gated even when its checkpoint exists');
    check(await page.textContent('#version') === `Vidu S3 Studio ${version}`, 'rendered version matches VERSION');
    check(await page.evaluate(() => getComputedStyle(document.getElementById('left')).width) === '400px', 'sidebar is 400px');
    check(await page.evaluate(() => getComputedStyle(document.getElementById('go')).fontWeight) === '600', 'primary button style');

    // ---- uploads through the real file picker, and Duration following the audio ----
    const put = async (target, file) => {
      const name = path.basename(file);
      await page.evaluate(t => { pickTarget = t; }, target);
      await page.setInputFiles('#filepick', file);
      await page.waitForFunction(([t, n]) => form[t]?.name === n, [target, name], { timeout: 15000 });
      return page.evaluate(t => form[t], target);
    };
    const dur = async () => +(await page.inputValue('#dur'));
    const typeDur = async v => { await page.fill('#dur', String(v)); await page.dispatchEvent('#dur', 'change'); };
    const pngMeta = await put('image', fx.png);
    await page.waitForFunction(() => document.querySelector('#imageslot img'));
    check(pngMeta.kind === 'image' && pngMeta.info.width === 320, 'a generated PNG fills the portrait slot');
    await page.fill('#prompt', 'A woman talks to the camera in a quiet room.');
    check(await dur() === 4, 'Duration starts at the default 4 s');
    const m197 = await put('audio', fx.wav197);
    await page.waitForFunction(() => document.querySelector('#audioslot audio'));
    check(Math.abs(m197.info.seconds - 1.97) < 1e-9, `a synthesized WAV fills the audio slot (${m197.info.seconds} s)`);
    check(await dur() === 2, `a 1.97 s line rounds UP to 2.0 s, not down to 1.5 (${await dur()})`);
    let hint = await page.textContent('#hint');
    check(/Video \d+×\d+/.test(hint), `size hint: ${hint}`);
    check(hint.includes('the last 0.03 s is silence'), 'the hint names the silent tail');
    // Resolution: a number field with a preset list; any typed size reaches the hint at once.
    check(await page.inputValue('#res') === '768', `Resolution defaults to 768 (${await page.inputValue('#res')})`);
    const presets = await page.$$eval('#res-presets option', o => o.map(x => x.value).join());
    check(presets === '384,512,768,1024', `the Resolution list offers 384, 512, 768, 1024 (${presets})`);
    const want = await page.evaluate(() => sizeFor(1024, form.image.info));
    await page.fill('#res', '1024');
    hint = await page.textContent('#hint');
    check(hint.includes(`Video ${want[1]}×${want[0]}`), `a typed 1024 updates the size hint: ${hint}`);
    await page.fill('#res', '768');
    const m760 = await put('audio', fx.wav760);
    check(await dur() === 8, `a longer take raises a Duration left from the earlier take (2 → ${await dur()})`);
    await put('audio', fx.wav120);
    check(await dur() === 1.5, `a shorter take lowers it to the new audio (8 → ${await dur()})`);
    await put('audio', fx.wav200);
    check(await dur() === 2, `audio of exactly 2.0 s stays at 2.0 s (${await dur()})`);
    await typeDur(1);
    hint = await page.textContent('#hint');
    check(hint.includes('the audio runs 1.00 s past the duration and is cut'), `a typed shorter Duration is flagged: ${hint}`);
    await page.reload();
    await page.waitForFunction(() => document.getElementById('model').options.length > 0 && form.audio);
    check(await dur() === 1, `a Duration typed after the audio is kept, across a reload (${await dur()})`);
    // The example button, against a mocked /api/example (the shipped assets are never used here).
    await page.route('**/api/example', r => r.fulfill({ contentType: 'application/json',
      body: JSON.stringify({ image: pngMeta, audio: m197, caption: 'A woman talks to the camera in a quiet room.' }) }));
    await typeDur(6);
    await page.click('#example');
    await page.waitForFunction(n => form.audio?.name === n, m197.name);
    check(await dur() === 2, `the example loader fits Duration the same way (6 → ${await dur()})`);
    await page.unroute('**/api/example');
    // Silent: no audio upload; Duration stays as typed and Generate sends the silence id.
    {
      await typeDur(5);
      await page.click('#silent');
      await page.waitForFunction(() => form.audio?.kind === 'silence');
      check(await page.evaluate(() => !document.querySelector('#audioslot audio') && document.querySelector('#audioslot .drop').textContent === 'Silence'),
        'Silent fills the audio slot with Silence and no player');
      check(await dur() === 5, `Silent keeps the typed Duration (${await dur()})`);
      check(await page.isHidden('#silent'), 'the Silent button hides while the slot is silent');
      hint = await page.textContent('#hint');
      check(hint.includes('silent: the caption alone drives the motion'), `the hint names the silent take: ${hint}`);
      await page.reload();
      await page.waitForFunction(() => document.getElementById('model').options.length > 0 && form.audio);
      check(await page.evaluate(() => form.audio.kind === 'silence'), 'Silent survives a reload');
      let sent = null;
      await page.route('**/api/generate', r => { sent = r.request().postDataJSON();
        r.fulfill({ contentType: 'application/json', body: '{"ids":[]}' }); });
      await page.click('#go');
      await page.waitForFunction(() => !document.getElementById('go').disabled);
      check(sent?.audio === 'silence' && sent?.duration === 5, `Generate sends the silence id (${JSON.stringify(sent && { audio: sent.audio, duration: sent.duration })})`);
      await page.unroute('**/api/generate');
      await page.click('#audioslot .x');
      check(await page.isVisible('#silent') && !(await page.evaluate(() => form.audio)), 'removing Silence empties the slot and shows the button again');
      await put('audio', fx.wav197);
    }
    // Stop, then Force stop while the stop is pending, against a mocked running job (no model runs).
    {
      const fake = { id: 'fakejob00001', batch: 'fakebatch1', created: Date.now() / 1000, started: Date.now() / 1000,
        status: 'running', stage: 'Generating', done: 4, total: 5, outputs: {},
        settings: { variant: 'bf16', variant_label: 'Avatar Mini · BF16', caption: 'A test caption.', image_name: 'x.png',
          audio_name: 'x.wav', resolution: 1024, duration: 2, output: 'mini', seed: 1, kv_cache_max_frames: 31,
          low_hw: [928, 1152] } };
      const calls = [];
      await page.route('**/api/state*', async r => {
        const real = await (await r.fetch()).json();
        real.active = fake.status === 'running' ? [fake] : []; real.busy = !!real.active.length;
        // Once it is stopped, the job comes back through the history, as the real server sends it.
        if (fake.status !== 'running') { real.jobs = [...(real.jobs || []).filter(j => j.id !== fake.id), fake]; real.history_rev = -2; }
        r.fulfill({ contentType: 'application/json', body: JSON.stringify(real) });
      });
      await page.route('**/api/cancel', r => { calls.push('cancel'); fake.stage = 'Stopping';
        r.fulfill({ contentType: 'application/json', body: '{"ok":true}' }); });
      await page.route('**/api/force-stop', r => { calls.push('force');
        Object.assign(fake, { status: 'cancelled', stage: 'Stopped', error: 'Force-stopped: the studio restarted and unloaded its models.' });
        r.fulfill({ contentType: 'application/json', body: '{"ok":true}' }); });
      const stopBtn = '#bfakebatch1 .tile .stop';
      await page.waitForSelector(stopBtn, { timeout: 10000 });
      check(await page.textContent(stopBtn) === 'Stop', 'a running job shows Stop');
      await page.click(stopBtn);
      await page.waitForFunction(sel => document.querySelector(sel)?.textContent === 'Force stop', stopBtn, { timeout: 10000 });
      check(calls.join() === 'cancel', `Stop sends /api/cancel (${calls})`);
      let dialog = '';
      page.once('dialog', d => { dialog = d.message(); d.dismiss(); });
      await page.click(stopBtn);
      await page.waitForTimeout(300);
      check(dialog.includes('restarts Vidu S3 Studio') && calls.join() === 'cancel', 'Force stop asks first, and a dismissed dialog sends nothing');
      page.once('dialog', d => d.accept());
      await page.click(stopBtn);
      await page.waitForFunction(() => !document.querySelector('#bfakebatch1 .tile .stop'), null, { timeout: 10000 });
      check(calls.join() === 'cancel,force', `Force stop sends /api/force-stop (${calls})`);
      check((await page.textContent('#bfakebatch1 .tile')).includes('Force-stopped'), 'the tile then reads Force-stopped');
      for (const r of ['**/api/state*', '**/api/cancel', '**/api/force-stop']) await page.unroute(r);
      await page.evaluate(() => { historyRev = -1; return poll(); });
    }
    // A voice take's Use, against a mocked /api/voice/ingest: same fitting as an upload.
    await page.route('**/api/voice/ingest', r => r.fulfill({ contentType: 'application/json', body: JSON.stringify(m760) }));
    await typeDur(1.5);
    await page.evaluate(() => voiceUse({ id: 'fixture' }, document.createElement('button')));
    check(await dur() === 8, `a voice take's Use fits Duration to it (1.5 → ${await dur()})`);
    await page.unroute('**/api/voice/ingest');

    // Media default volume: the audio players are preload="none", so their metadata is not fetched
    // until asked for. Force the load and check the page sets 40% before anything can play.
    await page.evaluate(() => document.querySelector('#audioslot audio').load());
    await page.waitForFunction(() => (document.querySelector('#audioslot audio')?.readyState ?? 0) >= 1, null, { timeout: 15000 });
    check(await page.evaluate(() => document.querySelector('#audioslot audio').volume) === 0.4, 'audio plays at 40% by default');

    // Voice panel: Mondovoca points at a dead port in this check, so it renders dimmed offline and the
    // avatar flow above still works. Opening the panel must not throw.
    await page.waitForFunction(() => document.getElementById('voicebox').classList.contains('mondovoca-off'), null, { timeout: 15000 });
    check(true, 'voice panel dims when Mondovoca is offline');
    check(await page.evaluate(() => getComputedStyle(document.getElementById('voiceoffnote')).display) !== 'none', 'offline note shows');
    check(await page.evaluate(() => getComputedStyle(document.querySelector('#voicebox .voice-controls')).pointerEvents) === 'none', 'voice controls are inert while offline');
    const errsBefore = errors.length;
    await page.click('#voicetoggle');
    await page.waitForTimeout(400);
    check(await page.evaluate(() => !document.getElementById('voicebox').classList.contains('closed')), 'voice panel opens');
    check(errors.length === errsBefore, `opening the voice panel is quiet${errors.length > errsBefore ? ': ' + errors.slice(errsBefore).join('; ') : ''}`);
    await page.click('#voicetoggle'); // close it again so later layout checks are undisturbed

    // Voice guidance (cfg): against mocked /api/voice/* routes, so Mondovoca is never contacted.
    const takeBodies = [];
    const json = (r, v) => r.fulfill({ contentType: 'application/json', body: JSON.stringify(v) });
    await page.route('**/api/voice/health', r => json(r, { online: true }));
    await page.route('**/api/voice/config', r => json(r, { models: [
      { id: 'tiny-voca', name: 'Tiny Voca', ready: true }, { id: 'qwen3-tts', name: 'Qwen3-TTS', ready: true, modes: {} },
      { id: 'robin', name: 'Robin', ready: true }] }));
    await page.route('**/api/voice/takes', r => {
      if (r.request().method() === 'POST') { takeBodies.push(JSON.parse(r.request().postData())); return json(r, { id: 'mock' + takeBodies.length }); }
      return json(r, { takes: [] });
    });
    await page.route('**/api/voice/take/*', r => json(r, { state: 'done' }));
    await page.click('#voicetoggle');
    await page.evaluate(() => voiceRefresh());
    await page.waitForFunction(() => !document.getElementById('voicebox').classList.contains('mondovoca-off') && document.getElementById('voice-engine').options.length === 3);
    const cfgShown = async id => { await page.selectOption('#voice-engine', id); return page.evaluate(() => !document.getElementById('voice-cfgbox').hidden); };
    check(!(await cfgShown('tiny-voca')) && !(await cfgShown('qwen3-tts')) && await cfgShown('robin'), 'the cfg field shows for Robin only');
    check(await page.evaluate(() => { const e = document.getElementById('voice-cfg'); return e.hasAttribute('data-tooltip') && !e.hasAttribute('style') && !e.parentElement.hasAttribute('style'); }), 'the cfg field has a tooltip and no inline style');
    check(await page.evaluate(() => { const e = document.getElementById('voice-cfg'); return [e.min, e.max, e.step, e.placeholder].join(); }) === '1,10,0.1,1', 'the cfg field matches Robin: 1 to 10, step 0.1, default 1');
    const takeBody = async () => { const n = takeBodies.length; await page.click('#voice-go'); for (let i = 0; i < 50 && takeBodies.length === n; i++) await page.waitForTimeout(100); return takeBodies.at(-1); };
    await page.fill('#voice-script', 'Treat your AI right.');
    await page.fill('#voice-cfg', '');
    let tb = await takeBody();
    check(tb && !('cfg' in tb), `an empty cfg sends nothing (${JSON.stringify(tb)})`);
    await page.fill('#voice-cfg', '3');
    tb = await takeBody();
    check(tb && tb.cfg === 3 && tb.model === 'robin', `cfg 3 goes into the Robin take request (${JSON.stringify(tb)})`);
    // A CUDA take beside loaded avatar models frees them without asking, then starts the take.
    check(await page.evaluate(() => !document.getElementById('voice-unload')), 'there is no voice unload confirmation row');
    const voiceUnloads = [];
    await page.route('**/api/unload', r => { voiceUnloads.push('unload'); return json(r, { ok: true, loaded: [] }); });
    await page.evaluate(() => { loaded = ['Backbone (GPU)']; });
    tb = await takeBody();
    check(voiceUnloads.length === 1 && tb && tb.model === 'robin', `a Robin take unloads the avatar models, then starts (${voiceUnloads.length} unload)`);
    check(await page.evaluate(() => loaded.length === 0), 'the loaded list is empty after the voice unload');
    await page.unroute('**/api/unload');
    await page.reload();
    await page.waitForFunction(() => document.getElementById('model').options.length > 0);
    check(await page.inputValue('#voice-cfg') === '3', 'the cfg value persists across a reload');
    for (const r of ['**/api/voice/health', '**/api/voice/config', '**/api/voice/takes', '**/api/voice/take/*']) await page.unroute(r);
    await page.evaluate(() => voiceRefresh());
    await page.waitForFunction(() => document.getElementById('voicebox').classList.contains('mondovoca-off'), null, { timeout: 15000 });

    // Prompt writer: the writer port is dead in this run, so the panel renders dimmed offline and
    // the avatar flow above still works. Opening it must not throw, and must not autostart anything.
    await page.waitForFunction(() => document.getElementById('agentbox').classList.contains('agent-off'), null, { timeout: 15000 });
    check(true, 'prompt-writer panel dims when the writer is offline');
    check(await page.evaluate(() => getComputedStyle(document.getElementById('agentoffnote')).display) !== 'none', 'the writer offline note shows');
    check(await page.evaluate(() => getComputedStyle(document.querySelector('#agentbox .agent-controls')).pointerEvents) === 'none', 'writer controls are inert while offline');
    const noTip = await page.$$eval('#agentbox button, #agentbox textarea, #agentbox select, #agentbox input',
      els => els.filter(e => !e.hasAttribute('data-tooltip')).map(e => e.id || e.tagName));
    check(noTip.length === 0, `every prompt-writer control has a tooltip${noTip.length ? ': ' + noTip.join(', ') : ''}`);
    check(await page.evaluate(() => document.getElementById('agent-write').hasAttribute('data-tooltip')), 'the caption-box Write the caption button has a tooltip');
    const errsBeforeAgent = errors.length;
    await page.click('#agenttoggle');
    await page.waitForTimeout(400);
    check(await page.evaluate(() => !document.getElementById('agentbox').classList.contains('closed')), 'prompt-writer panel opens');
    check(errors.length === errsBeforeAgent, `opening the prompt-writer panel is quiet${errors.length > errsBeforeAgent ? ': ' + errors.slice(errsBeforeAgent).join('; ') : ''}`);
    // Starting the writer beside loaded avatar models frees them without asking, then asks the
    // server to validate the launch before releasing any avatar models.
    check(await page.evaluate(() => !document.getElementById('agent-unload')), 'there is no unload confirmation row');
    await page.evaluate(() => { loaded = ['Avatar Mini']; });
    const refused = await page.request.post(`http://127.0.0.1:${port}/api/agent/start`, { data: {} });
    check((await refused.json()).error.includes('Configure Writer launch'), 'blank launch gives an actionable offline error');
    const startCalls = [];
    await page.route('**/api/agent/start', r => {
      startCalls.push('start');
      return r.fulfill({ json: { online: false, loaded: [], error: 'mocked start' } });
    });
    await page.click('#agentstart');
    await page.waitForFunction(() => loaded.length === 0);
    check(startCalls.join() === 'start', 'writer startup uses one server handoff and refreshes loaded models');
    await page.unroute('**/api/agent/start');
    await page.click('#agenttoggle'); // close it again so later layout checks are undisturbed

    // Tooltip after hover delay
    await page.hover('#gear'); await page.waitForTimeout(800);
    check(await page.evaluate(() => !document.getElementById('mc-tooltip').hidden), 'styled tooltip on hover');
    await page.mouse.move(700, 600);

    // Options dialog opens and closes on an outside click
    await page.click('#gear');
    check(await page.evaluate(() => getComputedStyle(document.getElementById('modal')).display) === 'flex', 'Options opens');
    await page.mouse.click(5, 5);
    check(await page.evaluate(() => getComputedStyle(document.getElementById('modal')).display) === 'none', 'Options closes on an outside click');

    await page.click('#chgtoggle'); await page.click('#chgadd');
    check(await page.$$eval('.chgrow', r => r.length) === 1, 'reference change row added');
    await page.click('#advanced summary');
    if (shotDir) { fs.mkdirSync(shotDir, { recursive: true }); await page.screenshot({ path: path.join(shotDir, 'studio.png') }); }

    // ---- prompt writer: the whole loop against a stub writer, without a GPU ----
    const stubPort = await startStub();
    await stopServer();
    fs.writeFileSync(configPath, JSON.stringify({ ...offlineConfig, agent_port: stubPort }));
    startServer(); await waitUp();
    await page.evaluate(() => agentRefresh());
    await page.waitForFunction(() => !document.getElementById('agentbox').classList.contains('agent-off'), null, { timeout: 15000 });
    check(true, 'the writer panel brightens when the stub writer answers');
    // The caption-box button opens the panel and focuses the instruction field.
    await page.click('#agent-write');
    check(await page.evaluate(() => !document.getElementById('agentbox').classList.contains('closed')), 'the Write the caption button opens the panel');
    check(await page.evaluate(() => document.activeElement === document.getElementById('agent-instruct')), 'the instruction field takes focus');
    // One reference row with the fixture portrait as <Image1>, so the plan can move its start. The audio is
    // the 7.6 s fixture (Duration 8), so the stub's 7 s plan is shorter than the audio.
    await page.evaluate(() => { form.changes = [{ start: 1, images: [form.image, null, null, null] }]; renderChanges(); saveForm(); });
    await page.fill('#agent-instruct', 'she waves, then at 4.5 seconds the jacket photo replaces her cardigan');
    await page.click('#agent-go');
    await waitForCalls(recordFile, 1);
    await page.waitForFunction(() => document.querySelector('#agent-result .row button'), null, { timeout: 15000 });
    await page.evaluate(() => document.querySelector('#agent-result .row button').click());   // Use
    const caption = await page.inputValue('#prompt');
    check(caption.trim().startsWith('['), 'Use puts a JSON timeline in the caption box');
    const segments = JSON.parse(caption);
    check(segments.length === 2, `the timeline holds the plan's segments (${segments.length})`);
    const headings = ['Multimodal Input Description', 'Visual Style', 'Static Description', 'Retention Analysis',
                      'Shot Overview', 'Dynamic Description', 'Frame Overlays'];
    check(segments.every(s => headings.every(h => s.prompt.includes('# ' + h))), 'every segment carries the seven headings');
    const duration = +(await page.inputValue('#dur'));
    check(duration === 7, `Duration moved to the plan total, not raised to the audio (${duration})`);
    check(await page.evaluate(() => form.changes[0].start) === 4.5, 'the reference row start moved to the plan time');
    const calls = readCalls(recordFile);
    const imageParts = calls[0].messages.flatMap(m => Array.isArray(m.content) ? m.content : []);
    check(imageParts.some(p => p.type === 'image_url' && (p.image_url?.url || '').startsWith('data:image/')), 'the stub received the portrait as a data:image/ part');
    // Refine: the second call carries the first plan as history, and the system prompt is byte-identical.
    await page.evaluate(() => document.getElementById('agent-result').replaceChildren());
    await page.fill('#agent-instruct', 'more wave, less head tilt');
    await page.click('#agent-go');
    await waitForCalls(recordFile, 2);
    await page.waitForFunction(() => document.querySelector('#agent-result .row button'), null, { timeout: 15000 });
    const refine = readCalls(recordFile);
    const systems = refine.map(call => call.messages.filter(m => m.role === 'system'));
    check(systems.every(list => list.length === 1), 'the stub received exactly one system message per call');
    check(systems[0][0].content === systems[1][0].content, 'the system prompt is byte-identical between the first and the refine call');
    check(refine[1].messages.some(m => m.role === 'assistant'), 'the refine call carries the previous plan as an assistant turn');

    // ---- the writer's voice duty, against the stub writer and a mocked Mondovoca catalog ----
    const vjson = (r, v) => r.fulfill({ contentType: 'application/json', body: JSON.stringify(v) });
    await page.route('**/api/voice/health', r => vjson(r, { online: true }));
    await page.route('**/api/voice/config', r => vjson(r, { models: [
      { id: 'tiny-voca', name: 'Tiny Voca', ready: true },
      { id: 'qwen3-tts', name: 'Qwen3-TTS', ready: true, modes: {}, speakers: { ryan: 'Ryan · rhythmic male · English', sohee: 'Sohee · warm female · Korean' } },
      { id: 'robin', name: 'Robin', ready: true }] }));
    await page.route('**/api/voice/takes', r => vjson(r, { takes: [] }));
    await page.evaluate(() => { voiceRecent = []; voiceOnline = false; });
    await page.click('#voicetoggle');
    await page.evaluate(() => voiceRefresh());
    await page.waitForFunction(() => !document.getElementById('voicebox').classList.contains('mondovoca-off') && document.getElementById('voice-engine').options.length === 3);
    check(await page.evaluate(() => document.getElementById('voice-describe').hasAttribute('data-tooltip')), 'Describe from portrait has a tooltip');
    const place = await page.evaluate(() => {
      const b = document.getElementById('voice-describe').getBoundingClientRect();
      const t = document.getElementById('voice-instruct').getBoundingClientRect();
      const g = document.getElementById('voice-go').getBoundingClientRect();
      return { right: Math.abs(b.right - t.right), gap: g.top - b.bottom };
    });
    check(place.right < 1, `the describe button lines up with the description box's right edge (off by ${place.right.toFixed(1)} px)`);
    check(place.gap >= 6, `the describe button keeps clear of Generate voice (${place.gap.toFixed(1)} px apart)`);
    await page.selectOption('#voice-engine', 'tiny-voca');
    check(await page.evaluate(() => document.getElementById('voice-describe').offsetParent === null), 'the describe button hides for Tiny Voca');
    await page.selectOption('#voice-engine', 'robin');
    await page.fill('#voice-script', 'Back in my day we walked to school uphill both ways.');
    await page.fill('#voice-instruct', '');
    const nVoice = readCalls(recordFile).length;
    await page.click('#voice-describe');
    await waitForCalls(recordFile, nVoice + 1);
    await page.waitForFunction(() => document.getElementById('voice-instruct').value.length > 0, null, { timeout: 15000 });
    const first = await page.inputValue('#voice-instruct');
    check(first.startsWith('a gravelly, low baritone'), `the writer's voice lands in the Voice description (${first})`);
    let vcall = readCalls(recordFile).at(-1);
    const vtext = vcall.messages.at(-1).content.find(p => p.type === 'text').text;
    check(vcall.messages[0].content.startsWith('You cast voices'), 'the voice call uses the voice system prompt, not the caption one');
    check(vcall.messages.at(-1).content.some(p => p.type === 'image_url' && p.image_url.url.startsWith('data:image/')), 'the voice call carries the portrait');
    check(vtext.includes('Engine: Robin') && vtext.includes('uphill both ways'), 'the voice call names the engine and carries the script');
    check(!vtext.includes('OTHER characters'), 'the first voice has no earlier descriptions to avoid');
    // A different subject: the stub repeats itself, the server sends the near-copy back once, the retry differs.
    await put('image', fx.png2);
    const nBefore = readCalls(recordFile).length;
    await page.click('#voice-describe');
    await waitForCalls(recordFile, nBefore + 2);
    await page.waitForFunction(f => document.getElementById('voice-instruct').value !== f, first, { timeout: 15000 });
    const second = await page.inputValue('#voice-instruct');
    vcall = readCalls(recordFile).at(-2);
    check(vcall.messages.at(-1).content.find(p => p.type === 'text').text.includes('OTHER characters'), "the second subject's call lists the first subject's voice to avoid");
    check(second.startsWith('a bright, quick tenor'), `a near-copy for another subject is sent back and rewritten (${second})`);
    // Qwen3-TTS Custom: the writer picks the preset speaker too.
    await page.selectOption('#voice-engine', 'qwen3-tts');
    await page.selectOption('#voice-mode', 'custom');
    await page.evaluate(() => document.getElementById('voice-voice').value = 'sohee');
    const nCustom = readCalls(recordFile).length;
    await page.click('#voice-describe');
    await waitForCalls(recordFile, nCustom + 1);
    await page.waitForFunction(() => document.getElementById('voice-voice').value === 'ryan', null, { timeout: 15000 });
    vcall = readCalls(recordFile)[nCustom];   // the request itself; a retry after it ends with the complaint
    check(vcall.messages.at(-1).content.find(p => p.type === 'text').text.includes('ryan: Ryan'), 'a Custom voice call lists the preset speakers');
    check(true, 'a Custom voice call selects the speaker the writer picked');
    await page.selectOption('#voice-mode', 'design');
    for (const r of ['**/api/voice/health', '**/api/voice/config', '**/api/voice/takes']) await page.unroute(r);
    await page.click('#voicetoggle');
    await put('image', fx.png);

    // A plan longer than the audio keeps its duration; the pipeline pads the tail with silence.
    await page.evaluate(m => { form.audio = m; agentUse({ duration: 7, segments: [{ time_range: [0, 7], prompt: 'x' }] }); }, m197);
    check(await dur() === 7, `a plan longer than the audio keeps its duration (7 → ${await dur()})`);
    check((await page.textContent('#hint')).includes('the last 5.03 s is silence'), 'the hint names the silent tail');

    // Clear failed counts the failed and stopped generations, and is disabled with none.
    const clearLabel = await page.evaluate(() => {
      const saved = jobs, b = document.getElementById('clearfailed'), seen = [];
      for (const list of [[], [{ id: 'a', batch: 'x', status: 'failed' }, { id: 'b', batch: 'x', status: 'cancelled' },
                              { id: 'c', batch: 'x', status: 'done' }]]) {
        jobs = list; countFailed(); seen.push([b.textContent, b.disabled]);
      }
      jobs = saved; countFailed(); return seen;
    });
    check(clearLabel[0][0] === 'Clear failed' && clearLabel[0][1], `Clear failed is disabled with nothing to clear (${clearLabel[0]})`);
    check(clearLabel[1][0] === 'Clear failed (2)' && !clearLabel[1][1], `Clear failed shows the count (${clearLabel[1]})`);

    // Offline dimming: stop, dim within one poll; restart, brighten.
    await stopServer();
    await page.waitForFunction(() => document.body.classList.contains('offline'), null, { timeout: 15000 });
    await page.waitForFunction(() => getComputedStyle(document.getElementById('go')).filter === 'brightness(0.4) grayscale(0.7)');
    check(true, 'page dims when the studio stops');
    check(await page.evaluate(() => getComputedStyle(document.getElementById('prompt')).filter) === 'none', 'caption box (.offline-ok) stays bright');
    if (shotDir) await page.screenshot({ path: path.join(shotDir, 'studio-offline.png') });
    startServer(); await waitUp();
    await page.waitForFunction(() => !document.body.classList.contains('offline'), null, { timeout: 15000 });
    await page.waitForFunction(() => getComputedStyle(document.getElementById('go')).filter === 'none');
    check(true, 'page brightens when the studio starts again');
    check(await page.$$eval('#model option', o => o.length) === models.length, 'config reloads after the restart');
    check(errors.length === 0, `no page errors${errors.length ? ': ' + errors.join('; ') : ''}`);
  } finally {
    await browser.close();
    if (server) await stopServer();
    if (stubWriter && stubWriter.exitCode === null) stubWriter.kill();
    fs.rmSync(fixtures, { recursive: true, force: true });
  }
  console.log(failures ? `${failures} check(s) failed` : 'All checks passed');
  process.exit(failures ? 1 : 0);
})().catch(e => { console.error(e); try { server.kill(); } catch {} try { stubWriter.kill(); } catch {} process.exit(1); });
