#!/usr/bin/env python3
"""A stand-in prompt writer for tools/ui_check.js, so the whole caption-writing loop is
checked without a GPU. Answers /health, /v1/models and /v1/chat/completions with a canned
two-segment plan (or a canned voice description for the voice duty), and appends every chat request to the JSONL file given as argv[1] so the
check can assert on the system message and the image parts.

    python stub_writer.py RECORD.jsonl PORT
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RECORD, PORT = sys.argv[1], int(sys.argv[2])

SEG1 = ("# Multimodal Input Description\nNone\n\n# Visual Style\nPhotorealistic livestream look.\n\n"
        "# Static Description\n<Subject1> a young woman seated at a vanity. <Scene1> a warm room.\n\n"
        "# Retention Analysis\nNone\n\n# Shot Overview\nA single static shot of <Subject1>.\n\n"
        "# Dynamic Description\nAt 0.0-4.0 seconds, she lifts her chin and waves slowly, mouth relaxed.\n\n"
        "# Frame Overlays\nThe frame is clean.")
SEG2 = ("# Multimodal Input Description\n<Image1>: a green denim jacket worn open.\n\n"
        "# Visual Style\nPhotorealistic livestream look.\n\n"
        "# Static Description\n<Subject1> the woman, now wearing <Image1>. <Scene1> the room.\n\n"
        "# Retention Analysis\n<Subject1>: <Image1> fully_preserved — the jacket she now wears.\n\n"
        "# Shot Overview\nA single static shot of <Subject1>.\n\n"
        "# Dynamic Description\nAt 0.0-3.0 seconds, the jacket replaces her cardigan; she adjusts the collar.\n\n"
        "# Frame Overlays\nThe frame is clean.")

PLAN = {"duration": 7.0,
        "segments": [{"time_range": [0.0, 4.0], "prompt": SEG1},
                      {"time_range": [4.0, 7.0], "prompt": SEG2}],
        "reference_changes": [{"start": 4.5, "image": 1}],
        "notes": "A stub writer for the browser check; no model is involved."}


# The voice duty: the same first answer every time, so a second portrait trips the server's
# near-copy check; the retry (its last turn is the complaint) gets a different voice.
VOICE_FIRST = "a gravelly, low baritone voice, slow and deliberate, with a weathered rasp and a dry edge"
VOICE_RETRY = "a bright, quick tenor voice, light and nasal, with eager clipped phrasing and rising energy"


def voice(body):
    last = body["messages"][-1]
    retry = last.get("role") == "user" and isinstance(last.get("content"), str)
    return {"observations": "A stub writer for the browser check; no model looked at the image.",
            "description": VOICE_RETRY if retry else VOICE_FIRST, "speaker": "ryan"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._json({"status": "ok"})
        if self.path == "/v1/models":
            return self._json({"data": [{"id": "fixture-writer"}]})
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._json({"error": "not found"}, 404)
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        with open(RECORD, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(body) + "\n")
        system = next((m.get("content") for m in body.get("messages", []) if m.get("role") == "system"), "")
        if str(system).startswith("You cast voices"):
            return self._json({"choices": [{"message": {"role": "assistant", "content": json.dumps(voice(body))}}]})
        self._json({"choices": [{"message": {"role": "assistant", "content": json.dumps(PLAN)}}]})


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()