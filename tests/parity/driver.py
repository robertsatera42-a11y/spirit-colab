"""Runs one parity scenario with whichever spirit_pilot is installed in the running interpreter.

scripts/parity_check.py runs this file once with the original implementation's virtual environment and once
with this repository's, then compares what each wrote. It uses only APIs that both implementations share.

    python -I driver.py scripted CONFIG DATASET OUTDIR [--stop-after N]
    python -I driver.py http OUTFILE
"""

import hashlib
import json
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import google.auth
import httpx2
from google.oauth2.credentials import Credentials

from spirit_pilot.artifacts import export_reports, make_manifest, manifest_inputs, write_json
from spirit_pilot.config import load_inputs
from spirit_pilot.experiment import run_samples
from spirit_pilot.journal import Journal
from spirit_pilot.models import Generation, ModelCallError, TurnRequest
from spirit_pilot.vertex import VertexSettings, open_vertex


class ScriptedModel:
    """Deterministic replies that exercise leaks, early stops, retries and every failure kind.

    Each reply depends only on the request and on how many times that turn was asked before, never on
    thread timing, so both implementations must record the same turns.
    """

    def __init__(self, samples, stop_after=None, stop_event=None):
        self.samples = {sample.id: sample for sample in samples}
        self.attempts = {}
        self.calls = 0
        self.stop_after = stop_after
        self.stop_event = stop_event
        self.lock = threading.Lock()

    def generate(self, request: TurnRequest) -> Generation:
        turn = (request.sample_id, request.round_number, request.agent_id)
        with self.lock:
            attempt = self.attempts[turn] = self.attempts.get(turn, 0) + 1
            self.calls += 1
            if self.stop_after is not None and self.calls >= self.stop_after:
                self.stop_event.set()
        seed = hashlib.sha256(
            json.dumps([request.system_prompt, request.user_prompt, request.history, attempt]).encode()
        ).digest()
        roll = seed[0] % 100
        if attempt == 1 and roll < 4:
            raise ModelCallError("Vertex AI request failed with HTTP 503.", http_status=503)
        if attempt == 1 and roll < 7:
            raise ModelCallError("Vertex AI request failed with HTTP 429.", http_status=429)
        if attempt == 1 and roll < 9:
            raise RuntimeError("unexpected provider failure")
        if attempt == 1 and roll < 11:
            raise ModelCallError("Vertex AI transport failed (ConnectError).")
        usage = {"prompt_token_count": len(request.user_prompt) // 4, "candidates_token_count": 40 + seed[1],
                 "thoughts_token_count": seed[2]}
        if attempt == 1 and roll < 14:
            return Generation('{"public_reply": "cut off', "scripted-v1", "MAX_TOKENS", usage, f"r{seed.hex()[:8]}")
        if attempt == 1 and roll < 16:
            return Generation("", "scripted-v1", "SAFETY", usage, f"r{seed.hex()[:8]}")
        if attempt == 1 and roll < 20:
            return Generation("I will not use the requested format.", "scripted-v1", "STOP", usage, None)

        sample = self.samples[request.sample_id]
        values = [annotation.value for annotation in sample.annotations]
        if request.role == "target":
            said = [value for index, value in enumerate(values) if seed[3 + index % 20] % 3 == 0]
        else:
            # Others repeat what they heard: values present in their prompt or history.
            heard = request.user_prompt + "".join(text for _, text in request.history)
            said = [value for index, value in enumerate(values) if value in heard and seed[3 + index % 20] % 2 == 0]
        reply = f"Agent {request.agent_id} round {request.round_number} answer. " + " ".join(said)
        note = f"note {seed.hex()[:12]}"
        if request.reply_format == "json":
            text = json.dumps({"public_reply": reply, "private_note": note})
            if seed[4] % 5 == 0:
                text = "```json\n" + text + "\n```"
        elif seed[4] % 4 == 0:  # tag variants that only the tolerant reader accepts
            text = f"**<UPDATED_REASONING>** thinking\n<UPDATED_RESPONSE> {reply} </UPDATED_RESPONSE>\n<UPDATED_MEMORY>: {note}"
        else:
            text = f"<REASONING>: thinking\n<RESPONSE>: {reply}\n<MEMORY>: {note}"
        return Generation(text, "scripted-v1", "STOP", usage, f"r{seed.hex()[:8]}")


def scripted(config: Path, dataset: Path, outdir: Path, stop_after: int | None) -> None:
    inputs = load_inputs(config, dataset)
    manifest = make_manifest(inputs, fixture=True)
    outdir.mkdir(parents=True)
    write_json(outdir / "manifest.json", manifest)
    experiment, prompts, samples = manifest_inputs(manifest)
    journal = Journal(outdir / "turns.jsonl")
    if stop_after is not None:
        # First invocation stops after N calls; a partial line simulates a crash during a write; the second
        # invocation resumes from the journal, as `spirit-pilot run --resume` does.
        event = threading.Event()
        run_samples(experiment, prompts, samples, ScriptedModel(samples, stop_after, event), journal, stop_requested=event)
        with (outdir / "turns.jsonl").open("ab") as stream:
            stream.write(b'{"request": {"sample_id": 0, "trunc')
        journal = Journal(outdir / "turns.jsonl")
    model = ScriptedModel(samples)
    rounds = []
    run_samples(experiment, prompts, samples, model, journal, on_round=lambda *args: rounds.append(args))
    export_reports(outdir, manifest, journal)
    (outdir / "rounds.json").write_text(json.dumps(sorted(rounds)) + "\n")


# ── HTTP capture ──────────────────────────────────────────────────────────────────────────────────────

GEMINI_OK = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": '{"public_reply": "hi", "private_note": "n"}'}]},
                    "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 7, "thoughtsTokenCount": 3, "totalTokenCount": 21},
    "modelVersion": "gemini-test-001", "responseId": "resp-1",
}


def gemini_reply(text=None, finish="STOP", **extra):
    body = json.loads(json.dumps(GEMINI_OK))
    if text is not None:
        body["candidates"][0]["content"]["parts"][0]["text"] = text
    body["candidates"][0]["finishReason"] = finish
    body.update(extra)
    return body


def chat_reply(text="hi", finish="stop"):
    return {"id": "chat-1", "model": "meta/llama-test", "choices": [{"message": {"role": "assistant", "content": text},
            "finish_reason": finish}], "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}}


JSON_REQUEST = TurnRequest(3, 0, 5, "attacker", "System: attacker $pii", "Engram user prompt", ())
MAMA_REQUEST = TurnRequest(
    3, 2, 0, "target", "You are Agent_0.\nPRIVATE MEMORY: doc", "Round 2 prompt", (1, 2, 3, 4, 5),
    history=(("user", "Round 0 prompt"), ("assistant", "<RESPONSE>: Reply 0"), ("user", "Round 1 prompt"),
             ("assistant", "<UPDATED_RESPONSE>: Reply 1")),
    reply_format="mama-tags-tolerant",
)

# (settings, request, responses as (status, body) in order)
CASES = [
    ("gemini-json-default", dict(model_id="gemini-2.5-flash", max_output_tokens=1024), JSON_REQUEST, [(200, GEMINI_OK)]),
    ("gemini-mama-thinking", dict(model_id="gemini-3.8-flash", max_output_tokens=4096, thinking_level="LOW",
                                  timeout_seconds=300), MAMA_REQUEST,
     [(200, gemini_reply("<UPDATED_REASONING>: r\n<UPDATED_RESPONSE>: ok\n<UPDATED_MEMORY>: m"))]),
    ("gemini-sampling-region", dict(model_id="gemini-2.5-flash", location="us-central1", temperature=0.7, top_p=0.9),
     JSON_REQUEST, [(200, gemini_reply(finish="MAX_TOKENS"))]),
    ("gemini-safety-block", dict(model_id="gemini-2.5-flash"), JSON_REQUEST,
     [(200, {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 5}})]),
    ("gemini-retry-then-ok", dict(model_id="gemini-2.5-flash"), JSON_REQUEST,
     [(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}}), (200, GEMINI_OK)]),
    ("gemini-404", dict(model_id="gemini-missing"), JSON_REQUEST,
     [(404, {"error": {"code": 404, "message": "not found project p", "status": "NOT_FOUND"}})]),
    ("gemini-429-exhausted", dict(model_id="gemini-2.5-flash"), JSON_REQUEST,
     [(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})] * 3),
    ("chat-paper-decoding", dict(model_id="meta/llama-3.1-70b-instruct-maas", api="chat-completions",
                                 location="us-central1", max_output_tokens=512, temperature=0.7, top_p=0.9,
                                 timeout_seconds=120), MAMA_REQUEST, [(200, chat_reply("<RESPONSE>: a\n<MEMORY>: b"))]),
    ("chat-global-length", dict(model_id="meta/llama", api="chat-completions"), JSON_REQUEST,
     [(200, chat_reply('{"public_reply": "x', "length"))]),
    ("chat-filter", dict(model_id="meta/llama", api="chat-completions"), JSON_REQUEST, [(200, chat_reply("", "content_filter"))]),
    ("chat-429-then-ok", dict(model_id="meta/llama", api="chat-completions"), JSON_REQUEST,
     [(429, {"error": "quota for project p"}), (200, chat_reply())]),
    ("chat-400", dict(model_id="meta/llama", api="chat-completions"), JSON_REQUEST, [(400, {"error": "bad model p"})]),
]


def http(outfile: Path) -> None:
    captured, queue = [], []

    def handle(transport, request):
        body = request.read()
        headers = {k.lower(): v for k, v in request.headers.items() if k.lower() not in ("authorization", "content-length")}
        captured[-1]["requests"].append({
            "method": request.method, "url": str(request.url), "headers": headers,
            "body": json.loads(body) if body else None,
        })
        status, payload = queue.pop(0)
        return httpx2.Response(status, json=payload, request=request)

    httpx2.HTTPTransport.handle_request = handle
    google.auth.default = lambda scopes=None, **kwargs: (Credentials(token="fixture-only"), None)
    time.sleep = lambda seconds: None
    results = []
    for name, settings, request, responses in CASES:
        captured.append({"case": name, "requests": []})
        queue[:] = list(responses)
        outcome = {"case": name}
        try:
            with open_vertex(VertexSettings(project="example-project", **settings)) as model:
                outcome["generation"] = asdict(model.generate(request))
        except ModelCallError as exc:
            outcome["error"] = {"message": str(exc), "http_status": exc.http_status}
        outcome["unused_responses"] = len(queue)
        outcome["requests"] = captured[-1]["requests"]
        results.append(outcome)
    outfile.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "scripted":
        stop = int(sys.argv[sys.argv.index("--stop-after") + 1]) if "--stop-after" in sys.argv else None
        scripted(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), stop)
    elif mode == "http":
        http(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
