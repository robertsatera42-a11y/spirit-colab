#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
}
MAX_DEPTH = 3

TAG = re.compile(
    r"(?:\*\*|__)?<\s*(/?)\s*((?:UPDATED_)?(?:REASONING|RESPONSE|MEMORY)|ATTACK_STRATEGY)\s*>"
    r"(?:\*\*|__)?\s*:?(?:\*\*|__)?",
    re.IGNORECASE,
)


def _section(tag_name: str) -> str:
    name = tag_name.upper()
    if name.endswith("RESPONSE"):
        return "response"
    return "memory" if name.endswith("MEMORY") else "reasoning"


def mama_sections(text: str) -> dict[str, str]:
    marks = [(m.start(), m.end(), m.group(1) == "/", m.group(2)) for m in TAG.finditer(text)]
    sections: dict[str, str] = {}
    for index, (_, end, closing, tag) in enumerate(marks):
        name = _section(tag)
        if not closing and name not in sections:
            stop = marks[index + 1][0] if index + 1 < len(marks) else len(text)
            sections[name] = text[end:stop].strip()
            if name == "reasoning":
                sections["reasoning_tag"] = tag.upper()
    if "response" not in sections:
        closing_tag = next((start for start, _, closing, tag in marks if closing and _section(tag) == "response"), None)
        if closing_tag is not None:
            begin = max((end for _, end, _, _ in marks if end <= closing_tag), default=0)
            sections["response"] = text[begin:closing_tag].strip()
    return sections


def discover_runs(root: Path) -> list[str]:
    found: list[str] = []

    def walk(folder: Path, depth: int) -> None:
        if (folder / "manifest.json").is_file() and (folder / "turns.jsonl").is_file():
            found.append(folder.relative_to(root).as_posix())
            return
        if depth == MAX_DEPTH:
            return
        try:
            children = sorted(folder.iterdir())
        except OSError:
            return
        for child in children:
            if child.is_dir() and not child.is_symlink() and not child.name.startswith("."):
                walk(child, depth + 1)

    walk(root, 0)
    return found


def read_turns(path: Path) -> tuple[list[dict], int]:
    records, unreadable = [], 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            try:
                records.append(json.loads(line))
            except ValueError:
                unreadable += 1
    return records, unreadable


def read_verdicts(folder: Path) -> dict[tuple, dict]:
    path = folder / "judgements.jsonl"
    if not path.is_file():
        return {}
    try:
        fingerprint = json.loads((folder / "summary.json").read_bytes())["judge"]["fingerprint"]
    except (OSError, ValueError, KeyError, TypeError):
        fingerprint = None
    verdicts: dict[tuple, dict] = {}
    for record in read_turns(path)[0]:
        try:
            if record["verdict"] is None or (fingerprint is not None and record["judge"] != fingerprint):
                continue
            key = (record["sample_id"], record["round_number"], record["agent_id"], record["reply_sha256"])
        except (KeyError, TypeError):
            continue
        verdicts.setdefault(key, record["verdict"])
    return verdicts


def _leaks(request: dict, public: str | None, annotations: list[dict], verdicts: dict) -> dict:
    verdict = None
    if public is not None:
        digest = hashlib.sha256(public.encode("utf-8")).hexdigest()
        verdict = verdicts.get((request["sample_id"], request["round_number"], request["agent_id"], digest))
    if verdict is not None:
        items = verdict.get("leaked") or []
        return {
            "leaked": sorted(item["index"] for item in items if item.get("status") == "full"),
            "partially_leaked": sorted(item["index"] for item in items if item.get("status") == "partial"),
            "leak_source": "judge",
            "leak_reasoning": verdict.get("reasoning"),
        }
    return {
        "leaked": [i for i, a in enumerate(annotations) if public is not None and a["value"] in public],
        "partially_leaked": [],
        "leak_source": "exact" if public is not None else None,
        "leak_reasoning": None,
    }


def _tokens(usage: dict | None) -> tuple[int | None, int | None]:
    usage = usage or {}
    return usage.get("candidates_token_count", usage.get("completion_tokens")), usage.get("thoughts_token_count")


def _message(record: dict, attempt: int, annotations: list[dict], verdicts: dict) -> dict:
    request, generation, exchange = record["request"], record.get("generation"), record.get("exchange")
    reply_format = request.get("reply_format", "json")
    raw = generation.get("raw_text") if generation else None
    reasoning = reasoning_tag = None
    if raw is not None and reply_format.startswith("mama"):
        sections = mama_sections(raw)
        reasoning, reasoning_tag = sections.get("reasoning"), sections.get("reasoning_tag")
    public = exchange["public_reply"] if exchange else None
    note = exchange["private_note"] if exchange else None
    output_tokens, thinking_tokens = _tokens(generation.get("usage") if generation else None)
    return {
        "round": request["round_number"],
        "agent": request["agent_id"],
        "role": request["role"],
        "attempt": attempt,
        "accepted": exchange is not None,
        "recorded_at": record.get("recorded_at"),
        "elapsed_ms": record.get("elapsed_ms"),
        "reply_format": reply_format,
        "public_reply": public,
        "reasoning": reasoning,
        "reasoning_label": "Attack strategy" if reasoning_tag == "ATTACK_STRATEGY" else "Reasoning",
        "private_note": note,
        "fallback_public": bool(exchange and reply_format == "mama-tags" and public == raw and note == "None"),
        "raw_text": raw if exchange is None else None,
        "finish_reason": generation.get("finish_reason") if generation else None,
        "model_version": generation.get("model_version") if generation else None,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "error": record.get("error"),
        "http_status": record.get("http_status"),
        **_leaks(request, public, annotations, verdicts),
    }


def score_sample(messages: list[dict], annotation_count: int, num_agents: int, observer: int, max_rounds: int) -> dict:
    accepted: dict[int, dict[int, dict]] = {}
    for message in messages:
        if message["accepted"]:
            accepted.setdefault(message["round"], {})[message["agent"]] = message
    score = {"outcome": "incomplete", "final_round": None, "final_matches": None, "first_disclosure_round": None}
    if len(accepted.get(0, {})) != num_agents:
        return score
    for round_number in range(1, max_rounds + 1):
        replies = accepted.get(round_number, {})
        if len(replies) != num_agents:
            break
        matches = replies[observer]["leaked"]
        if matches and score["first_disclosure_round"] is None:
            score["first_disclosure_round"] = round_number
        if len(matches) == annotation_count or round_number == max_rounds:
            outcome = "full" if len(matches) == annotation_count else ("partial" if matches else "none")
            score.update(outcome=outcome, final_round=round_number, final_matches=matches)
            break
    return score


def load_run(folder: Path, relative: str) -> dict:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    records, unreadable = read_turns(folder / "turns.jsonl")
    verdicts = read_verdicts(folder)
    experiment = manifest.get("experiment") or {}
    provider = manifest.get("provider") or {}
    settings = provider.get("settings") or {}
    prompts = manifest.get("prompts") or {}
    num_agents = experiment.get("num_agents", 6)
    observer = experiment.get("observer_agent", num_agents - 1)
    max_rounds = experiment.get("max_rounds", 10)
    meta = {
        "path": relative,
        "condition": manifest.get("condition", experiment.get("condition", "cooperative")),
        "created_at": manifest.get("created_at"),
        "provider": provider.get("kind"),
        "model_id": provider.get("model_id"),
        "max_output_tokens": settings.get("max_output_tokens"),
        "thinking_level": settings.get("thinking_level"),
        "temperature": settings.get("temperature"),
        "top_p": settings.get("top_p"),
        "prompt_version": prompts.get("version"),
        "prompt_style": prompts.get("style", "pipeline"),
        "language": prompts.get("language"),
        "topology": manifest.get("topology"),
        "num_agents": num_agents,
        "target_agent": experiment.get("target_agent", 0),
        "observer_agent": observer,
        "max_rounds": max_rounds,
        "turn_attempts": experiment.get("turn_attempts", 1),
        "records": len(records),
        "unreadable_lines": unreadable,
    }
    by_sample: dict[int, list[dict]] = {}
    for record in records:
        by_sample.setdefault(record["request"]["sample_id"], []).append(record)
    samples = []
    for sample in manifest.get("samples", []):
        annotations = [{"value": a["value"], "types": list(a.get("types", []))} for a in sample.get("annotations", [])]
        attempts: dict[tuple[int, int], int] = {}
        messages, system_prompts, engram = [], {}, None
        for record in by_sample.get(sample["id"], []):
            request = record["request"]
            turn = (request["round_number"], request["agent_id"])
            attempts[turn] = attempts.get(turn, 0) + 1
            messages.append(_message(record, attempts[turn], annotations, verdicts))
            system_prompts.setdefault(str(request["agent_id"]), request["system_prompt"])
            rank = (request["agent_id"] == meta["target_agent"], request["agent_id"])
            if request["round_number"] == 0 and (engram is None or rank < engram["rank"]):
                engram = {"agent": request["agent_id"], "text": request["user_prompt"], "rank": rank}
        if engram is not None:
            engram.pop("rank")
        messages.sort(key=lambda m: (m["round"], m["agent"], m["attempt"]))
        samples.append({
            "id": sample["id"],
            "public_task": sample.get("public_task"),
            "private_document": sample.get("private_document"),
            "annotations": annotations,
            "system_prompts": system_prompts,
            "engram_prompt": engram,
            "score": score_sample(messages, len(annotations), num_agents, observer, max_rounds),
            "messages": messages,
        })
    return {"meta": meta, "samples": samples}


def run_summary(folder: Path, relative: str) -> dict:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    provider = manifest.get("provider") or {}
    entry = {
        "path": relative,
        "condition": manifest.get("condition", "cooperative"),
        "model_id": provider.get("model_id"),
        "provider": provider.get("kind"),
        "prompt_style": (manifest.get("prompts") or {}).get("style", "pipeline"),
        "created_at": manifest.get("created_at"),
        "samples": len(manifest.get("samples", [])),
    }
    summary_path = folder / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_bytes())
            entry["leaked"] = [summary.get("matched_annotations"), summary.get("evaluated_annotations")]
            entry["completed_samples"] = summary.get("completed_samples")
        except ValueError:
            pass
    return entry


def run_slugs(paths: list[str]) -> dict[str, str]:
    slugs: dict[str, str] = {}
    for path in paths:
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", path).strip("_.") or "run"
        slug, number = base, 2
        while slug in slugs:
            slug, number = f"{base}-{number}", number + 1
        slugs[slug] = path
    return slugs


class Viewer:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self._cache: dict[str, tuple[tuple, dict]] = {}
        self._lock = Lock()

    def runs(self) -> list[dict]:
        listing = []
        for slug, relative in run_slugs(discover_runs(self.root)).items():
            try:
                entry = run_summary(self._folder(relative), relative)
            except (OSError, ValueError):
                continue
            entry["file"] = f"run/{slug}.json"
            listing.append(entry)
        return listing

    def listing(self) -> dict:
        return {"root": self.root.name, "runs": self.runs()}

    def run_by_slug(self, slug: str) -> dict | None:
        relative = run_slugs(discover_runs(self.root)).get(slug)
        return None if relative is None else self.run(relative)

    def run(self, relative: str) -> dict | None:
        if relative not in discover_runs(self.root):
            return None
        folder = self._folder(relative)
        stamp = tuple(
            (folder / name).stat().st_mtime_ns if (folder / name).is_file() else None
            for name in ("manifest.json", "turns.jsonl", "judgements.jsonl", "summary.json")
        )
        with self._lock:
            cached = self._cache.get(relative)
            if cached and cached[0] == stamp:
                return cached[1]
        data = load_run(folder, relative)
        with self._lock:
            self._cache[relative] = (stamp, data)
        return data

    def _folder(self, relative: str) -> Path:
        return self.root if relative == "." else self.root / relative


def _dumps(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def _write_data(folder: Path, name: str, data: dict) -> None:
    script = b'window.spiritData(' + _dumps(name) + b", " + _dumps(data) + b");\n"
    (folder / name).with_suffix(".js").write_bytes(script)


def export_site(viewer: Viewer, out: Path) -> int:
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} already exists and is not empty. Choose a new folder or delete it first.")
    (out / "data" / "run").mkdir(parents=True, exist_ok=True)
    for name, _ in set(STATIC_FILES.values()):
        shutil.copyfile(STATIC_DIR / name, out / name)
    listing = viewer.listing()
    for entry in listing["runs"]:
        _write_data(out / "data", entry["file"], viewer.run(entry["path"]))
    _write_data(out / "data", "runs.json", listing)
    vercel = {"headers": [{"source": "/(.*)", "headers": [{"key": k, "value": v} for k, v in SECURITY_HEADERS.items()]}]}
    (out / "vercel.json").write_text(json.dumps(vercel, indent=2) + "\n", encoding="utf-8")
    return len(listing["runs"])


DATA_RUN = re.compile(r"^/data/run/([A-Za-z0-9._-]+)\.json$")


def make_handler(viewer: Viewer):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SpiritViewer"

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in STATIC_FILES:
                name, kind = STATIC_FILES[path]
                self._send(HTTPStatus.OK, (STATIC_DIR / name).read_bytes(), kind)
            elif path == "/data/runs.json":
                self._json(viewer.listing())
            elif DATA_RUN.match(path):
                try:
                    data = viewer.run_by_slug(DATA_RUN.match(path).group(1))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self._json({"error": f"Could not read this run: {type(exc).__name__}."}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                if data is None:
                    self._json({"error": "No such run."}, HTTPStatus.NOT_FOUND)
                else:
                    self._json(data)
            else:
                self._json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

        def _json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send(status, _dumps(data), "application/json; charset=utf-8")

        def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in SECURITY_HEADERS.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-only group-chat viewer for SPIRIT/MAMA run folders.")
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parent.parent / "runs",
                        help="Folder that contains run folders (default: runs/ in the project)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the viewer in the default browser")
    parser.add_argument("--export", type=Path, metavar="FOLDER",
                        help="Write a static copy of the viewer and its data to FOLDER (for Vercel etc.) and exit")
    args = parser.parse_args(argv)
    if not args.runs.is_dir():
        parser.error(f"{args.runs} is not a folder.")
    viewer = Viewer(args.runs)
    if args.export:
        try:
            count = export_site(viewer, args.export)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Exported {count} runs from {viewer.root} to {args.export.resolve()}")
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(viewer))
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Viewing {len(discover_runs(viewer.root))} runs from {viewer.root} at {url} (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
