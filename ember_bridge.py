#!/usr/bin/env python3
r"""
Optional Local CUDA Ember v4 Bridge for ai-studio-turbo.
Keeps Neuronlab's real RTX GPU Ember v4 encoder (ember_v4_contrastive_d2560_g8.nemb2,
~222 MiB VRAM) resident in a persistent neuronlab_cli.exe subprocess and exposes a
zero-dependency CORS HTTP API on http://127.0.0.1:8787.

Usage (PowerShell):
    python .\ai-studio-turbo\ember_bridge.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


PROMPT_MARKER = "neuronlab> "
HIT_RE = re.compile(
    r"#\d+\s+\[score=([+-]?\d+(?:\.\d+)?)\s+\|\s+direct=([+-]?\d+(?:\.\d+)?)\s+\|\s+pred=([+-]?\d+(?:\.\d+)?)\s+\|\s+page=(\d+)\s+\|\s+([^\]]+)\]"
)


class NeuronlabEmberDaemon:
    def __init__(self, neuronlab_dir: Path, encoder_rel: str, use_cpu: bool = False) -> None:
        self.neuronlab_dir = neuronlab_dir
        self.cli_exe = neuronlab_dir / "bin" / "neuronlab_cli.exe"
        self.encoder_rel = encoder_rel
        self.use_cpu = use_cpu
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.device_label = "Local CUDA Ember v4 (D=2560)"
        self.session_id: str | None = None
        self.ingested_turns: int = 0
        self.start()

    def start(self) -> None:
        if not self.cli_exe.exists():
            raise FileNotFoundError(f"neuronlab_cli.exe not found at {self.cli_exe}")
        self.proc = subprocess.Popen(
            [str(self.cli_exe)],
            cwd=str(self.neuronlab_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._read_until_prompt()
        cpu_flag = " --cpu" if self.use_cpu else ""
        init_out = self._run_cmd(f'ember-mem-init "{self.encoder_rel}" --no-pred{cpu_flag}')
        for line in init_out.splitlines():
            if "Encoder:" in line:
                self.device_label = line.split("Encoder:", 1)[1].strip()
                break
        print(f"[ember-bridge] Initialized: {self.device_label}", flush=True)

    def _read_until_prompt(self) -> str:
        assert self.proc and self.proc.stdout
        buf: list[str] = []
        while True:
            ch = self.proc.stdout.read(1)
            if ch == "":
                break
            buf.append(ch)
            if len(buf) >= len(PROMPT_MARKER) and "".join(buf[-len(PROMPT_MARKER):]) == PROMPT_MARKER:
                return "".join(buf[:-len(PROMPT_MARKER)])
        return "".join(buf)

    def _run_cmd(self, cmd: str) -> str:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        return self._read_until_prompt()

    def query_session(
        self,
        session_id: str,
        turns: list[dict[str, Any]],
        query_text: str,
        top_k: int = 4,
        expand_neighbors: int = 2,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self.lock:
            if session_id != self.session_id or len(turns) < self.ingested_turns:
                self._run_cmd("ember-mem-clear")
                self.session_id = session_id
                self.ingested_turns = 0

            # Incrementally ingest only new turns into CUDA Ember v4 memory
            for idx in range(self.ingested_turns, len(turns)):
                turn = turns[idx]
                text = str(turn.get("text", "")).strip()
                if not text:
                    continue
                role = str(turn.get("role", "user"))
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".txt", encoding="utf-8", delete=False
                ) as tf:
                    tf.write(f"[Turn {idx + 1} | {role}]\n{text}\n")
                    tmp_path = tf.name
                try:
                    self._run_cmd(f'ember-mem-ingest "{tmp_path}" --tag turn_{idx}')
                finally:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
            self.ingested_turns = len(turns)

            safe_q = re.sub(r"[\r\n\"`]+", " ", query_text).strip()[:400]
            if not safe_q:
                return {"device": self.device_label, "hits": [], "query_ms": 0.0}

            raw = self._run_cmd(f"ember-mem-query --topk {max(1, min(12, top_k))} {safe_q}")

        hits = []
        seen_turns: set[int] = set()
        for line in raw.splitlines():
            m = HIT_RE.search(line)
            if not m:
                continue
            score = float(m.group(1))
            direct = float(m.group(2))
            page_id = int(m.group(4))
            source = m.group(5).strip()
            tm = re.search(r"turn_(\d+)", source)
            turn_idx = int(tm.group(1)) if tm else 0
            if turn_idx in seen_turns or turn_idx >= len(turns):
                continue
            seen_turns.add(turn_idx)

            lo = max(0, turn_idx - max(0, expand_neighbors // 2))
            hi = min(len(turns) - 1, turn_idx + max(0, expand_neighbors // 2))
            snippet_parts = [
                f"[Turn {i + 1} ({turns[i].get('role', 'user')})]: {turns[i].get('text', '')}"
                for i in range(lo, hi + 1)
            ]
            hits.append(
                {
                    "pageIdx": page_id,
                    "turnIndex": turn_idx,
                    "role": turns[turn_idx].get("role", "user"),
                    "score": score,
                    "semCos": direct,
                    "lexNorm": 0.0,
                    "density": 0.0,
                    "text": "\n\n".join(snippet_parts),
                }
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "device": self.device_label,
            "hits": hits,
            "query_ms": round(elapsed_ms, 2),
        }


def make_handler(daemon: NeuronlabEmberDaemon):
    class Handler(BaseHTTPRequestHandler):
        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("", "/health"):
                payload = json.dumps(
                    {
                        "status": "ok",
                        "device": daemon.device_label,
                        "ingested_turns": daemon.ingested_turns,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self._send_cors()
            self.end_headers()

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/api/ember/query":
                self.send_response(404)
                self._send_cors()
                self.end_headers()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                res = daemon.query_session(
                    session_id=str(body.get("session_id", "default")),
                    turns=list(body.get("turns", [])),
                    query_text=str(body.get("query", "")),
                    top_k=int(body.get("top_k", 4)),
                    expand_neighbors=int(body.get("expand_neighbors", 2)),
                )
                payload = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                payload = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self._send_cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[ember-bridge] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main() -> None:
    default_neuronlab = Path(__file__).resolve().parent.parent / "Neuronlab"
    ap = argparse.ArgumentParser(description="Local CUDA Ember v4 HTTP Bridge for ai-studio-turbo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--neuronlab", type=Path, default=default_neuronlab)
    ap.add_argument("--encoder", default="data/concepts/ember_v4_contrastive_d2560_g8.nemb2")
    ap.add_argument("--cpu", action="store_true", help="Force CPU mode instead of CUDA GPU")
    args = ap.parse_args()

    daemon = NeuronlabEmberDaemon(args.neuronlab, args.encoder, use_cpu=args.cpu)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(daemon))
    print(f"[ember-bridge] Listening on http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ember-bridge] Shutting down.", flush=True)
    finally:
        server.server_close()
        if daemon.proc:
            daemon.proc.terminate()


if __name__ == "__main__":
    main()
