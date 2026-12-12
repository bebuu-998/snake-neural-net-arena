from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from arena_engine import ArenaManager

ROOT = Path(__file__).resolve().parent


class ArenaServerController:
    def __init__(self) -> None:
        self.manager = ArenaManager()
        self.lock = threading.Lock()
        self.clients: Set[WebSocket] = set()

        self.running: bool = False
        self.speed: int = 12
        self.busy: bool = False
        self.busy_phase: str = ""
        self.busy_label: str = ""
        self.busy_done: int = 0
        self.busy_total: int = 0
        self._last_versions: Dict[str, int] = {"annie": -1, "codex": -1}

    def controls_payload(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "speed": self.speed,
            "busy": self.busy,
            "busy_phase": self.busy_phase,
            "busy_label": self.busy_label,
            "busy_done": self.busy_done,
            "busy_total": self.busy_total,
        }

    def build_state(self, force_weights: bool = False) -> Dict[str, Any]:
        with self.lock:
            changed = force_weights or any(
                self.manager.agents[k].weights_version != self._last_versions[k]
                for k in ("annie", "codex")
            )
            snap = self.manager.get_snapshot(include_weights=changed)
            if changed:
                for k in ("annie", "codex"):
                    self._last_versions[k] = self.manager.agents[k].weights_version
            snap["controls"] = self.controls_payload()
            return snap

    async def broadcast(self, msg: Dict[str, Any]) -> None:
        if not self.clients:
            return
        text = json.dumps(msg, separators=(",", ":"))
        dead: Set[WebSocket] = set()
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.add(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def loop(self) -> None:
        round_end_pause_until = 0.0
        while True:
            if not self.clients or not self.running or self.busy:
                await asyncio.sleep(0.05)
                continue

            now = time.perf_counter()
            if now < round_end_pause_until:
                await asyncio.sleep(0.05)
                continue

            delay = 1.0 / max(1, self.speed)
            t0 = time.perf_counter()

            def _step() -> tuple[Dict[str, Any], bool]:
                with self.lock:
                    info = self.manager.step_match()
                    snap = self.manager.get_snapshot(include_weights=False)
                    snap["controls"] = self.controls_payload()
                    return snap, bool(info.get("all_done", False))

            snap, all_done = await asyncio.to_thread(_step)
            await self.broadcast(snap)

            if all_done:
                round_end_pause_until = time.perf_counter() + 3.2
                continue

            elapsed = time.perf_counter() - t0
            await asyncio.sleep(max(0.008, delay - elapsed))

    async def run_training(self, games: int) -> None:
        if self.busy:
            return
        with self.lock:
            keys = [k for k in ("annie", "codex") if self.manager.selected.get(k, False)]
        if not keys:
            return

        self.running = False
        self.busy = True
        self.busy_phase = "train"
        self.busy_label = f"Training {games} games..."
        self.busy_done = 0
        self.busy_total = games * len(keys)
        loop = asyncio.get_running_loop()

        await self.broadcast({"type": "progress", "controls": self.controls_payload()})

        def _cb(label: str, done: int, total: int) -> None:
            self.busy_label = f"Training {label}..."
            self.busy_done = done
            self.busy_total = total
            asyncio.run_coroutine_threadsafe(
                self.broadcast({"type": "progress", "controls": self.controls_payload()}),
                loop,
            )

        def _work() -> None:
            with self.lock:
                self.manager.train_selected(keys, games, progress_cb=_cb)

        try:
            await asyncio.to_thread(_work)
        finally:
            self.busy = False
            self.busy_phase = ""
            self.busy_label = ""
            await self.broadcast(self.build_state(force_weights=True))

    async def run_benchmark(self, eval_games: int) -> None:
        if self.busy:
            return
        self.running = False
        self.busy = True
        self.busy_phase = "benchmark"
        self.busy_label = f"Benchmarking ({eval_games} fixed-seed games each)..."
        self.busy_done = 0
        self.busy_total = eval_games * 2
        loop = asyncio.get_running_loop()

        await self.broadcast({"type": "progress", "controls": self.controls_payload()})

        def _cb(done: int, total: int) -> None:
            self.busy_done = done
            self.busy_total = total
            asyncio.run_coroutine_threadsafe(
                self.broadcast({"type": "progress", "controls": self.controls_payload()}),
                loop,
            )

        def _work() -> None:
            with self.lock:
                self.manager.run_benchmark(eval_games=eval_games, progress_cb=_cb)

        try:
            await asyncio.to_thread(_work)
        finally:
            self.busy = False
            self.busy_phase = ""
            self.busy_label = ""
            await self.broadcast(self.build_state(force_weights=False))

    async def handle_cmd(self, data: Dict[str, Any]) -> None:
        cmd = data.get("cmd")
        if cmd == "set_selected":
            key = str(data.get("id", ""))
            val = bool(data.get("value", True))
            with self.lock:
                if key in self.manager.selected:
                    self.manager.selected[key] = val
            await self.broadcast(self.build_state(force_weights=False))
        elif cmd == "train":
            games = max(1, min(2000, int(data.get("games", 500))))
            asyncio.create_task(self.run_training(games))
        elif cmd == "start":
            if self.busy:
                return
            with self.lock:
                active = [k for k in ("annie", "codex") if self.manager.selected.get(k, False)]
                if active and all(self.manager.boards[k].done for k in active):
                    self.manager.start_new_round(increment=True)
                elif active and all(self.manager.boards[k].steps == 0 for k in active):
                    self.manager.match_start_ts = time.perf_counter()
            self.running = True
            await self.broadcast(self.build_state(force_weights=False))
        elif cmd == "pause":
            self.running = False
            await self.broadcast(self.build_state(force_weights=False))
        elif cmd == "toggle":
            if self.busy:
                return
            self.running = not self.running
            if self.running:
                with self.lock:
                    active = [k for k in ("annie", "codex") if self.manager.selected.get(k, False)]
                    if active and all(self.manager.boards[k].done for k in active):
                        self.manager.start_new_round(increment=True)
                    elif active and all(self.manager.boards[k].steps == 0 for k in active):
                        self.manager.match_start_ts = time.perf_counter()
            await self.broadcast(self.build_state(force_weights=False))
        elif cmd == "next_round":
            if self.busy:
                return
            with self.lock:
                self.manager.start_new_round(increment=True)
            await self.broadcast(self.build_state(force_weights=False))
        elif cmd == "set_speed":
            self.speed = max(2, min(60, int(data.get("value", 12))))
            await self.broadcast(self.build_state(force_weights=False))
        elif cmd == "benchmark":
            games = max(10, min(200, int(data.get("games", 50))))
            asyncio.create_task(self.run_benchmark(games))
        elif cmd == "reset":
            if self.busy:
                return
            self.running = False
            with self.lock:
                keys = [k for k in ("annie", "codex") if self.manager.selected.get(k, False)]
                if not keys:
                    keys = ["annie", "codex"]
                self.manager.reset_models(keys)
            await self.broadcast(self.build_state(force_weights=True))


ctrl = ArenaServerController()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(ctrl.loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Snake Arena — Neon 4 vs Astra 6.3", lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(ROOT / "arena.html"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "annie_games": ctrl.manager.agents["annie"].games_trained,
        "codex_games": ctrl.manager.agents["codex"].games_trained,
    }


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    ctrl.clients.add(ws)
    try:
        await ws.send_text(json.dumps(ctrl.build_state(force_weights=True), separators=(",", ":")))
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            await ctrl.handle_cmd(data)
    except (WebSocketDisconnect, RuntimeError, Exception):
        pass
    finally:
        ctrl.clients.discard(ws)


def find_free_port(preferred: int = 8910) -> int:
    for candidate in [preferred, preferred + 1, preferred + 2, 0]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", candidate))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return preferred


if __name__ == "__main__":
    preferred = int(os.environ.get("PORT", "8910"))
    port = find_free_port(preferred)
    url = f"http://127.0.0.1:{port}"
    print(f"Snake Arena (Neon 4 vs Astra 6.3) running at {url}", flush=True)
    if os.environ.get("NO_BROWSER", "0") != "1":
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
