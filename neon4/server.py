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
from fastapi.staticfiles import StaticFiles

from snake_nn import SnakeAgent

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


class SimulationController:
    def __init__(self) -> None:
        self.agent = SnakeAgent(grid_size=16, lr=0.0015, gamma=0.92)
        self.lock = threading.Lock()
        self.clients: Set[WebSocket] = set()

        self.running: bool = True
        self.train_enabled: bool = True
        self.speed: int = 12
        self.burst_in_progress: bool = False
        self.burst_done: int = 0
        self.burst_total: int = 0
        self._last_weights_sent_version: int = -1

    def control_state(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "train_enabled": self.train_enabled,
            "speed": self.speed,
            "burst_in_progress": self.burst_in_progress,
            "burst_done": self.burst_done,
            "burst_total": self.burst_total,
        }

    def build_message(self, include_weights: bool = False) -> Dict[str, Any]:
        with self.lock:
            snap = self.agent.get_snapshot(include_weights=include_weights)
            snap["controls"] = self.control_state()
            if include_weights:
                self._last_weights_sent_version = self.agent.weights_version
            return snap

    async def broadcast(self, message: Dict[str, Any]) -> None:
        if not self.clients:
            return
        payload = json.dumps(message, separators=(",", ":"))
        dead: Set[WebSocket] = set()
        for ws in list(self.clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.add(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def sim_loop(self) -> None:
        last_weight_push = 0.0
        while True:
            if not self.clients or not self.running or self.burst_in_progress:
                await asyncio.sleep(0.05)
                continue

            spd = self.speed
            if spd <= 30:
                delay = 1.0 / max(1, spd)
                steps_per_tick = 1
            elif spd <= 80:
                delay = 1.0 / 30.0
                steps_per_tick = max(1, round(spd / 30.0))
            else:
                delay = 0.04
                steps_per_tick = max(4, round(spd / 25.0))

            t0 = time.perf_counter()

            def _run_steps() -> Dict[str, Any]:
                with self.lock:
                    for idx in range(steps_per_tick):
                        record = idx == steps_per_tick - 1
                        self.agent.step_once(train_enabled=self.train_enabled, record_telemetry=record)
                    now = time.perf_counter()
                    need_weights = (
                        self.agent.weights_version != self._last_weights_sent_version
                        and (now - last_weight_push > 0.25 or spd <= 15)
                    )
                    snap = self.agent.get_snapshot(include_weights=need_weights)
                    snap["controls"] = self.control_state()
                    if need_weights:
                        self._last_weights_sent_version = self.agent.weights_version
                    return snap

            snap = await asyncio.to_thread(_run_steps)
            if "weights" in snap:
                last_weight_push = time.perf_counter()

            await self.broadcast(snap)
            elapsed = time.perf_counter() - t0
            sleep_for = max(0.005, delay - elapsed)
            await asyncio.sleep(sleep_for)

    async def run_burst(self, games: int) -> None:
        if self.burst_in_progress:
            return
        self.burst_in_progress = True
        self.burst_done = 0
        self.burst_total = games
        loop = asyncio.get_running_loop()

        await self.broadcast({"type": "burst_status", "controls": self.control_state()})

        def _progress(done: int, total: int) -> None:
            self.burst_done = done
            self.burst_total = total
            msg = {
                "type": "burst_status",
                "controls": self.control_state(),
                "games_trained": self.agent.games_trained,
                "best_score": self.agent.best_score,
                "avg_20": self.agent.avg_history[-1] if self.agent.avg_history else 0.0,
            }
            asyncio.run_coroutine_threadsafe(self.broadcast(msg), loop)

        def _worker() -> None:
            with self.lock:
                self.agent.train_games_burst(games, progress_cb=_progress)

        try:
            await asyncio.to_thread(_worker)
        finally:
            self.burst_in_progress = False
            self.burst_done = 0
            self.burst_total = 0
            snap = self.build_message(include_weights=True)
            await self.broadcast(snap)

    async def handle_command(self, ws: WebSocket, data: Dict[str, Any]) -> None:
        cmd = data.get("cmd")
        if cmd == "set_running":
            self.running = bool(data.get("value", True))
            await self.broadcast(self.build_message(include_weights=False))
        elif cmd == "toggle_run":
            self.running = not self.running
            await self.broadcast(self.build_message(include_weights=False))
        elif cmd == "set_speed":
            self.speed = max(1, min(600, int(data.get("value", 12))))
            await self.broadcast(self.build_message(include_weights=False))
        elif cmd == "set_lr":
            with self.lock:
                self.agent.set_lr(float(data.get("value", 0.0015)))
            await self.broadcast(self.build_message(include_weights=False))
        elif cmd == "set_train":
            self.train_enabled = bool(data.get("value", True))
            await self.broadcast(self.build_message(include_weights=False))
        elif cmd == "step":
            if self.burst_in_progress:
                return
            self.running = False
            with self.lock:
                self.agent.step_once(train_enabled=self.train_enabled, record_telemetry=True)
            await self.broadcast(self.build_message(include_weights=True))
        elif cmd == "train_burst":
            games = max(1, min(1000, int(data.get("games", 50))))
            asyncio.create_task(self.run_burst(games))
        elif cmd == "load_checkpoint":
            if self.burst_in_progress:
                return
            target_games = int(data.get("games", 0))
            with self.lock:
                max_saved = max(self.agent.checkpoints.keys()) if self.agent.checkpoints else 0
                self.agent.load_checkpoint(target_games)
                if target_games < max_saved:
                    self.train_enabled = False
            await self.broadcast(self.build_message(include_weights=True))
        elif cmd == "save_checkpoint":
            with self.lock:
                self.agent._save_checkpoint(force=True)
            await self.broadcast(self.build_message(include_weights=False))
        elif cmd == "reset":
            if self.burst_in_progress:
                return
            with self.lock:
                self.agent.reset_brain()
            self.train_enabled = True
            await self.broadcast(self.build_message(include_weights=True))


controller = SimulationController()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(controller.sim_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Neon 4 — PyTorch Single-NN Pixel Snake Lab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "games_trained": controller.agent.games_trained,
        "best_score": controller.agent.best_score,
        "params": controller.agent.net.param_count(),
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    controller.clients.add(ws)
    try:
        initial = controller.build_message(include_weights=True)
        await ws.send_text(json.dumps(initial, separators=(",", ":")))
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            await controller.handle_command(ws, data)
    except (WebSocketDisconnect, RuntimeError, Exception):
        pass
    finally:
        controller.clients.discard(ws)


def find_free_port(preferred: int = 8899) -> int:
    for candidate in [preferred, preferred + 1, preferred + 2, 0]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", candidate))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return preferred


if __name__ == "__main__":
    preferred_port = int(os.environ.get("PORT", "8899"))
    port = find_free_port(preferred_port)
    url = f"http://127.0.0.1:{port}"
    print(f"Neon 4 PyTorch Single-NN Pixel Snake Lab running at {url}", flush=True)
    open_browser = os.environ.get("NO_BROWSER", "0") != "1"
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
