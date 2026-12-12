"""Single-network Snake trainer and loopback HTTP interface."""
import argparse
import json
import math
import random
import sqlite3
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SIZE = 10
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]


class Board:
    def __init__(self, rng):
        self.rng = rng
        self.body = [(5, 5), (4, 5), (3, 5)]
        self.direction = 0
        self.fruits = []
        self.refill()
        self.idle = 0
        self.done = False

    def refill(self):
        occupied = set(self.body) | set(self.fruits)
        free = [(x, y) for x in range(SIZE) for y in range(SIZE) if (x, y) not in occupied]
        self.fruits.extend(self.rng.sample(free, min(4 - len(self.fruits), len(free))))

    @property
    def food(self):
        x, y = self.body[0]
        return min(self.fruits, key=lambda p: abs(p[0]-x) + abs(p[1]-y), default=None)

    def look(self, action):
        d = (self.direction + action - 1) % 4
        dx, dy = DIRS[d]
        x, y = self.body[0]
        pos = (x + dx, y + dy)
        crash = not all(0 <= v < SIZE for v in pos) or pos in self.body[:-1]
        return d, pos, crash

    def inputs(self):
        dx, dy = DIRS[self.direction]
        x = self.food[0] - self.body[0][0]
        y = self.food[1] - self.body[0][1]
        def sign(v):
            return (v > 0) - (v < 0)
        return [float(self.look(a)[2]) for a in range(3)] + [sign(dx*x+dy*y), sign(dx*y-dy*x)]

    def move(self, action):
        direction, pos, crash = self.look(action)
        if crash:
            self.done = True
            return -3.
        old = self.body[0]
        target = self.food
        self.direction = direction
        self.body.insert(0, pos)
        if pos in self.fruits:
            self.fruits.remove(pos)
            self.refill()
            self.done = not self.fruits
            self.idle = 0
            return 4.
        self.body.pop()
        self.idle += 1
        if self.idle >= 100:
            self.done = True
            return -2.
        def distance(p):
            return sum(abs(a-b) for a, b in zip(p, target))
        return .18 if distance(pos) < distance(old) else -.22


class Studio:
    def __init__(self, filename):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.net = nn.Sequential(nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 3))
        self.db = sqlite3.connect(filename)
        self.db.execute("CREATE TABLE IF NOT EXISTS games (n INTEGER PRIMARY KEY, weights BLOB NOT NULL)")
        self.n = 0
        self.watch = False
        self.observed = 0
        self.latest = self.db.execute("SELECT max(n) FROM games").fetchone()[0]
        if self.latest is None:
            self.save()
        self.restore(self.latest)

    def save(self):
        weights = nn.utils.parameters_to_vector(self.net.parameters()).detach().tolist()
        import struct
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO games VALUES (?,?)",
                            (self.n, struct.pack(f"<{len(weights)}f", *weights)))
        self.latest = max(self.n, self.latest or 0)

    def restore(self, n):
        import struct
        blob = self.db.execute("SELECT weights FROM games WHERE n=?", (n,)).fetchone()[0]
        weights = torch.tensor(struct.unpack(f"<{len(blob)//4}f", blob))
        nn.utils.vector_to_parameters(weights, self.net.parameters())
        self.n = n
        self.new_game()

    def new_game(self):
        seed = 94771 + self.n * 7417
        if self.watch:
            seed += 2000000001 + self.observed
            self.observed += 1
        self.rng = random.Random(seed)
        self.board = Board(self.rng)

    def frame(self, reveal=True, advance=False):
        if advance and self.board.done:
            self.new_game()
        b = self.board
        x = torch.tensor(b.inputs(), dtype=torch.float32)
        hidden = self.net[:2](x)
        q = self.net[2](hidden)
        greedy = int(q.argmax())
        explore = advance and not self.watch and self.rng.random() < max(.04, .85*math.exp(-self.n/65))
        action = self.rng.randrange(3) if explore else greedy
        result = {}
        if reveal:
            result = dict(body=list(b.body), food=b.food, fruits=list(b.fruits), direction=b.direction, inputs=x.tolist(),
                          hidden=hidden.tolist(), outputs=q.tolist(), action=action, explore=explore,
                          w1=self.net[0].weight.tolist(), b1=self.net[0].bias.tolist(),
                          w2=self.net[2].weight.tolist(), b2=self.net[2].bias.tolist(),
                          apples=len(b.body)-3, episode=self.n, applied=advance)
        if advance:
            reward = b.move(action)
            if not self.watch:
                with torch.no_grad():
                    target = torch.tensor(reward)
                    if not b.done:
                        target += .85*self.net(torch.tensor(b.inputs(), dtype=torch.float32)).max()
                loss = nn.functional.smooth_l1_loss(q[action], target, beta=2.) * 2
                self.net.zero_grad()
                loss.backward()
                with torch.no_grad():
                    for p in self.net.parameters():
                        p.add_(p.grad, alpha=-.018)
                if b.done:
                    self.n += 1
                    if self.n <= self.latest:
                        self.restore(self.n)
                    else:
                        self.save()
            result.update(reward=reward, ended=b.done)
        result.update(games=self.n, latest=self.latest, watch=self.watch)
        return result

    def command(self, data):
        op = data["op"]
        if op == "seek":
            target = data["target"]
            if type(target) is not int or not 0 <= target <= 1000000:
                raise ValueError("Choose a whole game number between 0 and 1,000,000.")
            if target <= self.latest:
                self.restore(target)
                return self.frame()
            if self.watch or self.n < self.latest:
                self.watch = False
                self.restore(self.latest)
            stop = time.monotonic() + .14
            while self.n < target and time.monotonic() < stop:
                self.frame(False, True)
            if self.board.done:
                self.new_game()
            return self.frame()
        if op == "mode":
            self.watch = data.get("watch") is True
            self.restore(self.n)
        elif op == "step":
            steps = data.get("steps", 1)
            if type(steps) is not int or not 1 <= steps <= 128:
                raise ValueError("Invalid step count")
            for _ in range(steps-1):
                self.frame(False, True)
            return self.frame(True, True)
        elif op != "state":
            raise ValueError("Unknown operation")
        if self.board.done:
            self.new_game()
        return self.frame()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    studio = Studio(ROOT / "practice.sqlite3")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, content, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.reply((ROOT / "studio.html").read_bytes(), "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api" or self.headers.get("Host") != host or self.headers.get("Origin", url) != url:
                return self.send_error(403)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 1024 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Invalid request")
                state = studio.command(json.loads(self.rfile.read(length)))
            except (KeyError, TypeError, ValueError) as exc:
                return self.send_error(400, str(exc))
            self.reply(json.dumps(state).encode(), "application/json")

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        host = f"127.0.0.1:{server.server_port}"
        url = f"http://{host}"
        print(f"Snake School is running at {url}\nKeep this window open while playing.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == "__main__":
    main()
