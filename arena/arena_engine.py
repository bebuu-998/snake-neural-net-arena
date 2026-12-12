from __future__ import annotations

import copy
import math
import random
import statistics
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn, optim

torch.set_num_threads(1)

SIZE = 10
# Matches Astra 6.3 studio.py exactly: 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
DIRS: List[Tuple[int, int]] = [(1, 0), (0, 1), (-1, 0), (0, -1)]
ACTION_NAMES: List[str] = ["LEFT", "STRAIGHT", "RIGHT"]


class ArenaBoard:
    """Shared deterministic 10x10 Snake board used identically by both models."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.body: List[Tuple[int, int]] = [(5, 5), (4, 5), (3, 5)]
        self.body_set: set[Tuple[int, int]] = set(self.body)
        self.direction: int = 0
        self.fruits: List[Tuple[int, int]] = []
        self.refill()
        self.idle: int = 0
        self.steps: int = 0
        self.apples: int = 0
        self.done: bool = False
        self.death_reason: str = ""
        self.last_event: str = "START"

    def refill(self) -> None:
        occupied = self.body_set | set(self.fruits)
        free = [(x, y) for x in range(SIZE) for y in range(SIZE) if (x, y) not in occupied]
        if free:
            k = min(4 - len(self.fruits), len(free))
            if k > 0:
                self.fruits.extend(self.rng.sample(free, k))

    @property
    def food(self) -> Optional[Tuple[int, int]]:
        hx, hy = self.body[0]
        return min(self.fruits, key=lambda p: abs(p[0] - hx) + abs(p[1] - hy), default=None)

    def look(self, action: int) -> Tuple[int, Tuple[int, int], bool, str]:
        """action: 0=Left, 1=Straight, 2=Right."""
        d = (self.direction + action - 1) % 4
        dx, dy = DIRS[d]
        x, y = self.body[0]
        pos = (x + dx, y + dy)
        if not (0 <= pos[0] < SIZE and 0 <= pos[1] < SIZE):
            return d, pos, True, "wall"
        if pos in self.body_set and pos != self.body[-1]:
            return d, pos, True, "self"
        return d, pos, False, ""

    def step(self, action: int) -> Dict[str, Any]:
        """Advance one step and return neutral transition facts so each agent computes its own reward."""
        if self.done:
            return {"ate": False, "crashed": False, "idle_out": False, "closer": False, "done": True}

        direction, pos, crash, reason = self.look(action)
        self.steps += 1
        if crash:
            self.done = True
            self.death_reason = reason
            self.last_event = "CRASH"
            return {"ate": False, "crashed": True, "idle_out": False, "closer": False, "done": True}

        old_head = self.body[0]
        target = self.food
        self.direction = direction
        self.body.insert(0, pos)
        self.body_set.add(pos)

        if pos in self.fruits:
            self.fruits.remove(pos)
            self.apples += 1
            self.idle = 0
            self.refill()
            self.last_event = "APPLE"
            if not self.fruits:
                self.done = True
                self.death_reason = "perfect"
                self.last_event = "PERFECT"
            return {"ate": True, "crashed": False, "idle_out": False, "closer": True, "done": self.done}

        tail = self.body.pop()
        if tail != pos:
            self.body_set.discard(tail)

        self.idle += 1
        if self.idle >= 100:
            self.done = True
            self.death_reason = "idle"
            self.last_event = "TIMEOUT"
            return {"ate": False, "crashed": False, "idle_out": True, "closer": False, "done": True}

        closer = False
        if target is not None:
            old_dist = abs(old_head[0] - target[0]) + abs(old_head[1] - target[1])
            new_dist = abs(pos[0] - target[0]) + abs(pos[1] - target[1])
            closer = new_dist < old_dist
        self.last_event = "MOVE"
        return {"ate": False, "crashed": False, "idle_out": False, "closer": closer, "done": False}


class CodexAgent:
    """Astra 6.3 single PyTorch network (5 -> 12 -> 3, 111 params) and online SGD TD learning."""

    id = "codex"
    name = "Astra 6.3"
    arch_label = "5 → 12 → 3"
    arch = [5, 12, 3]

    def __init__(self) -> None:
        self.reset_brain()

    def reset_brain(self) -> None:
        torch.manual_seed(1234)
        self.net = nn.Sequential(nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 3))
        self.games_trained: int = 0
        self.train_time_sec: float = 0.0
        self.best_train_score: int = 0
        self.score_history: List[int] = []
        self.avg_history: List[float] = []
        self.weights_version: int = 0
        self.rng = random.Random(94771)

        self.last_layers: List[List[float]] = [[0.0] * 5, [0.0] * 12, [0.0] * 3]
        self.last_action: int = 1
        self.wave_history: deque[List[float]] = deque([[0.0, 0.0, 0.0]] * 70, maxlen=70)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def encode_state(self, board: ArenaBoard) -> List[float]:
        dx, dy = DIRS[board.direction]
        target = board.food
        if target is None:
            fx, fy = 0, 0
        else:
            fx = target[0] - board.body[0][0]
            fy = target[1] - board.body[0][1]

        def sign(v: int) -> int:
            return (v > 0) - (v < 0)

        return [float(board.look(a)[2]) for a in range(3)] + [
            float(sign(dx * fx + dy * fy)),
            float(sign(dx * fy - dy * fx)),
        ]

    def select_action(self, board: ArenaBoard, explore: bool = False, record_vis: bool = True) -> int:
        inp = self.encode_state(board)
        with torch.no_grad():
            x = torch.tensor(inp, dtype=torch.float32)
            h = self.net[:2](x)
            q = self.net[2](h)
            q_list = q.tolist()
            greedy = int(max(range(3), key=lambda i: q_list[i]))
            if explore and self.rng.random() < max(0.04, 0.85 * math.exp(-self.games_trained / 65.0)):
                action = self.rng.randrange(3)
            else:
                action = greedy
        if record_vis:
            self.last_layers = [
                [round(v, 3) for v in inp],
                [round(v, 3) for v in h.tolist()],
                [round(v, 3) for v in q_list],
            ]
            self.last_action = action
            self.wave_history.append([round(v, 3) for v in q_list])
        return action

    def train_one_episode(self, seed: int) -> int:
        board = ArenaBoard(seed)
        self.rng = random.Random(seed + 17)
        while not board.done:
            inp = self.encode_state(board)
            x = torch.tensor(inp, dtype=torch.float32)
            h = self.net[:2](x)
            q = self.net[2](h)
            greedy = int(q.argmax().item())
            if self.rng.random() < max(0.04, 0.85 * math.exp(-self.games_trained / 65.0)):
                action = self.rng.randrange(3)
            else:
                action = greedy

            info = board.step(action)
            if info["crashed"]:
                reward = -3.0
            elif info["ate"]:
                reward = 4.0
            elif info["idle_out"]:
                reward = -2.0
            else:
                reward = 0.18 if info["closer"] else -0.22

            with torch.no_grad():
                target = torch.tensor(reward, dtype=torch.float32)
                if not board.done:
                    nxt = torch.tensor(self.encode_state(board), dtype=torch.float32)
                    target = target + 0.85 * self.net(nxt).max()

            loss = nn.functional.smooth_l1_loss(q[action], target, beta=2.0) * 2.0
            self.net.zero_grad()
            loss.backward()
            with torch.no_grad():
                for p in self.net.parameters():
                    p.add_(p.grad, alpha=-0.018)

        self.games_trained += 1
        self.weights_version += 1
        score = board.apples
        if score > self.best_train_score:
            self.best_train_score = score
        self.score_history.append(score)
        recent = self.score_history[-20:]
        self.avg_history.append(round(sum(recent) / len(recent), 2))
        return score

    def get_weights_payload(self) -> List[List[List[float]]]:
        with torch.no_grad():
            return [
                [[round(float(v), 3) for v in row] for row in self.net[0].weight.tolist()],
                [[round(float(v), 3) for v in row] for row in self.net[2].weight.tolist()],
            ]


class AnnieNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(14, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 3)
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def forward_layers(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(h1))
        out = self.fc3(h2)
        return h1, h2, out


class AnnieAgent:
    """Neon 4 single PyTorch MLP (14 -> 32 -> 16 -> 3, 1,059 params) with free-space sensing & replay."""

    id = "annie"
    name = "Neon 4"
    arch_label = "14 → 32 → 16 → 3"
    arch = [14, 32, 16, 3]

    def __init__(self) -> None:
        self.reset_brain()

    def reset_brain(self) -> None:
        torch.manual_seed(42)
        self.net = AnnieNet()
        self.optimizer = optim.Adam(self.net.parameters(), lr=0.0015)
        self.criterion = nn.SmoothL1Loss()
        self.memory: deque[Tuple[List[float], int, float, List[float], bool]] = deque(maxlen=30_000)
        self.gamma = 0.92
        self.batch_size = 64
        self.step_counter = 0

        self.games_trained: int = 0
        self.train_time_sec: float = 0.0
        self.best_train_score: int = 0
        self.score_history: List[int] = []
        self.avg_history: List[float] = []
        self.weights_version: int = 0
        self.rng = random.Random(4242)

        self.last_layers: List[List[float]] = [[0.0] * 14, [0.0] * 32, [0.0] * 16, [0.0] * 3]
        self.last_action: int = 1
        self.wave_history: deque[List[float]] = deque([[0.0, 0.0, 0.0]] * 70, maxlen=70)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _free_space_ratio(self, board: ArenaBoard, start: Tuple[int, int], max_visit: int = 28) -> float:
        sx, sy = start
        if not (0 <= sx < SIZE and 0 <= sy < SIZE):
            return 0.0
        tail = board.body[-1]
        if start in board.body_set and start != tail:
            return 0.0
        visited = {start}
        q = deque([start])
        body_set = board.body_set
        count = 1
        while q and count < max_visit:
            cx, cy = q.popleft()
            for dx, dy in DIRS:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < SIZE and 0 <= ny < SIZE:
                    np = (nx, ny)
                    if np not in visited and (np not in body_set or np == tail):
                        visited.add(np)
                        q.append(np)
                        count += 1
                        if count >= max_visit:
                            break
        return round(count / float(max_visit), 4)

    def encode_state(self, board: ArenaBoard) -> List[float]:
        hx, hy = board.body[0]
        d = board.direction
        _, p_lft, c_lft, _ = board.look(0)
        _, p_fwd, c_fwd, _ = board.look(1)
        _, p_rgt, c_rgt, _ = board.look(2)

        target = board.food
        ax, ay = target if target is not None else (hx, hy)
        return [
            1.0 if c_lft else 0.0,
            1.0 if c_fwd else 0.0,
            1.0 if c_rgt else 0.0,
            1.0 if d == 0 else 0.0,
            1.0 if d == 1 else 0.0,
            1.0 if d == 2 else 0.0,
            1.0 if d == 3 else 0.0,
            1.0 if ay < hy else 0.0,
            1.0 if ax > hx else 0.0,
            1.0 if ay > hy else 0.0,
            1.0 if ax < hx else 0.0,
            self._free_space_ratio(board, p_lft),
            self._free_space_ratio(board, p_fwd),
            self._free_space_ratio(board, p_rgt),
        ]

    def select_action(self, board: ArenaBoard, explore: bool = False, record_vis: bool = True) -> int:
        inp = self.encode_state(board)
        with torch.no_grad():
            x = torch.tensor(inp, dtype=torch.float32)
            h1, h2, q = self.net.forward_layers(x)
            q_list = q.tolist()
            greedy = int(max(range(3), key=lambda i: q_list[i]))
            eps = max(0.01, 0.85 * (0.985 ** self.games_trained))
            if explore and self.rng.random() < eps:
                action = self.rng.randrange(3)
            else:
                action = greedy
        if record_vis:
            self.last_layers = [
                [round(v, 3) for v in inp],
                [round(v, 3) for v in h1.tolist()],
                [round(v, 3) for v in h2.tolist()],
                [round(v, 3) for v in q_list],
            ]
            self.last_action = action
            self.wave_history.append([round(v, 3) for v in q_list])
        return action

    def _train_batch(self, batch: List[Tuple[List[float], int, float, List[float], bool]]) -> None:
        bs, ba, br, bns, bd = zip(*batch)
        s_t = torch.tensor(bs, dtype=torch.float32)
        a_t = torch.tensor(ba, dtype=torch.long)
        r_t = torch.tensor(br, dtype=torch.float32)
        ns_t = torch.tensor(bns, dtype=torch.float32)
        d_t = torch.tensor(bd, dtype=torch.float32)

        q_pred = self.net(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.net(ns_t).max(dim=1).values
            q_target = r_t + (1.0 - d_t) * self.gamma * q_next

        loss = self.criterion(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.optimizer.step()

    def train_one_episode(self, seed: int) -> int:
        board = ArenaBoard(seed)
        self.rng = random.Random(seed + 31)
        eps = max(0.01, 0.85 * (0.985 ** self.games_trained))
        state = self.encode_state(board)

        while not board.done:
            if self.rng.random() < eps:
                action = self.rng.randrange(3)
            else:
                with torch.no_grad():
                    q = self.net(torch.tensor(state, dtype=torch.float32))
                    action = int(q.argmax().item())

            info = board.step(action)
            next_state = self.encode_state(board)
            if info["crashed"] or info["idle_out"]:
                reward = -10.0
            elif info["ate"]:
                reward = 10.0
            else:
                reward = 0.15 if info["closer"] else -0.20

            self.memory.append((state, action, reward, next_state, board.done))
            state = next_state
            self.step_counter += 1

            if self.step_counter % 8 == 0 and len(self.memory) >= self.batch_size:
                self._train_batch(random.sample(self.memory, self.batch_size))
            elif len(self.memory) < self.batch_size:
                self._train_batch([(state, action, reward, next_state, board.done)])

        if len(self.memory) >= self.batch_size:
            self._train_batch(random.sample(self.memory, min(128, len(self.memory))))

        self.games_trained += 1
        self.weights_version += 1
        score = board.apples
        if score > self.best_train_score:
            self.best_train_score = score
        self.score_history.append(score)
        recent = self.score_history[-20:]
        self.avg_history.append(round(sum(recent) / len(recent), 2))
        return score

    def get_weights_payload(self) -> List[List[List[float]]]:
        with torch.no_grad():
            return [
                [[round(float(v), 3) for v in row] for row in self.net.fc1.weight.tolist()],
                [[round(float(v), 3) for v in row] for row in self.net.fc2.weight.tolist()],
                [[round(float(v), 3) for v in row] for row in self.net.fc3.weight.tolist()],
            ]


class ArenaManager:
    def __init__(self) -> None:
        self.agents: Dict[str, Any] = {
            "annie": AnnieAgent(),
            "codex": CodexAgent(),
        }
        self.selected: Dict[str, bool] = {"annie": True, "codex": True}
        self.match_round: int = 1
        self.match_seed: int = 500001
        self.boards: Dict[str, ArenaBoard] = {}
        self.match_start_ts: float = time.perf_counter()
        self.finish_elapsed: Dict[str, Optional[float]] = {"annie": None, "codex": None}
        self.session_best: Dict[str, int] = {"annie": 0, "codex": 0}
        self.round_wins: Dict[str, int] = {"annie": 0, "codex": 0, "tie": 0}
        self.round_counted: bool = False
        self.benchmark_report: Optional[Dict[str, Any]] = None

        self.start_new_round(increment=False)

    def start_new_round(self, increment: bool = True) -> None:
        if increment:
            self.match_round += 1
        self.match_seed = 500001 + self.match_round * 7919
        self.match_start_ts = time.perf_counter()
        self.finish_elapsed = {"annie": None, "codex": None}
        self.round_counted = False
        for key, ag in self.agents.items():
            b = ArenaBoard(self.match_seed)
            self.boards[key] = b
            ag.wave_history = deque([[0.0, 0.0, 0.0]] * 70, maxlen=70)
            ag.select_action(b, explore=False, record_vis=True)

    def reset_models(self, keys: List[str]) -> None:
        for k in keys:
            if k in self.agents:
                self.agents[k].reset_brain()
                self.session_best[k] = 0
        self.round_wins = {"annie": 0, "codex": 0, "tie": 0}
        self.benchmark_report = None
        self.start_new_round(increment=False)

    def train_selected(
        self,
        keys: List[str],
        games: int,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        games = max(1, min(2000, int(games)))
        targets = [k for k in keys if k in self.agents]
        total_work = games * len(targets)
        done_work = 0
        summary: Dict[str, Any] = {}

        for k in targets:
            ag = self.agents[k]
            t0 = time.perf_counter()
            base_ep = ag.games_trained
            for i in range(games):
                ep_seed = 94771 + (base_ep + i) * 7417
                ag.train_one_episode(ep_seed)
                done_work += 1
                if progress_cb and (i % 5 == 0 or i == games - 1):
                    progress_cb(ag.name, done_work, total_work)
            ag.train_time_sec += time.perf_counter() - t0
            summary[k] = {
                "games_trained": ag.games_trained,
                "best_train_score": ag.best_train_score,
                "avg_20": ag.avg_history[-1] if ag.avg_history else 0.0,
                "train_time_sec": round(ag.train_time_sec, 2),
            }

        self.start_new_round(increment=True)
        return summary

    def step_match(self) -> Dict[str, Any]:
        active_keys = [k for k in ("annie", "codex") if self.selected.get(k, False)]
        if not active_keys:
            return {"all_done": True}

        if all(self.boards[k].done for k in active_keys):
            self.start_new_round(increment=True)
            return {"all_done": False, "new_round": True}

        now = time.perf_counter()
        for k in active_keys:
            b = self.boards[k]
            if b.done:
                continue
            ag = self.agents[k]
            action = ag.select_action(b, explore=False, record_vis=True)
            b.step(action)
            if b.apples > self.session_best[k]:
                self.session_best[k] = b.apples
            if b.done and self.finish_elapsed[k] is None:
                self.finish_elapsed[k] = round(now - self.match_start_ts, 2)

        all_done = all(self.boards[k].done for k in active_keys)
        if all_done and not self.round_counted and len(active_keys) == 2:
            self.round_counted = True
            sa = self.boards["annie"].apples
            sc = self.boards["codex"].apples
            if sa > sc:
                self.round_wins["annie"] += 1
            elif sc > sa:
                self.round_wins["codex"] += 1
            else:
                self.round_wins["tie"] += 1
        return {"all_done": all_done}

    def run_benchmark(
        self,
        eval_games: int = 50,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        eval_games = max(10, min(200, int(eval_games)))
        results: Dict[str, Dict[str, Any]] = {}
        per_seed_scores: Dict[str, List[int]] = {"annie": [], "codex": []}

        for idx, k in enumerate(("annie", "codex")):
            ag = self.agents[k]
            scores: List[int] = []
            steps_list: List[int] = []
            deaths = {"wall": 0, "self": 0, "idle": 0, "perfect": 0}
            t0 = time.perf_counter()

            for g in range(eval_games):
                seed = 800001 + g * 104729
                b = ArenaBoard(seed)
                while not b.done:
                    action = ag.select_action(b, explore=False, record_vis=False)
                    b.step(action)
                scores.append(b.apples)
                steps_list.append(b.steps)
                if b.death_reason in deaths:
                    deaths[b.death_reason] += 1
                if progress_cb and ((g + 1) % 5 == 0 or g == eval_games - 1):
                    progress_cb(idx * eval_games + (g + 1), eval_games * 2)

            eval_ms = (time.perf_counter() - t0) * 1000.0
            per_seed_scores[k] = scores
            total_apples = sum(scores)
            total_steps = sum(steps_list)

            buckets = [0, 0, 0, 0, 0]
            for sc in scores:
                if sc < 5:
                    buckets[0] += 1
                elif sc < 15:
                    buckets[1] += 1
                elif sc < 30:
                    buckets[2] += 1
                elif sc < 50:
                    buckets[3] += 1
                else:
                    buckets[4] += 1

            results[k] = {
                "name": ag.name,
                "arch": ag.arch_label,
                "params": ag.param_count(),
                "games_trained": ag.games_trained,
                "train_time_sec": round(ag.train_time_sec, 2),
                "avg_score": round(statistics.mean(scores), 2),
                "median_score": round(statistics.median(scores), 1),
                "max_score": max(scores),
                "min_score": min(scores),
                "avg_steps": round(statistics.mean(steps_list), 1),
                "steps_per_apple": round(total_steps / total_apples, 2) if total_apples > 0 else 0.0,
                "apples_per_100_steps": round((total_apples / total_steps) * 100.0, 2) if total_steps > 0 else 0.0,
                "eval_ms": round(eval_ms, 1),
                "deaths": {dk: round((dv / eval_games) * 100.0, 1) for dk, dv in deaths.items()},
                "buckets": buckets,
            }

        a_wins = sum(1 for a, c in zip(per_seed_scores["annie"], per_seed_scores["codex"]) if a > c)
        c_wins = sum(1 for a, c in zip(per_seed_scores["annie"], per_seed_scores["codex"]) if c > a)
        ties = eval_games - a_wins - c_wins

        results["annie"]["win_rate"] = round((a_wins / eval_games) * 100.0, 1)
        results["codex"]["win_rate"] = round((c_wins / eval_games) * 100.0, 1)

        winner = "tie"
        if results["annie"]["avg_score"] > results["codex"]["avg_score"]:
            winner = "annie"
        elif results["codex"]["avg_score"] > results["annie"]["avg_score"]:
            winner = "codex"

        self.benchmark_report = {
            "eval_games": eval_games,
            "winner": winner,
            "head_to_head": {
                "annie_wins": a_wins,
                "codex_wins": c_wins,
                "ties": ties,
            },
            "models": results,
            "curves": {
                "annie": self._downsample_curve(self.agents["annie"].avg_history),
                "codex": self._downsample_curve(self.agents["codex"].avg_history),
            },
        }
        return self.benchmark_report

    @staticmethod
    def _downsample_curve(vals: List[float], max_pts: int = 200) -> List[float]:
        if len(vals) <= max_pts:
            return vals
        step = len(vals) / float(max_pts)
        return [vals[int(i * step)] for i in range(max_pts)]

    def get_snapshot(self, include_weights: bool = False) -> Dict[str, Any]:
        now = time.perf_counter()
        models_payload: Dict[str, Any] = {}
        for k in ("annie", "codex"):
            ag = self.agents[k]
            b = self.boards[k]
            elapsed = self.finish_elapsed[k] if self.finish_elapsed[k] is not None else round(now - self.match_start_ts, 1)
            entry: Dict[str, Any] = {
                "id": k,
                "name": ag.name,
                "arch_label": ag.arch_label,
                "arch": ag.arch,
                "params": ag.param_count(),
                "selected": self.selected[k],
                "games_trained": ag.games_trained,
                "train_time_sec": round(ag.train_time_sec, 1),
                "session_best": self.session_best[k],
                "avg_20": ag.avg_history[-1] if ag.avg_history else 0.0,
                "board": {
                    "body": list(b.body),
                    "fruits": list(b.fruits),
                    "direction": b.direction,
                    "apples": b.apples,
                    "steps": b.steps,
                    "elapsed": elapsed,
                    "done": b.done,
                    "death_reason": b.death_reason,
                },
                "nn": {
                    "layers": ag.last_layers,
                    "action": ag.last_action,
                    "waves": list(ag.wave_history),
                    "weights_version": ag.weights_version,
                },
            }
            if include_weights:
                entry["weights"] = ag.get_weights_payload()
            models_payload[k] = entry

        return {
            "type": "arena_state",
            "round": self.match_round,
            "seed": self.match_seed,
            "round_wins": self.round_wins,
            "models": models_payload,
            "curves": {
                "annie": self._downsample_curve(self.agents["annie"].avg_history),
                "codex": self._downsample_curve(self.agents["codex"].avg_history),
            },
            "benchmark": self.benchmark_report,
        }
