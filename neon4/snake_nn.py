from __future__ import annotations

import copy
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

# Single-threaded CPU execution avoids OpenMP synchronization overhead on tiny MLPs
# and makes single-step + mini-batch updates dramatically faster on consumer CPUs.
torch.set_num_threads(1)

INPUT_LABELS: List[str] = [
    "DGR_FWD",
    "DGR_RGT",
    "DGR_LFT",
    "DIR_UP",
    "DIR_RGT",
    "DIR_DWN",
    "DIR_LFT",
    "APL_UP",
    "APL_RGT",
    "APL_DWN",
    "APL_LFT",
    "SPC_FWD",
    "SPC_RGT",
    "SPC_LFT",
]

ACTION_LABELS: List[str] = ["STRAIGHT", "TURN RGT", "TURN LFT"]

# Clockwise directions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
DIRS: List[Tuple[int, int]] = [(0, -1), (1, 0), (0, 1), (-1, 0)]


class SnakeNet(nn.Module):
    """Single compact PyTorch MLP neural network (14 -> 32 -> 16 -> 3 = 1,059 params)."""

    def __init__(self, input_dim: int = 14, h1_dim: int = 32, h2_dim: int = 16, output_dim: int = 3) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.h1_dim = h1_dim
        self.h2_dim = h2_dim
        self.output_dim = output_dim

        self.fc1 = nn.Linear(input_dim, h1_dim)
        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.fc3 = nn.Linear(h2_dim, output_dim)

        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(h1))
        return self.fc3(h2)

    def forward_with_activations(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(h1))
        out = self.fc3(h2)
        return out, h1, h2

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class SnakeGame:
    """16x16 pixel Snake environment with exact flood-fill space sensing."""

    def __init__(self, grid_size: int = 16) -> None:
        self.grid_size = grid_size
        self.snake: List[Tuple[int, int]] = []
        self.snake_set: set[Tuple[int, int]] = set()
        self.direction: int = 1
        self.apple: Tuple[int, int] = (0, 0)
        self.score: int = 0
        self.steps: int = 0
        self.steps_since_apple: int = 0
        self.done: bool = False
        self.last_event: str = "START"
        self.last_death_reason: str = ""
        self.reset()

    def reset(self) -> List[float]:
        mid = self.grid_size // 2
        self.direction = 1
        self.snake = [(mid, mid), (mid - 1, mid), (mid - 2, mid)]
        self.snake_set = set(self.snake)
        self.score = 0
        self.steps = 0
        self.steps_since_apple = 0
        self.done = False
        self.last_event = "START"
        self.last_death_reason = ""
        self._place_apple()
        return self.get_state()

    def _place_apple(self) -> None:
        free = [
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
            if (x, y) not in self.snake_set
        ]
        if not free:
            self.apple = self.snake[0]
            return
        self.apple = random.choice(free)

    def _is_blocked(self, pos: Tuple[int, int], ignore_tail: bool = True) -> bool:
        x, y = pos
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return True
        if pos not in self.snake_set:
            return False
        if ignore_tail and pos == self.snake[-1]:
            return False
        return True

    def _free_space_ratio(self, start: Tuple[int, int], max_visit: int = 36) -> float:
        """Bounded BFS from candidate cell to detect dead-ends / self-traps."""
        if self._is_blocked(start, ignore_tail=True):
            return 0.0
        visited = {start}
        queue = deque([start])
        gs = self.grid_size
        snake_set = self.snake_set
        tail = self.snake[-1]
        count = 1
        while queue and count < max_visit:
            cx, cy = queue.popleft()
            for dx, dy in DIRS:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < gs and 0 <= ny < gs:
                    np = (nx, ny)
                    if np not in visited and (np not in snake_set or np == tail):
                        visited.add(np)
                        queue.append(np)
                        count += 1
                        if count >= max_visit:
                            break
        return round(count / float(max_visit), 4)

    def get_state(self) -> List[float]:
        hx, hy = self.snake[0]
        d = self.direction
        d_fwd = d
        d_rgt = (d + 1) % 4
        d_lft = (d - 1) % 4

        p_fwd = (hx + DIRS[d_fwd][0], hy + DIRS[d_fwd][1])
        p_rgt = (hx + DIRS[d_rgt][0], hy + DIRS[d_rgt][1])
        p_lft = (hx + DIRS[d_lft][0], hy + DIRS[d_lft][1])

        ax, ay = self.apple
        return [
            1.0 if self._is_blocked(p_fwd) else 0.0,
            1.0 if self._is_blocked(p_rgt) else 0.0,
            1.0 if self._is_blocked(p_lft) else 0.0,
            1.0 if d == 0 else 0.0,
            1.0 if d == 1 else 0.0,
            1.0 if d == 2 else 0.0,
            1.0 if d == 3 else 0.0,
            1.0 if ay < hy else 0.0,
            1.0 if ax > hx else 0.0,
            1.0 if ay > hy else 0.0,
            1.0 if ax < hx else 0.0,
            self._free_space_ratio(p_fwd),
            self._free_space_ratio(p_rgt),
            self._free_space_ratio(p_lft),
        ]

    def step(self, action: int) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        """Apply relative action (0=straight, 1=right, 2=left)."""
        if self.done:
            self.reset()

        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4

        hx, hy = self.snake[0]
        ax, ay = self.apple
        old_dist = abs(hx - ax) + abs(hy - ay)

        dx, dy = DIRS[self.direction]
        new_head = (hx + dx, hy + dy)
        self.steps += 1
        self.steps_since_apple += 1

        will_eat = new_head == self.apple

        nx, ny = new_head
        if nx < 0 or nx >= self.grid_size or ny < 0 or ny >= self.grid_size:
            self.done = True
            self.last_event = "CRASH_WALL"
            self.last_death_reason = "WALL"
            return self.get_state(), -10.0, True, {"score": self.score, "event": self.last_event}

        tail = self.snake[-1]
        if new_head in self.snake_set and (will_eat or new_head != tail):
            self.done = True
            self.last_event = "CRASH_SELF"
            self.last_death_reason = "SELF"
            return self.get_state(), -10.0, True, {"score": self.score, "event": self.last_event}

        self.snake.insert(0, new_head)
        self.snake_set.add(new_head)

        if will_eat:
            self.score += 1
            self.steps_since_apple = 0
            self.last_event = "APPLE"
            if len(self.snake) >= self.grid_size * self.grid_size:
                self.done = True
                self.last_event = "PERFECT_WIN"
                return self.get_state(), 25.0, True, {"score": self.score, "event": self.last_event}
            self._place_apple()
            return self.get_state(), 10.0, False, {"score": self.score, "event": self.last_event}

        removed_tail = self.snake.pop()
        if removed_tail != new_head:
            self.snake_set.discard(removed_tail)

        starve_limit = 80 + 2 * len(self.snake)
        if self.steps_since_apple > starve_limit:
            self.done = True
            self.last_event = "STARVE"
            self.last_death_reason = "TIMEOUT"
            return self.get_state(), -10.0, True, {"score": self.score, "event": self.last_event}

        new_dist = abs(nx - ax) + abs(ny - ay)
        reward = 0.15 if new_dist < old_dist else -0.20
        self.last_event = "MOVE"
        return self.get_state(), reward, False, {"score": self.score, "event": self.last_event}


@dataclass
class Checkpoint:
    games: int
    state_dict: Dict[str, torch.Tensor]
    optimizer_state: Dict[str, Any]
    best_score: int
    avg_score: float
    total_updates: int
    weight_norm: float
    last_loss: float
    score_history_len: int


class SnakeAgent:
    """Single PyTorch Neural Network RL agent with live math telemetry and checkpoint timeline."""

    def __init__(self, grid_size: int = 16, lr: float = 0.0015, gamma: float = 0.92) -> None:
        self.grid_size = grid_size
        self.gamma = gamma
        self.lr = lr
        self.batch_size = 128

        self.game = SnakeGame(grid_size=grid_size)
        self.net = SnakeNet()
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)
        self.criterion = nn.SmoothL1Loss()
        self.memory: deque[Tuple[List[float], int, float, List[float], bool]] = deque(maxlen=35_000)

        self.games_trained: int = 0
        self.active_checkpoint_games: int = 0
        self.best_score: int = 0
        self.score_history: List[int] = []
        self.avg_history: List[float] = []
        self.total_updates: int = 0
        self.step_counter: int = 0

        self.last_loss: float = 0.0
        self.last_grad_norm: float = 0.0
        self.last_q_pred: float = 0.0
        self.last_q_target: float = 0.0
        self.last_reward: float = 0.0
        self.last_action: int = 0
        self.last_was_random: bool = False
        self.last_inputs: List[float] = self.game.get_state()
        self.last_h1: List[float] = [0.0] * self.net.h1_dim
        self.last_h2: List[float] = [0.0] * self.net.h2_dim
        self.last_q_values: List[float] = [0.0, 0.0, 0.0]
        self.last_math_trace: Dict[str, Any] = {}
        self.weights_version: int = 0

        self.checkpoints: Dict[int, Checkpoint] = {}
        self._evaluate_current_state_only()
        self._save_checkpoint(force=True)

    @property
    def epsilon(self) -> float:
        return max(0.01, 0.85 * (0.983 ** self.games_trained))

    def _compute_weight_norm(self) -> float:
        with torch.no_grad():
            total = sum(float(torch.sum(p * p).item()) for p in self.net.parameters())
        return round(math.sqrt(total), 4)

    def _should_auto_checkpoint(self, games: int) -> bool:
        if games == 0:
            return True
        if games <= 30:
            return games % 5 == 0
        if games <= 100:
            return games % 10 == 0
        if games <= 300:
            return games % 25 == 0
        return games % 50 == 0

    def _save_checkpoint(self, force: bool = False) -> None:
        g = self.games_trained
        if not force and not self._should_auto_checkpoint(g):
            return
        avg20 = (
            round(sum(self.score_history[-20:]) / len(self.score_history[-20:]), 2)
            if self.score_history
            else 0.0
        )
        cp = Checkpoint(
            games=g,
            state_dict={k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
            optimizer_state=copy.deepcopy(self.optimizer.state_dict()),
            best_score=self.best_score,
            avg_score=avg20,
            total_updates=self.total_updates,
            weight_norm=self._compute_weight_norm(),
            last_loss=round(self.last_loss, 5),
            score_history_len=len(self.score_history),
        )
        self.checkpoints[g] = cp
        self.active_checkpoint_games = g

    def load_checkpoint(self, games: int) -> bool:
        if games not in self.checkpoints:
            if not self.checkpoints:
                return False
            games = min(self.checkpoints.keys(), key=lambda k: abs(k - games))
        cp = self.checkpoints[games]
        self.net.load_state_dict({k: v.clone() for k, v in cp.state_dict.items()})
        self.optimizer.load_state_dict(copy.deepcopy(cp.optimizer_state))
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.lr
        self.games_trained = cp.games
        self.active_checkpoint_games = cp.games
        self.total_updates = cp.total_updates
        self.last_loss = cp.last_loss
        self.weights_version += 1
        self.game.reset()
        self._evaluate_current_state_only()
        return True

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        out = []
        for g in sorted(self.checkpoints.keys()):
            cp = self.checkpoints[g]
            out.append(
                {
                    "games": cp.games,
                    "best_score": cp.best_score,
                    "avg_score": cp.avg_score,
                    "weight_norm": cp.weight_norm,
                    "updates": cp.total_updates,
                }
            )
        return out

    def set_lr(self, lr: float) -> None:
        self.lr = max(0.00005, min(0.02, float(lr)))
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.lr

    def reset_brain(self) -> None:
        self.net = SnakeNet()
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)
        self.memory.clear()
        self.games_trained = 0
        self.active_checkpoint_games = 0
        self.best_score = 0
        self.score_history = []
        self.avg_history = []
        self.total_updates = 0
        self.step_counter = 0
        self.last_loss = 0.0
        self.last_grad_norm = 0.0
        self.last_q_pred = 0.0
        self.last_q_target = 0.0
        self.last_reward = 0.0
        self.weights_version += 1
        self.checkpoints.clear()
        self.game.reset()
        self._evaluate_current_state_only()
        self._save_checkpoint(force=True)

    def _build_math_trace(self, h2_list: List[float], q_vals: List[float], chosen_action: int) -> Dict[str, Any]:
        with torch.no_grad():
            w_row = self.net.fc3.weight[chosen_action].detach().tolist()
            bias = float(self.net.fc3.bias[chosen_action].detach().item())

        contributions = []
        for idx, (w, h) in enumerate(zip(w_row, h2_list)):
            prod = w * h
            contributions.append(
                {
                    "idx": idx,
                    "w": round(w, 3),
                    "h": round(h, 3),
                    "prod": round(prod, 3),
                }
            )

        top_terms = sorted(contributions, key=lambda c: abs(c["prod"]), reverse=True)[:5]
        return {
            "action_idx": chosen_action,
            "action_label": ACTION_LABELS[chosen_action],
            "q_out": round(q_vals[chosen_action], 4),
            "bias": round(bias, 4),
            "top_terms": top_terms,
            "sum_all": round(sum(c["prod"] for c in contributions) + bias, 4),
            "bellman": {
                "reward": round(self.last_reward, 3),
                "gamma": self.gamma,
                "q_pred": round(self.last_q_pred, 4),
                "q_target": round(self.last_q_target, 4),
                "td_error": round(self.last_q_target - self.last_q_pred, 4),
                "loss": round(self.last_loss, 5),
                "grad_norm": round(self.last_grad_norm, 4),
            },
        }

    def _evaluate_current_state_only(self) -> None:
        state = self.game.get_state()
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32)
            q_t, h1_t, h2_t = self.net.forward_with_activations(x)
            q_list = [round(float(v), 4) for v in q_t.tolist()]
            h1_list = [round(float(v), 4) for v in h1_t.tolist()]
            h2_list = [round(float(v), 4) for v in h2_t.tolist()]
        best_action = int(max(range(3), key=lambda i: q_list[i]))
        self.last_inputs = state
        self.last_h1 = h1_list
        self.last_h2 = h2_list
        self.last_q_values = q_list
        self.last_action = best_action
        self.last_was_random = False
        self.last_math_trace = self._build_math_trace(h2_list, q_list, best_action)

    def _train_step(
        self,
        states: List[List[float]],
        actions: List[int],
        rewards: List[float],
        next_states: List[List[float]],
        dones: List[bool],
    ) -> None:
        s_t = torch.tensor(states, dtype=torch.float32)
        a_t = torch.tensor(actions, dtype=torch.long)
        r_t = torch.tensor(rewards, dtype=torch.float32)
        ns_t = torch.tensor(next_states, dtype=torch.float32)
        d_t = torch.tensor(dones, dtype=torch.float32)

        q_pred_all = self.net(s_t)
        q_pred = q_pred_all.gather(1, a_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_max = self.net(ns_t).max(dim=1).values
            q_target = r_t + (1.0 - d_t) * self.gamma * next_q_max

        loss = self.criterion(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0).item())
        self.optimizer.step()

        self.total_updates += 1
        self.weights_version += 1
        self.last_loss = float(loss.item())
        self.last_grad_norm = grad_norm
        self.last_q_pred = float(q_pred[-1].item())
        self.last_q_target = float(q_target[-1].item())

    def step_once(self, train_enabled: bool = True, record_telemetry: bool = True) -> Dict[str, Any]:
        state = self.game.get_state()

        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32)
            if record_telemetry:
                q_t, h1_t, h2_t = self.net.forward_with_activations(x)
                q_list = q_t.tolist()
                h1_list = h1_t.tolist()
                h2_list = h2_t.tolist()
            else:
                q_t = self.net(x)
                q_list = q_t.tolist()
                h1_list = []
                h2_list = []

        eps = self.epsilon if train_enabled else 0.0
        if random.random() < eps:
            action = random.randint(0, 2)
            was_random = True
        else:
            action = int(max(range(3), key=lambda i: q_list[i]))
            was_random = False

        next_state, reward, done, info = self.game.step(action)
        self.step_counter += 1
        self.last_reward = reward

        if train_enabled:
            self.memory.append((state, action, reward, next_state, done))
            if record_telemetry:
                self._train_step([state], [action], [reward], [next_state], [done])
                if self.step_counter % 8 == 0 and len(self.memory) >= 64:
                    batch = random.sample(self.memory, min(64, len(self.memory)))
                    bs, ba, br, bns, bd = zip(*batch)
                    self._train_step(list(bs), list(ba), list(br), list(bns), list(bd))
            else:
                if self.step_counter % 8 == 0 and len(self.memory) >= 64:
                    batch = random.sample(self.memory, min(64, len(self.memory)))
                    bs, ba, br, bns, bd = zip(*batch)
                    self._train_step(list(bs), list(ba), list(br), list(bns), list(bd))
                elif len(self.memory) < 64:
                    self._train_step([state], [action], [reward], [next_state], [done])

        episode_finished = False
        finished_score = 0
        if done:
            episode_finished = True
            finished_score = self.game.score
            if train_enabled:
                self.games_trained += 1
                if finished_score > self.best_score:
                    self.best_score = finished_score
                self.score_history.append(finished_score)
                recent = self.score_history[-20:]
                self.avg_history.append(round(sum(recent) / len(recent), 2))
                if len(self.memory) >= 64:
                    batch = random.sample(self.memory, min(self.batch_size, len(self.memory)))
                    bs, ba, br, bns, bd = zip(*batch)
                    self._train_step(list(bs), list(ba), list(br), list(bns), list(bd))
                self._save_checkpoint(force=False)
            self.game.reset()

        if record_telemetry:
            self.last_inputs = [round(v, 3) for v in state]
            self.last_h1 = [round(v, 3) for v in h1_list]
            self.last_h2 = [round(v, 3) for v in h2_list]
            self.last_q_values = [round(v, 4) for v in q_list]
            self.last_action = action
            self.last_was_random = was_random
            self.last_math_trace = self._build_math_trace(h2_list, q_list, action)

        return {
            "episode_finished": episode_finished,
            "finished_score": finished_score,
            "event": info["event"],
        }

    def train_games_burst(
        self,
        n_games: int,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        n_games = max(1, min(1000, int(n_games)))
        future_keys = [k for k in self.checkpoints.keys() if k > self.games_trained]
        for k in future_keys:
            del self.checkpoints[k]
        if self.games_trained < len(self.score_history):
            self.score_history = self.score_history[: self.games_trained]
            self.avg_history = self.avg_history[: self.games_trained]
            self.best_score = max(self.score_history) if self.score_history else 0

        completed = 0
        self.game.reset()
        while completed < n_games:
            res = self.step_once(train_enabled=True, record_telemetry=False)
            if res["episode_finished"]:
                completed += 1
                if progress_cb and (completed % 5 == 0 or completed == n_games):
                    progress_cb(completed, n_games)

        self._save_checkpoint(force=True)
        self._evaluate_current_state_only()
        return {
            "trained_added": completed,
            "games_trained": self.games_trained,
            "best_score": self.best_score,
            "avg_20": self.avg_history[-1] if self.avg_history else 0.0,
        }

    def get_weights_payload(self) -> Dict[str, Any]:
        with torch.no_grad():
            return {
                "version": self.weights_version,
                "fc1": [[round(float(v), 3) for v in row] for row in self.net.fc1.weight.tolist()],
                "fc2": [[round(float(v), 3) for v in row] for row in self.net.fc2.weight.tolist()],
                "fc3": [[round(float(v), 3) for v in row] for row in self.net.fc3.weight.tolist()],
                "b1": [round(float(v), 3) for v in self.net.fc1.bias.tolist()],
                "b2": [round(float(v), 3) for v in self.net.fc2.bias.tolist()],
                "b3": [round(float(v), 3) for v in self.net.fc3.bias.tolist()],
            }

    def get_snapshot(self, include_weights: bool = False) -> Dict[str, Any]:
        avg20 = self.avg_history[-1] if self.avg_history else 0.0
        hist = self.score_history
        avgs = self.avg_history
        if len(hist) > 300:
            step = len(hist) / 300.0
            idxs = [int(i * step) for i in range(300)]
            chart_scores = [hist[i] for i in idxs]
            chart_avgs = [avgs[i] for i in idxs]
            chart_games = [i + 1 for i in idxs]
        else:
            chart_scores = hist
            chart_avgs = avgs
            chart_games = list(range(1, len(hist) + 1))

        payload: Dict[str, Any] = {
            "type": "state",
            "game": {
                "grid_size": self.grid_size,
                "snake": self.game.snake,
                "apple": self.game.apple,
                "direction": self.game.direction,
                "score": self.game.score,
                "steps": self.game.steps,
                "event": self.game.last_event,
            },
            "stats": {
                "games_trained": self.games_trained,
                "active_checkpoint": self.active_checkpoint_games,
                "best_score": self.best_score,
                "avg_20": avg20,
                "epsilon": round(self.epsilon, 3),
                "lr": self.lr,
                "gamma": self.gamma,
                "total_updates": self.total_updates,
                "param_count": self.net.param_count(),
                "weight_norm": self._compute_weight_norm(),
                "loss": round(self.last_loss, 5),
                "grad_norm": round(self.last_grad_norm, 4),
                "pytorch_version": torch.__version__,
            },
            "nn": {
                "arch": [14, 32, 16, 3],
                "input_labels": INPUT_LABELS,
                "action_labels": ACTION_LABELS,
                "inputs": self.last_inputs,
                "h1": self.last_h1,
                "h2": self.last_h2,
                "q_values": self.last_q_values,
                "chosen_action": self.last_action,
                "was_random": self.last_was_random,
                "math_trace": self.last_math_trace,
                "weights_version": self.weights_version,
            },
            "chart": {
                "games": chart_games,
                "scores": chart_scores,
                "avgs": chart_avgs,
            },
            "checkpoints": self.list_checkpoints(),
        }
        if include_weights:
            payload["weights"] = self.get_weights_payload()
        return payload
