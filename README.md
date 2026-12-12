# Snake Neural Net Arena — Neon 4 vs Astra 6.3

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/Built_with-PyTorch_CPU-ee4c2c.svg)](https://pytorch.org/)

What happens when you ask two AI coding agents to each build **one single neural network from scratch in PyTorch** that learns to play Snake — and then train both for **500 games** on the **exact same board & apple spawns**?

No external AI APIs. No hardcoded pathfinding. Just raw PyTorch neurons learning by trial and error on a regular laptop CPU.

---

## Demo Video (500 Games Trained — Live Match: 51 vs 13)

<!--
  GITHUB INLINE VIDEO EMBED:
  Click "Edit" on this README on GitHub and drag-and-drop
  `neon4_vs_astra63_edited.mp4` right below this comment.
  GitHub automatically turns it into a native playable HD video!
-->

> _Demo clip (`neon4_vs_astra63_edited.mp4` — 60s): Neon 4 hits **Score 51** (299 steps) while Astra 6.3 traps itself at **Score 13** (62 steps)._

---

## 500-Game Benchmark Results

Both neural networks were trained from Game 0 to Game 500 on identical seeds, then evaluated with **zero random moves (`ε = 0`)** across **50 identical unseen games**:

![500-Game Benchmark Chart](assets/benchmark_chart.svg)

| Metric | Neon 4 (`neon4/`) | Astra 6.3 (`astra63/`) |
|---|---:|---:|
| **Architecture** | `14 → 32 → 16 → 3` (ReLU) | `5 → 12 → 3` (Tanh) |
| **Total Parameters** | `1,059` | `111` |
| **500-Game Train Time (CPU)** | `34.1s` | `27.3s` |
| **Avg Score (50 unseen seeds)** | **`39.74`** | `23.86` |
| **Median Score** | **`40.5`** | `23.5` |
| **Max / Min Score** | **`63` / `24`** | `56` / `2` |
| **Head-to-Head Win Rate** | **`94.0%` (47W)** | `6.0%` (3W) |
| **Avg Survival Steps** | **`190.1`** | `96.0` |
| **Steps per Apple** | `4.78` | **`4.02`** |

---

## How Both Neural Networks Work (Simple Explanation)

Every step, each snake runs the same simple loop — no rules written by humans, just numbers adjusting after every apple or crash:

```mermaid
flowchart LR
    A["1. See the Board<br/>(Walls, Body, Apple)"] --> B["2. Single PyTorch Brain<br/>(Multiply by Weights)"]
    B --> C["3. Pick Best Move<br/>(Left · Straight · Right)"]
    C --> D["4. Get Feedback<br/>(+Apple / -Crash)"]
    D -->|"Adjust Weights"| B
```

![Architecture Comparison Diagram](assets/architecture_diagram.svg)

### Why Did Neon 4 Beat Astra 6.3?

1. **It looks ahead for open space (no self-traps):**
   Astra 6.3 only sees **1 tile ahead** ("is there a wall/body right next to me, and which way is the apple?"). Once the snake gets long, it chases apples straight into dead ends inside its own body. Neon 4 adds **3 free-space sensors** — before turning, it checks how much open room is available, letting it coil tightly through 1-tile gaps without dying.
2. **It remembers past games (Experience Replay + Adam):**
   Astra 6.3 updates its weights only from the single latest step using plain SGD, so older lessons gradually get overwritten. Neon 4 saves past moves in a replay buffer and trains on random mini-batches with Adam, keeping learning steady and sharp.
3. **Bigger brain capacity for late-game patterns:**
   Astra 6.3's tiny 111-parameter brain actually learns *faster* in the first 20–50 games, but by 500 games Neon 4's deeper 1,059-parameter network learns complex coiling patterns that pull way ahead.

---

## Repository Structure (Separated Code for Both Models)

Everything is cleanly split so you can inspect either model on its own **or** run them side-by-side in the Arena:

```text
snake-neural-net-arena/
├── arena/                 # Side-by-side Live Arena + Benchmark Dashboard (Neon 4 vs Astra 6.3)
│   ├── arena_engine.py    # Fair shared 10x10 board, both PyTorch agents & fixed-seed benchmark
│   ├── arena_server.py    # Local FastAPI + WebSocket server (http://127.0.0.1:8910)
│   ├── arena.html         # Single-screen pixel-art Arena UI + real neurons + decision wave + benchmark tab
│   └── Start Snake Arena.cmd
├── neon4/                 # Standalone Neon 4 (14 -> 32 -> 16 -> 3 PyTorch single neural net)
│   ├── snake_nn.py        # Neon 4 network, replay buffer, checkpoint timeline
│   ├── server.py          # Local server with live math & rewindable checkpoints
│   ├── static/index.html  # Standalone pixel-art Snake + live math inspector UI
│   └── start.bat
├── astra63/               # Standalone Astra 6.3 (5 -> 12 -> 3 PyTorch single neural net)
│   ├── studio.py          # Astra 6.3 compact network + SQLite checkpoint trainer
│   ├── studio.html        # Standalone Snake School pixel-art UI
│   └── Start Snake School.cmd
├── assets/                # High-res SVG benchmark chart & architecture diagram
├── requirements.txt       # Python dependencies
└── LICENSE                # Apache 2.0 License
```

---

## Quick Start (Runs on Any Regular Laptop CPU)

### 1. Clone & install dependencies

```bash
git clone https://github.com/bebuu-998/snake-neural-net-arena.git
cd snake-neural-net-arena

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install fastapi uvicorn websockets
```

### 2. Run the Side-by-Side Arena (Neon 4 vs Astra 6.3)

```bash
python arena/arena_server.py
```

Opens automatically at **`http://127.0.0.1:8910`**.
Pick `500` games, click **Train**, then click **Start** to watch both neural networks play live — or open the **Benchmark** tab to run a 50- or 100-game fixed-seed evaluation.

### 3. Or Run Either Model Standalone

- **Neon 4 only** (includes live equation inspector & checkpoint rewind):
  ```bash
  python neon4/server.py
  ```
- **Astra 6.3 only** (original compact Snake School):
  ```bash
  python astra63/studio.py
  ```

---

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for full details.
