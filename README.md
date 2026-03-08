# 🧬 Nanobot Chemotactic Plume Tracking
### Robothon 2026 | Project 4-b | ROBOTiX Club, NIT Raipur

> A Python-based 3D simulation of a nanorobot navigating toward a chemical source using a **gradient-climbing algorithm** — without any map, using only local concentration sensing.

---

## 👨‍💻 Author
**Yash Yaduvanshi**
- GitHub: [github.com/yash2yaduvanshi](https://github.com/yash2yaduvanshi)
- LinkedIn: [linkedin.com/in/yash-yaduvanshi-2f2008](https://www.linkedin.com/in/yash-yaduvanshi-2f2008/)

---

## 📌 Problem Statement (4-b)
Simulate a nanorobot finding a chemical source in a **3D space** by following a chemical trail. The source releases a biomarker following a **Gaussian distribution** (concentration gets weaker with distance). The nanorobot only knows the concentration at its current position and must find the source in the **shortest time possible** using a gradient-climbing algorithm.

---

## 🧠 How It Works

### Chemical Environment
The chemical source emits a biomarker whose concentration follows a **3D Gaussian distribution**:

```
C(x, y, z) = C_peak × exp(−d² / 2σ²)
```

Where `d` is the distance from the source and `σ` controls the spread.

### Algorithm: Gradient Climbing
1. The nanobot **samples 6 neighboring positions** (±x, ±y, ±z)
2. It **estimates the gradient** using finite differences
3. It **moves in the direction of steepest ascent** (highest concentration increase)
4. If gradient is too weak, it adds **random exploration** to escape plateaus
5. Repeat until source is within `goal_radius`

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Steps to Find Source | ~62 steps |
| Path Efficiency | ~83% |
| Concentration Reached | ~99.6% of peak |
| Compute Time | < 0.05 seconds |
| Start Distance | 13.7 units |
| Final Distance | < 0.35 units |

---

## 🗂️ Project Structure

```
robothon-2026/
├── nanobot_simulation.py    # Main simulation code
├── nanobot_result.png       # Output visualization
├── metrics.json             # Performance metrics (auto-generated)
├── presentation.pptx        # Technical presentation
└── README.md                # This file
```

---

## ⚙️ Installation & Setup

### Requirements
- Python 3.8+
- pip

### Step 1 — Clone the repository
```bash
git clone https://github.com/yash2yaduvanshi/robothon-2026.git
cd robothon-2026
```

### Step 2 — Install dependencies
```bash
pip install numpy matplotlib
```

### Step 3 — Run the simulation
```bash
python nanobot_simulation.py
```

### Step 4 — View results
- A visualization window will open
- `nanobot_result.png` is saved in the same folder
- `metrics.json` contains all performance data

---

## 📈 Output Visualization

The simulation generates a **5-panel dashboard** showing:
1. **3D Navigation Path** — nanobot's trajectory from start to source
2. **Concentration Over Time** — how concentration increases as it approaches
3. **Distance Over Time** — how quickly it closes in on the source
4. **Performance Metrics** — key stats at a glance
5. **Gradient Strength** — algorithm's sensing signal strength

---

## 🔧 Configuration

You can modify parameters in the `CONFIG` dictionary at the top of `nanobot_simulation.py`:

```python
CONFIG = {
    "source_pos"  : [8.0, 8.0, 8.0],   # Chemical source location
    "start_pos"   : [0.5, 0.5, 0.5],   # Nanobot start location
    "space_size"  : 10.0,               # 3D space dimensions
    "sigma"       : 3.5,                # Gaussian spread
    "peak_conc"   : 1000.0,             # Max concentration
    "step_size"   : 0.25,               # Movement per step
    "noise_level" : 0.03,               # Sensor noise (3%)
    "max_steps"   : 400,                # Max iterations
    "goal_radius" : 0.35,               # Success threshold
}
```

---

## 🧪 Testing Environment

The simulation environment models:
- **3D bounded space** (10×10×10 units)
- **Gaussian concentration field** with realistic noise
- **Sensor noise** to simulate real-world imperfection
- **Boundary constraints** to keep nanobot in valid space

---

## 💡 Real-World Application

This simulation models how **medical nanobots** could:
- Navigate through bloodstream to find cancer cells
- Follow chemical signals (like tumor biomarkers)
- Deliver targeted drug treatment
- Operate without external GPS or mapping

---

## 📜 License
MIT License — free to use and modify.
