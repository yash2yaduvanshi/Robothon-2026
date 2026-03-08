"""
=============================================================
  Robothon 2026 - Project 4b: Chemotactic Plume Tracking
  ROBOTiX Club, NIT Raipur | ANANTYA'26
=============================================================
  Author  : Yash Yaduvanshi
  GitHub  : https://github.com/yash2yaduvanshi
  LinkedIn: https://www.linkedin.com/in/yash-yaduvanshi-2f2008/

  Problem Statement:
    Simulate a nanorobot that finds a chemical source in a
    3D space by following a Gaussian concentration gradient,
    using a gradient-climbing algorithm — without any map,
    only local concentration sensing.
=============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec
import json, os, time

# ─── SIMULATION CONFIG ────────────────────────────────────────────────────────
CONFIG = {
    "source_pos"  : [8.0, 8.0, 8.0],
    "start_pos"   : [0.5, 0.5, 0.5],
    "space_size"  : 10.0,
    "sigma"       : 3.5,
    "peak_conc"   : 1000.0,
    "step_size"   : 0.25,
    "noise_level" : 0.03,
    "max_steps"   : 400,
    "goal_radius" : 0.35,
    "sample_delta": 0.2,
}

SOURCE_POS  = np.array(CONFIG["source_pos"])
START_POS   = np.array(CONFIG["start_pos"])

# ─── CHEMICAL CONCENTRATION FIELD ────────────────────────────────────────────
def concentration(pos, noise=True):
    """
    Returns chemical concentration at position using Gaussian distribution.
    Concentration decreases with distance from source (like a real biomarker).
    """
    dist_sq = np.sum((pos - SOURCE_POS) ** 2)
    c = CONFIG["peak_conc"] * np.exp(-dist_sq / (2 * CONFIG["sigma"] ** 2))
    if noise:
        c += np.random.normal(0, CONFIG["noise_level"] * c)
    return max(0.0, c)

# ─── GRADIENT CLIMBING ALGORITHM ─────────────────────────────────────────────
def estimate_gradient(pos):
    """
    Estimates gradient by sampling 6 neighboring positions.
    Computes partial derivatives: dC/dx, dC/dy, dC/dz
    """
    d = CONFIG["sample_delta"]
    cx_pos = concentration(pos + [d, 0, 0])
    cx_neg = concentration(pos - [d, 0, 0])
    cy_pos = concentration(pos + [0, d, 0])
    cy_neg = concentration(pos - [0, d, 0])
    cz_pos = concentration(pos + [0, 0, d])
    cz_neg = concentration(pos - [0, 0, d])
    gradient = np.array([
        (cx_pos - cx_neg) / (2 * d),
        (cy_pos - cy_neg) / (2 * d),
        (cz_pos - cz_neg) / (2 * d),
    ])
    return gradient

def gradient_climb_step(pos):
    """
    Moves nanobot one step in the direction of steepest ascent.
    Adds small random jitter to escape local plateaus.
    """
    gradient = estimate_gradient(pos)
    norm = np.linalg.norm(gradient)

    if norm < 1e-6:
        # Gradient too weak — explore randomly
        direction = np.random.uniform(-1, 1, 3)
    else:
        direction = gradient / norm
        # Add small noise to avoid getting stuck
        direction += np.random.normal(0, 0.05, 3)
        direction /= np.linalg.norm(direction)

    new_pos = pos + direction * CONFIG["step_size"]
    new_pos = np.clip(new_pos, 0, CONFIG["space_size"])
    return new_pos

# ─── RUN SIMULATION ──────────────────────────────────────────────────────────
def run_simulation():
    print("\n" + "="*55)
    print("  NANOBOT CHEMOTACTIC PLUME TRACKING SIMULATION")
    print("  Robothon 2026 | Yash Yaduvanshi")
    print("="*55)
    print(f"  Start    : {START_POS}")
    print(f"  Source   : {SOURCE_POS}")
    print(f"  Max Steps: {CONFIG['max_steps']}")
    print("="*55)

    path      = [START_POS.copy()]
    conc_log  = [concentration(START_POS, noise=False)]
    dist_log  = [float(np.linalg.norm(START_POS - SOURCE_POS))]
    pos       = START_POS.copy()
    found     = False
    steps     = 0
    start_t   = time.time()

    for step in range(CONFIG["max_steps"]):
        pos = gradient_climb_step(pos)
        path.append(pos.copy())
        c = concentration(pos, noise=False)
        conc_log.append(c)
        d = float(np.linalg.norm(pos - SOURCE_POS))
        dist_log.append(d)
        steps += 1

        if step % 50 == 0:
            print(f"  Step {step:>3} | Dist: {d:.3f} | Conc: {c:.1f}")

        if d < CONFIG["goal_radius"]:
            found = True
            break

    elapsed = time.time() - start_t
    path     = np.array(path)
    conc_log = np.array(conc_log)
    dist_log = np.array(dist_log)

    # ─── METRICS ─────────────────────────────────────────────────────────────
    total_dist = sum(np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1))
    straight   = float(np.linalg.norm(SOURCE_POS - START_POS))
    efficiency = (straight / total_dist * 100) if total_dist > 0 else 0
    final_conc = conc_log[-1]

    metrics = {
        "found"            : found,
        "steps_taken"      : steps,
        "time_seconds"     : round(elapsed, 4),
        "start_distance"   : round(dist_log[0], 3),
        "final_distance"   : round(dist_log[-1], 3),
        "total_path_length": round(total_dist, 3),
        "straight_distance": round(straight, 3),
        "path_efficiency"  : round(efficiency, 2),
        "final_conc"       : round(final_conc, 2),
        "peak_conc"        : CONFIG["peak_conc"],
        "conc_reached_pct" : round(final_conc / CONFIG["peak_conc"] * 100, 2),
    }

    print("\n" + "="*55)
    print(f"  STATUS         : {'SOURCE FOUND!' if found else 'NOT FOUND'}")
    print(f"  Steps Taken    : {steps}")
    print(f"  Final Distance : {metrics['final_distance']}")
    print(f"  Path Efficiency: {efficiency:.1f}%")
    print(f"  Conc Reached   : {metrics['conc_reached_pct']}% of peak")
    print(f"  Compute Time   : {elapsed:.4f}s")
    print("="*55 + "\n")

    return path, conc_log, dist_log, metrics

# ─── VISUALIZE ────────────────────────────────────────────────────────────────
def plot_results(path, conc_log, dist_log, metrics):
    BG    = "0a0a1a"
    BG_C  = "#0a0a1a"
    PANEL = "#111133"
    CYAN  = "#00e5ff"
    PINK  = "#ff4081"
    GREEN = "#69ff47"
    GOLD  = "#ffd740"
    WHITE = "#ffffff"
    GRAY  = "#aaaacc"

    fig = plt.figure(figsize=(18, 10), facecolor=BG_C)
    fig.suptitle(
        "NANOBOT CHEMOTACTIC PLUME TRACKING  |  Robothon 2026  |  Yash Yaduvanshi",
        color=WHITE, fontsize=13, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── 1. 3D PATH ───────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[:, 0], projection="3d")
    ax1.set_facecolor(BG_C)
    colors = plt.cm.plasma(np.linspace(0, 1, len(path)))
    for i in range(len(path) - 1):
        ax1.plot(path[i:i+2, 0], path[i:i+2, 1], path[i:i+2, 2],
                 color=colors[i], linewidth=1.5, alpha=0.85)
    ax1.scatter(*START_POS, color=CYAN,  s=100, zorder=5, label="Start")
    ax1.scatter(*SOURCE_POS, color=PINK, s=150, zorder=5, marker="*", label="Source")
    ax1.scatter(*path[-1],  color=GREEN, s=100, zorder=5, label="Final Pos")
    ax1.set_xlabel("X", color=GRAY, fontsize=8, labelpad=2)
    ax1.set_ylabel("Y", color=GRAY, fontsize=8, labelpad=2)
    ax1.set_zlabel("Z", color=GRAY, fontsize=8, labelpad=2)
    ax1.tick_params(colors=GRAY, labelsize=7)
    ax1.set_title("3D Navigation Path", color=WHITE, fontsize=11, pad=8)
    leg = ax1.legend(fontsize=7, loc="upper left", facecolor=PANEL, edgecolor="none")
    plt.setp(leg.get_texts(), color=WHITE)

    # ── 2. CONCENTRATION OVER TIME ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(PANEL)
    ax2.plot(conc_log, color=GOLD, linewidth=2, label="Concentration")
    ax2.axhline(CONFIG["peak_conc"] * 0.9, color=GREEN, linestyle="--",
                linewidth=1, alpha=0.7, label="90% Peak")
    ax2.fill_between(range(len(conc_log)), conc_log, alpha=0.15, color=GOLD)
    ax2.set_xlabel("Step", color=GRAY, fontsize=9)
    ax2.set_ylabel("Concentration", color=GRAY, fontsize=9)
    ax2.set_title("Concentration Over Time", color=WHITE, fontsize=10)
    ax2.tick_params(colors=GRAY, labelsize=8)
    ax2.spines[:].set_color("#222244")
    leg2 = ax2.legend(fontsize=7, facecolor=BG_C, edgecolor="none")
    plt.setp(leg2.get_texts(), color=WHITE)

    # ── 3. DISTANCE TO SOURCE ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor(PANEL)
    ax3.plot(dist_log, color=CYAN, linewidth=2)
    ax3.axhline(CONFIG["goal_radius"], color=PINK, linestyle="--",
                linewidth=1.2, alpha=0.9, label=f"Goal ({CONFIG['goal_radius']})")
    ax3.fill_between(range(len(dist_log)), dist_log, alpha=0.12, color=CYAN)
    ax3.set_xlabel("Step", color=GRAY, fontsize=9)
    ax3.set_ylabel("Distance to Source", color=GRAY, fontsize=9)
    ax3.set_title("Distance to Source Over Time", color=WHITE, fontsize=10)
    ax3.tick_params(colors=GRAY, labelsize=8)
    ax3.spines[:].set_color("#222244")
    leg3 = ax3.legend(fontsize=7, facecolor=BG_C, edgecolor="none")
    plt.setp(leg3.get_texts(), color=WHITE)

    # ── 4. PERFORMANCE METRICS PANEL ────────────────────────────────────────
    ax4 = fig.add_subplot(gs[0, 2])
    ax4.set_facecolor(PANEL)
    ax4.axis("off")
    status_color = GREEN if metrics["found"] else PINK
    status_text  = "SOURCE FOUND" if metrics["found"] else "NOT FOUND"
    ax4.text(0.5, 0.93, status_text, ha="center", va="top",
             color=status_color, fontsize=14, fontweight="bold",
             transform=ax4.transAxes)
    rows = [
        ("Steps Taken",     str(metrics["steps_taken"])),
        ("Start Distance",  f"{metrics['start_distance']} units"),
        ("Final Distance",  f"{metrics['final_distance']} units"),
        ("Path Length",     f"{metrics['total_path_length']} units"),
        ("Efficiency",      f"{metrics['path_efficiency']}%"),
        ("Conc Reached",    f"{metrics['conc_reached_pct']}%"),
        ("Compute Time",    f"{metrics['time_seconds']}s"),
    ]
    y = 0.78
    for label, val in rows:
        ax4.text(0.08, y, label, ha="left", va="top", color=GRAY,
                 fontsize=9, transform=ax4.transAxes)
        ax4.text(0.92, y, val, ha="right", va="top", color=WHITE,
                 fontsize=9, fontweight="bold", transform=ax4.transAxes)
        ax4.plot([0.05, 0.95], [y - 0.02, y - 0.02],
                 color="#222244", linewidth=0.5, transform=ax4.transAxes)
        y -= 0.115
    ax4.set_title("Performance Metrics", color=WHITE, fontsize=10)

    # ── 5. GRADIENT STRENGTH ────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor(PANEL)
    grads = []
    for i in range(len(path)):
        g = estimate_gradient(path[i])
        grads.append(np.linalg.norm(g))
    ax5.plot(grads, color="#b967ff", linewidth=1.8)
    ax5.fill_between(range(len(grads)), grads, alpha=0.15, color="#b967ff")
    ax5.set_xlabel("Step", color=GRAY, fontsize=9)
    ax5.set_ylabel("Gradient Magnitude", color=GRAY, fontsize=9)
    ax5.set_title("Gradient Strength Over Time", color=WHITE, fontsize=10)
    ax5.tick_params(colors=GRAY, labelsize=8)
    ax5.spines[:].set_color("#222244")

    plt.savefig("nanobot_result.png",
                dpi=150, bbox_inches="tight", facecolor=BG_C)
    print("  Plot saved: nanobot_result.png")
    plt.close()

# ─── SAVE METRICS JSON ───────────────────────────────────────────────────────
def save_metrics(metrics):
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Metrics saved: metrics.json")

# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    path, conc_log, dist_log, metrics = run_simulation()
    plot_results(path, conc_log, dist_log, metrics)
    save_metrics(metrics)
    print("\n  All output files saved successfully!")
    print("  Run complete. Check nanobot_result.png\n")
