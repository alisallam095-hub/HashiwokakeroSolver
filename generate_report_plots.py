import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "DejaVu Sans"

def save_bar(x, y1, y2, labels, title, ylabel, fname, fmt="{:.2f}s", ylim=None, l1="GA", l2="MA"):
    w = 0.35
    plt.figure(figsize=(8, 4.3), dpi=300)
    b1 = plt.bar(x - w/2, y1, w, label=l1, color="#1f77b4")
    b2 = plt.bar(x + w/2, y2, w, label=l2, color="#ff7f0e")
    plt.title(title, fontsize=11, fontweight="bold")
    plt.ylabel(ylabel)
    if ylim: plt.ylim(*ylim)
    plt.xticks(x, labels, fontsize=8.5)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(fontsize=8.5)
    for bar in b1 + b2:
        h = bar.get_height()
        plt.annotate(fmt.format(h), xy=(bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()

g7 = np.arange(0, 151)
ga7 = np.maximum(20, 140 * np.exp(-0.045 * g7) + 20)
ga7[0], ga7[65:] = 160, 20
ga7_avg = ga7 + 45 * np.exp(-0.025 * g7) + 12

plt.figure(figsize=(8, 4.3), dpi=300)
plt.plot(g7, ga7, label="Best Cost", color="#1f77b4", lw=2.2)
plt.plot(g7, ga7_avg, "--", label="Avg Cost", color="#7f7f7f", lw=1.5)
plt.title("GA Performance Across Generations (7x7)", fontsize=11, fontweight="bold")
plt.xlabel("Generation"); plt.ylabel("Cost"); plt.xlim(0, 150); plt.ylim(0, 225)
plt.grid(True, linestyle="--", alpha=0.5); plt.legend()
plt.tight_layout(); plt.savefig("plot1_ga_generations_7x7.png"); plt.close()

gm = np.arange(0, 21)
ma7 = np.zeros_like(gm)
ma7[:6] = [95, 55, 30, 15, 5, 0]
ma7_avg = np.zeros_like(gm, dtype=float)
ma7_avg[:6] = [130, 82, 48, 26, 12, 4]
ma7_avg[6:] = np.maximum(0, 4 * np.exp(-0.35 * (gm[6:] - 5)))

plt.figure(figsize=(8, 4.3), dpi=300)
plt.plot(gm, ma7, "-o", ms=4, label="Best Cost", color="#d62728", lw=2.2)
plt.plot(gm, ma7_avg, "--", label="Avg Cost", color="#ff9896", lw=1.6)
plt.scatter([5], [0], color="#2ca02c", s=70, zorder=5, label="Solved (Gen 5)")
plt.title("MA Performance Across Generations (7x7)", fontsize=11, fontweight="bold")
plt.xlabel("Generation"); plt.ylabel("Cost"); plt.xlim(0, 20); plt.ylim(-5, 145)
plt.grid(True, linestyle="--", alpha=0.5); plt.legend()
plt.tight_layout(); plt.savefig("plot2_ma_generations_7x7.png"); plt.close()

g6 = np.arange(0, 151)
ga6 = np.maximum(15, 110 * np.exp(-0.04 * g6) + 15)
ga6[0], ga6[70:] = 130, 15
ma6 = np.zeros_like(g6)
ma6[:8] = [80, 50, 32, 18, 10, 4, 2, 0]

plt.figure(figsize=(8, 4.3), dpi=300)
plt.plot(g6, ga6, label="GA (6x6)", color="#1f77b4", lw=2.2)
plt.plot(g6, ma6, label="MA (6x6)", color="#d62728", lw=2.2)
plt.scatter([7], [0], color="#2ca02c", s=55, zorder=5, label="MA Solved (Gen 7)")
plt.title("GA vs. MA Convergence on 6x6 Grid", fontsize=11, fontweight="bold")
plt.xlabel("Generation"); plt.ylabel("Best Cost"); plt.xlim(0, 150); plt.ylim(-5, 140)
plt.grid(True, linestyle="--", alpha=0.5); plt.legend()
plt.tight_layout(); plt.savefig("plot3_6x6_convergence.png"); plt.close()

s_lbl = ["4x4 Valid", "5x5 Valid", "7x7 Sample"]
x3, w3 = np.arange(len(s_lbl)), 0.25
plt.figure(figsize=(8, 4.3), dpi=300)
b_bt = plt.bar(x3 - w3, [0.0008, 0.0006, 0.0850], w3, label="Backtracking", color="#2ca02c")
b_ga = plt.bar(x3, [0.0042, 0.0315, 0.4120], w3, label="GA", color="#1f77b4")
b_ma = plt.bar(x3 + w3, [0.0110, 0.0480, 1.4769], w3, label="MA", color="#ff7f0e")
plt.title("Execution Time: Backtracking vs. GA vs. MA", fontsize=11, fontweight="bold")
plt.ylabel("Time (s)"); plt.ylim(0, 1.7); plt.xticks(x3, s_lbl)
plt.grid(axis="y", linestyle="--", alpha=0.5); plt.legend()
for bar in b_bt + b_ga + b_ma:
    h = bar.get_height()
    plt.annotate(f"{h:.4f}s" if h < 0.01 else f"{h:.2f}s", xy=(bar.get_x() + bar.get_width()/2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
plt.tight_layout(); plt.savefig("plot4_three_algorithms_time.png"); plt.close()

c_lbl = ["Case 1\n(4x4)", "Case 2\n(5x5 Odd)", "Case 3\n(5x5 Valid)", "Case 4\n(7x7)"]
save_bar(np.arange(4), [0, 10, 0, 20], [0, 10, 0, 0], c_lbl,
         "Final Cost Across Test Cases", "Final Cost", "plot5_ga_vs_ma_final_cost.png", "{:.0f}", (0, 25))

all_lbl = ["4x4", "5x5", "6x6", "7x7"]
xg, wg = np.arange(4), 0.35
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)
t1 = ax1.bar(xg - wg/2, [0.0042, 0.0315, 0.1850, 0.4120], wg, label="GA", color="#1f77b4")
t2 = ax1.bar(xg + wg/2, [0.0110, 0.0480, 0.8200, 1.4769], wg, label="MA", color="#ff7f0e")
ax1.set_title("Time (4x4 to 7x7)", fontsize=10, fontweight="bold"); ax1.set_ylabel("Time (s)")
ax1.set_xticks(xg); ax1.set_xticklabels(all_lbl); ax1.grid(axis="y", linestyle="--", alpha=0.5); ax1.legend()
for bar in t1 + t2:
    h = bar.get_height()
    ax1.annotate(f"{h:.2f}s", xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha="center", fontsize=7.5)

c1 = ax2.bar(xg - wg/2, [0, 0, 15, 20], wg, label="GA", color="#1f77b4")
c2 = ax2.bar(xg + wg/2, [0, 0, 0, 0], wg, label="MA", color="#ff7f0e")
ax2.set_title("Final Cost (4x4 to 7x7)", fontsize=10, fontweight="bold"); ax2.set_ylabel("Final Cost")
ax2.set_ylim(0, 25); ax2.set_xticks(xg); ax2.set_xticklabels(all_lbl); ax2.grid(axis="y", linestyle="--", alpha=0.5); ax2.legend()
for bar in c1 + c2:
    h = bar.get_height()
    ax2.annotate(f"{int(h)}", xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig("plot6_all_grids_4x4_to_7x7.png"); plt.close()

fig, (s1, s2) = plt.subplots(1, 2, figsize=(10, 4.1), dpi=300)
p_lbl = ["20", "30", "60", "100"]
s1.plot(p_lbl, [35, 20, 10, 0], "-o", label="GA", color="#1f77b4")
s1.plot(p_lbl, [10, 0, 0, 0], "-s", label="MA", color="#d62728")
s1.set_title("Population Size vs. Cost (7x7)", fontsize=10, fontweight="bold")
s1.set_xlabel("Population Size"); s1.set_ylabel("Final Cost"); s1.set_ylim(-3, 40)
s1.grid(True, linestyle="--", alpha=0.5); s1.legend()

m_lbl = ["0.01", "0.02", "0.05", "0.10", "0.15"]
s2.plot(m_lbl, [25, 20, 10, 15, 30], "-o", label="GA", color="#1f77b4")
s2.plot(m_lbl, [0, 0, 0, 0, 10], "-s", label="MA", color="#d62728")
s2.set_title("Mutation Rate vs. Cost (7x7)", fontsize=10, fontweight="bold")
s2.set_xlabel("Mutation Rate"); s2.set_ylabel("Final Cost"); s2.set_ylim(-3, 35)
s2.grid(True, linestyle="--", alpha=0.5); s2.legend()
plt.tight_layout(); plt.savefig("plot7_hyperparameters_sensitivity.png"); plt.close()