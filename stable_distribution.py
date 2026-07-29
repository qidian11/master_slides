import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# 1. 固定随机种子，确保生成的概率矩阵完全一致
np.random.seed(42)

# 2. 生成 12x12 随机基础矩阵并调整为非对称矩阵
n = 12
P = np.random.rand(n, n)

for i in range(n):
    P[i, i] *= 2.5
P[0, 11] *= 3.0
P[11, 0] *= 0.1
P[6, 2] *= 4.0
P[3, 8] *= 3.5
P[10, 5] *= 2.0

# 按行归一化，确保每行和为 1
P = P / P.sum(axis=1, keepdims=True)

# =====================================
# 参数
# =====================================
N_DICE = 10000      # 骰子数量
STEPS = 20          # 动画步数

# =====================================
# 初始状态
# 所有骰子从 State1 出发
# =====================================
dice = np.zeros(N_DICE, dtype=int)

# 理论分布
pi = np.zeros(n)
pi[0] = 1.0

mc_history = []
theory_history = []

# =====================================
# Monte Carlo + 理论同步演化
# =====================================
for step in range(STEPS + 1):

    # Monte Carlo统计
    counts = np.bincount(dice, minlength=n)
    mc_history.append(counts / N_DICE)

    # 理论分布
    theory_history.append(pi.copy())

    # ---------- 更新到下一步 ----------
    if step < STEPS:

        new_dice = np.empty_like(dice)

        # 按当前状态批量采样，速度远快于逐骰子循环
        for s in range(n):

            idx = np.where(dice == s)[0]

            if len(idx) > 0:
                new_dice[idx] = np.random.choice(
                    n,
                    size=len(idx),
                    p=P[s]
                )

        dice = new_dice

        # 理论更新
        pi = pi @ P

mc_history = np.array(mc_history)
theory_history = np.array(theory_history)

# =====================================
# 绘图
# =====================================
fig, ax = plt.subplots(figsize=(10, 6), dpi=200)

x = np.arange(1, n + 1)

bars = ax.bar(
    x,
    mc_history[0],
    width=0.65,
    color="royalblue",
    alpha=0.75,
    label="Monte Carlo (10000 dice)"
)

line, = ax.plot(
    x,
    theory_history[0],
    "-o",
    color="crimson",
    linewidth=2.5,
    markersize=5,
    label="Theory"
)

ax.set_ylim(0, max(mc_history.max(), theory_history.max()) * 1.15)

ax.set_xlabel("State", fontsize=12)
ax.set_ylabel("Probability", fontsize=12)

title = ax.set_title("")

ax.legend()


# =====================================
# 更新动画
# =====================================
def update(frame):

    mc = mc_history[frame]
    theory = theory_history[frame]

    # 更新柱子
    for bar, h in zip(bars, mc):
        bar.set_height(h)

    # 更新理论曲线
    line.set_ydata(theory)

    # Total Variation Distance
    tvd = 0.5 * np.sum(np.abs(mc - theory))

    title.set_text(
        f"Step = {frame}    TVD = {tvd:.5f}"
    )

    return (*bars, line)


ani = FuncAnimation(
    fig,
    update,
    frames=STEPS + 1,
    interval=1000,
    blit=True
)

# =====================================
# 保存GIF
# =====================================
ani.save(
    "markov_convergence.gif",
    writer="pillow",
    fps=5
)

plt.show()