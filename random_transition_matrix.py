import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

# 3. 创建完整的 DataFrame
states = [f"State {i+1}" for i in range(n)]
df_full = pd.DataFrame(P, index=states, columns=states)

# --- 新增：将完整的矩阵 print 到控制台/打印台 ---
print("=" * 80)
print("Complete Markov Transition Probability Matrix (12x12):")
print("=" * 80)
# 设置 pandas 打印时显示所有列，不省略
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
# 格式化输出，保留三位小数
print(df_full.to_string(float_format=lambda x: "{:.3f}".format(x)))
print("=" * 80)

# 4. 绘制完整的 12x12 热力图
plt.rcParams['font.family'] = 'sans-serif'

fig, ax = plt.subplots(figsize=(14, 12), dpi=300)

sns.heatmap(
    df_full,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    square=True,
    linewidths=0.5,
    linecolor="white",
    cbar_kws={
        "label":"Transition Probability",
        "shrink":0.85,
        "aspect":30,
        "pad":0.02
    },
    annot_kws={
        "size":10,
        "color":"black"
    },
    ax=ax
)

ax.set_title(
    "Markov Transition Probability Matrix (12×12)",
    fontsize=18,
    fontweight="bold",
    pad=20
)

ax.set_xlabel("Next State ($t+1$)", fontsize=15, fontweight="bold")
ax.set_ylabel("Current State ($t$)", fontsize=15, fontweight="bold")

plt.xticks(rotation=45, ha="right", fontsize=11)
plt.yticks(rotation=0, fontsize=11)

plt.tight_layout()

plt.show()

plt.savefig(
    "transition_matrix_full.png",
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.2
)