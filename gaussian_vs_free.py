import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

# ==========================================
# 0. 沿用你的全局美术与字体配置
# ==========================================
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'
plt.rcParams['savefig.dpi'] = 500
plt.rcParams['figure.dpi'] = 150

# --- 1. 参数与网格设置 ---
XY_RANGE = 22
N_GRID = 100  # 网格密度

# 你的专属手工调配色系：“绛紫-脏粉”
colors = ['#EAD1D6', '#D5A7B4', '#B46D8C', '#7C3B61', '#26132A']
plum_cmap = LinearSegmentedColormap.from_list('plum_mauve', colors)

x = np.linspace(-XY_RANGE, XY_RANGE, N_GRID)
y = np.linspace(-XY_RANGE, XY_RANGE, N_GRID)
X, Y = np.meshgrid(x, y)

# ==========================================
# 2. 核心逻辑：生成两种截然不同的噪声 Z 值
# ==========================================

# 左图：理论高斯白噪声 (完全不相关、纯随机的尖锐毛刺)
# 为了视觉美观，将幅度限制在一个合适的范围
Z_gaussian = np.random.normal(0, 15, (N_GRID, N_GRID))

# 右图：真实自由场/空场预采样噪声 (包含物理结构的综合体)
Z_real = np.zeros((N_GRID, N_GRID))

# a. 基础底噪 (微弱的热噪声)
Z_real += np.random.normal(0, 4, (N_GRID, N_GRID))

# b. 低频空间偏移 (模拟传感器散热不均、环境低频声波/气流等导致的“云雾状”起伏)
low_freq = np.random.normal(0, 80, (N_GRID, N_GRID))
Z_real += gaussian_filter(low_freq, sigma=8)

# c. 固定模式/周期性干扰 (模拟 50Hz 工频或电路读取的微弱波纹)
# 在 X 轴方向加入微弱的正弦波纹
wave = np.sin(np.linspace(0, 8 * np.pi, N_GRID)) * 5
Z_real += wave

# d. 瞬态脉冲/热噪点 (极其尖锐的突变，模拟静电、坏点或瞬间爆音)
# 随机在几个位置生成极高或极低的峰值
num_spikes = 6
for _ in range(num_spikes):
    rx, ry = np.random.randint(5, N_GRID-5, 2)
    Z_real[rx, ry] += np.random.choice([-60, 80])

# --- 3. 统一 Z 轴范围，计算底部投影位置 ---
z_max = max(np.max(Z_gaussian), np.max(Z_real))
z_min = min(np.min(Z_gaussian), np.min(Z_real))
bottom_z = -z_max * 0.6  # 底部投影层的位置

# ==========================================
# 4. 搭建 1x2 画板并应用你的 3D 美术风格
# ==========================================
fig = plt.figure(figsize=(18, 8), facecolor='white')
fig.suptitle(r'\textbf{Gaussian White Noise vs. Real Pre-sampling Noise Topology}',
             fontsize=18, y=0.98)

# ------------------------------------------
# 子图 1：高斯白噪声 (纯随机曲面)
# ------------------------------------------
ax1 = fig.add_subplot(121, projection='3d')
ax1.set_title('Theoretical Gaussian Noise (Uncorrelated)', fontsize=14, pad=10)

# 顶部 3D 实体层 (因为高斯噪声极度尖锐，线宽调细以防糊成一团)
ax1.plot_surface(X, Y, Z_gaussian, rstride=1, cstride=1, cmap=plum_cmap,
                 linewidth=0.1, edgecolor='white', antialiased=True, alpha=0.8)

# 底部 2D 连续等高线投影层 (完美复刻你的阴影玩法)
levels_g = np.linspace(np.min(Z_gaussian), np.max(Z_gaussian), 15)
ax1.contourf(X, Y, Z_gaussian, zdir='z', offset=bottom_z, levels=levels_g, cmap=plum_cmap, alpha=0.6)

ax1.set_zlim(bottom_z, z_max * 1.1)
ax1.set_box_aspect((1, 1, 0.4))
ax1.view_init(elev=18, azim=-50)
ax1.set_axis_off()

# ------------------------------------------
# 子图 2：真实物理噪声 (带结构与脉冲的曲面)
# ------------------------------------------
ax2 = fig.add_subplot(122, projection='3d')
ax2.set_title('Real Free-field Noise (Low-freq bias, Ripples, Transients)', fontsize=14, pad=10)

# 顶部 3D 实体层
ax2.plot_surface(X, Y, Z_real, rstride=1, cstride=1, cmap=plum_cmap,
                 linewidth=0.2, edgecolor='white', antialiased=True, alpha=0.6)

# 底部 2D 连续等高线投影层
levels_r = np.linspace(np.min(Z_real), np.max(Z_real), 15)
ax2.contourf(X, Y, Z_real, zdir='z', offset=bottom_z, levels=levels_r, cmap=plum_cmap, alpha=0.6)

ax2.set_zlim(bottom_z, z_max * 1.1)
ax2.set_box_aspect((1, 1, 0.4))
ax2.view_init(elev=18, azim=-50)
ax2.set_axis_off()

# --- 5. 调整与保存 ---
plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, wspace=0.05)

filename = 'gaussian_vs_real_noise_plum_style.png'
print(f"正在以你的专属美术风格生成并保存对比图: {filename} ...")
plt.savefig(filename, dpi=500, bbox_inches='tight')

plt.show()