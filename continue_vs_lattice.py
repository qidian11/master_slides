import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# 配置全局字体为经典 LaTeX 风格
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'
plt.rcParams['savefig.dpi'] = 500
plt.rcParams['figure.dpi'] = 150

# --- 1. 参数设置 ---
XY_RANGE = 22
SIGMA_MULTIMODAL = 3.5

# 手工调配的“绛紫-脏粉”渐变色系
colors = ['#EAD1D6', '#D5A7B4', '#B46D8C', '#7C3B61', '#26132A']
plum_cmap = LinearSegmentedColormap.from_list('plum_mauve', colors)

# --- 2. 独立生成两套不同密度的网格 ---
# 左图：连续曲面密度 (保持复古的粗旷网格块面感)
N_CONT = 100
x_c = np.linspace(-XY_RANGE, XY_RANGE, N_CONT)
y_c = np.linspace(-XY_RANGE, XY_RANGE, N_CONT)
Xc, Yc = np.meshgrid(x_c, y_c)

# 右图：离散格点密度
# 核心细节：使用 101 个点，刚好可以完美划分出 100x100 个网格区间
N_DISC = 101
x_d = np.linspace(-XY_RANGE, XY_RANGE, N_DISC)
y_d = np.linspace(-XY_RANGE, XY_RANGE, N_DISC)
Xd, Yd = np.meshgrid(x_d, y_d)


# --- 3. 计算 Z 值函数 ---
def generate_multimodal(X_grid, Y_grid, peaks, sigma):
    Z = np.zeros_like(X_grid)
    for center_x, center_y, weight in peaks:
        Z += weight * np.exp(-((X_grid - center_x) ** 2 + (Y_grid - center_y) ** 2) / (2 * sigma ** 2))
    return Z


# 演示用：近三峰 (高矮错落)
dist_close = 9.5
peaks_close = [
    (0, dist_close * np.sqrt(3) / 3, 1.0),
    (-dist_close / 2, -dist_close * np.sqrt(3) / 6, 0.7),
    (dist_close / 2, -dist_close * np.sqrt(3) / 6, 0.4)
]

Z_cont = generate_multimodal(Xc, Yc, peaks_close, SIGMA_MULTIMODAL)
Z_disc = generate_multimodal(Xd, Yd, peaks_close, SIGMA_MULTIMODAL)

z_max = np.max(Z_cont)
z_min = np.min(Z_cont)
bottom_z = -z_max * 0.5

# --- 4. 搭建 1x2 并排对比画板 ---
fig = plt.figure(figsize=(18, 8), facecolor='white')

# ==========================================
# 子图 1：连续曲面形态 (Continuous Surface)
# ==========================================
ax1 = fig.add_subplot(121, projection='3d')

# 顶部 3D 实体层
ax1.plot_surface(Xc, Yc, Z_cont, rstride=2, cstride=2, cmap=plum_cmap,
                 linewidth=0.3, edgecolor='white', antialiased=True, alpha=0.95)

# 底部 2D 连续等高线投影层
levels = np.linspace(z_min, z_max, 10)
ax1.contourf(Xc, Yc, Z_cont, zdir='z', offset=bottom_z, levels=levels, cmap=plum_cmap, alpha=0.8)

# 强行加入一个不可见的辅助点，确保左右两张图的 3D 空间大小被撑得一模一样，完美对齐
ax1.plot([XY_RANGE + 4], [-XY_RANGE - 4], [bottom_z], color='none')

ax1.set_zlim(bottom_z, z_max * 1.1)
ax1.set_box_aspect((1, 1, 0.4))
ax1.view_init(elev=10, azim=-50)
ax1.set_axis_off()

# ==========================================
# 子图 2：离散格点形态 (带标尺与数字)
# ==========================================
ax2 = fig.add_subplot(122, projection='3d')

# 1. 底部 10x10 的稀疏网格线 (rstride=10, 因为 N_DISC=101, 刚好画出 11 条线 = 10 个区块)
ax2.plot_wireframe(Xd, Yd, np.full_like(Z_disc, bottom_z),
                   rstride=10, cstride=10,
                   color='#D5A7B4', linewidth=0.5, alpha=0.6)

# 2. 底部的“点阵影子投影” (拍平在 bottom_z)
ax2.scatter(Xd.flatten(), Yd.flatten(), np.full_like(Z_disc.flatten(), bottom_z),
            c=Z_disc.flatten(), cmap=plum_cmap,
            s=4, alpha=0.15, edgecolors='none', depthshade=True)

# 3. 顶部的真实 100x100 离散格点散点群
ax2.scatter(Xd.flatten(), Yd.flatten(), Z_disc.flatten(),
            c=Z_disc.flatten(), cmap=plum_cmap,
            s=6, alpha=0.95, edgecolors='none', depthshade=True)

# ------------------------------------------
# 核心：添加最外围的坐标轴编号与间距标记 a
# ------------------------------------------
# 恰好对应 11 条网格线的坐标 (为确保 0 在最前方，X 轴倒序排列，Y 轴正序排列)
X_ticks = np.linspace(XY_RANGE, -XY_RANGE, 11)
Y_ticks = np.linspace(-XY_RANGE, XY_RANGE, 11)

# 0 只保留一个，放置在正前方的交界角点 (删去了 zdir='z')
ax2.text(XY_RANGE + 2, -XY_RANGE - 2, bottom_z, '0',
         color='#555555', ha='center', va='center', fontsize=11)

for i in range(1, 11):
    # X 轴前侧边缘的数字 1-10 (删去了 zdir='z')
    ax2.text(X_ticks[i], -XY_RANGE - 2, bottom_z, str(i),
             color='#555555', ha='center', va='center', fontsize=11)

    # Y 轴右侧边缘的数字 1-10 (删去了 zdir='z' 和 rotation=-90)
    ax2.text(XY_RANGE + 2, Y_ticks[i], bottom_z, str(i),
             color='#555555', ha='center', va='center', fontsize=11)

# 在前侧网格 1 和 2 之间，手工绘制间距标尺 a
x0, x1 = X_ticks[1], X_ticks[2]
y_line = -XY_RANGE - 4.5

# 画横线、两端竖挡板线
ax2.plot([x0, x1], [y_line-1, y_line-1], [bottom_z, bottom_z], color='#444444', lw=0.8)
ax2.plot([x0, x0], [y_line - 1.5, y_line - 0.5], [bottom_z, bottom_z], color='#444444', lw=0.8)
ax2.plot([x1, x1], [y_line - 1.5, y_line - 0.5], [bottom_z, bottom_z], color='#444444', lw=0.8)

# 画字母 a (删去了 zdir='z')
ax2.text((x0 + x1) / 2, y_line - 4.0, bottom_z, r'$a$',
         color='black', ha='center', va='center', fontsize=15)

ax2.plot([XY_RANGE + 4], [-XY_RANGE - 4], [bottom_z], color='none')

ax2.set_zlim(bottom_z, z_max * 1.1)
ax2.set_box_aspect((1, 1, 0.4))
ax2.view_init(elev=10, azim=-50)
ax2.set_axis_off()

# --- 5. 调整与保存 ---
plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.05)

filename = 'continuous_vs_discrete_academic_perfect.png'
print(f"正在保存带有标尺与标签的终极版学术对比图: {filename} ...")
plt.savefig(filename, dpi=500, bbox_inches='tight')

plt.show()