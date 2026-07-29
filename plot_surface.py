import numpy as np
import matplotlib
matplotlib.use('TkAgg') # 强制使用 Tkinter 交互式弹窗后端
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# 配置全局字体为经典 LaTeX 风格
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'

# 【新增这一行！】强制让弹窗里的“保存”按钮也使用超高分辨率（300甚至600都可以）
plt.rcParams['savefig.dpi'] = 500

# --- 1. 参数设置 ---
N_GRID = 60  # 60x60 的网格密度，完美复刻原图的网格大小
XY_RANGE = 22
SIGMA_SINGLE = 4.5
SIGMA_MULTIMODAL = 3.5

# 【核心色彩】手工调配脏粉-绛紫渐变色系，还原原图的优雅质感
colors = ['#EAD1D6', '#D5A7B4', '#B46D8C', '#7C3B61', '#26132A']
plum_cmap = LinearSegmentedColormap.from_list('plum_mauve', colors)

# --- 2. 生成网格数据 ---
x = np.linspace(-XY_RANGE, XY_RANGE, N_GRID)
y = np.linspace(-XY_RANGE, XY_RANGE, N_GRID)
X, Y = np.meshgrid(x, y)

# --- 3. 计算 Z 值 ---
# 图 1: 单峰
Z_single = np.exp(-(X ** 2 + Y ** 2) / (2 * SIGMA_SINGLE ** 2))


# 辅助函数：支持不同权重的高低错落多峰
def generate_multimodal(X_grid, Y_grid, peaks, sigma):
    Z = np.zeros_like(X_grid)
    for center_x, center_y, weight in peaks:
        Z += weight * np.exp(-((X_grid - center_x) ** 2 + (Y_grid - center_y) ** 2) / (2 * sigma ** 2))
    return Z


# 图 2: 三峰 (近，距离 9.5，高度比例 1 : 0.7 : 0.4)
dist_close = 9.5
peaks_close = [
    (0, dist_close * np.sqrt(3) / 3, 1.0),
    (-dist_close / 2, -dist_close * np.sqrt(3) / 6, 0.7),
    (dist_close / 2, -dist_close * np.sqrt(3) / 6, 0.4)
]
Z_trimodal_close = generate_multimodal(X, Y, peaks_close, SIGMA_MULTIMODAL)

# 图 3: 三峰 (远，距离 13.0，高度比例 1 : 0.7 : 0.4)
dist_far = 13.0
peaks_far = [
    (0, dist_far * np.sqrt(3) / 3, 1.0),
    (-dist_far / 2, -dist_far * np.sqrt(3) / 6, 0.7),
    (dist_far / 2, -dist_far * np.sqrt(3) / 6, 0.4)
]
Z_trimodal_far = generate_multimodal(X, Y, peaks_far, SIGMA_MULTIMODAL)


# --- 4. 核心绘图函数 ---
def create_art_figure(X, Y, Z, label_text, filename):
    # 创建画布
    fig = plt.figure(figsize=(10, 8), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')

    z_max = np.max(Z)
    z_min = np.min(Z)

    # 设置底部投影层的深度
    bottom_z = -z_max * 0.6

    # 1. 顶部 3D 实体层
    # linewidth=0.3, edgecolor='white' 完美呈现经典的网格分块感
    ax.plot_surface(X, Y, Z, rstride=1, cstride=1, cmap=plum_cmap,
                    linewidth=0.3, edgecolor='white', antialiased=True, alpha=0.95)

    # 2. 底部 2D 投影层
    # 使用 contourf 原生自带的阶梯式等高线填充，生成自然的水波纹离散区块
    levels = np.linspace(z_min, z_max, 10)
    ax.contourf(X, Y, Z, zdir='z', offset=bottom_z, levels=levels, cmap=plum_cmap, alpha=0.8)

    # 3. 视角与比例控制
    ax.set_zlim(bottom_z, z_max * 1.1)
    # 强制 Z 轴被压缩到 0.4 的比例，达到“矮胖”的效果
    ax.set_box_aspect((1, 1, 0.4))
    # 设置经典的 45 度角斜侧俯视视角
    ax.view_init(elev=10, azim=-50)

    # 彻底关闭所有的轴、刻度和背景面板
    ax.set_axis_off()

    # 4. 2D 绝对坐标添加 LaTeX 公式标签
    if label_text:
        # x=0.15, y=0.75 为相对画布的二维坐标
        fig.text(0.15, 0.75, label_text, fontsize=50, color='black')

    # 消除周围留白
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # 自动保存为 300 DPI 超清图片
    print(f"正在保存图片: {filename} ...")
    plt.savefig(filename, dpi=300, bbox_inches='tight', transparent=False)

    # 弹出交互式窗口
    plt.show()


# --- 5. 生成并展示图表 ---

# 图 1：单峰
create_art_figure(X, Y, Z_single, r'$r(z)$', 'fig1_single_gaussian_mpl.png')

# 图 2：三峰 (距离 9.5，无标签)
create_art_figure(X, Y, Z_trimodal_close, '', 'fig2_trimodal_close_mpl.png')

# 图 3：三峰 (距离 13.0，带公式)
create_art_figure(X, Y, Z_trimodal_far, r'$q_{\theta}(\phi)$', 'fig3_trimodal_far_mpl.png')