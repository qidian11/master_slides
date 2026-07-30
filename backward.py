import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize


# =========================================================
# 1. 参数设置
# =========================================================

# 网格密度
# 较高的网格密度可以改善等高线边缘质量
N_GRID = 700

# 坐标范围
XY_RANGE = 22.0

# 高斯峰标准差
SIGMA = 3.5


# =========================================================
# 2. 自定义渐变色
# =========================================================

# 当前生成分布 q：
# 浅粉色到深绛紫色
plum_cmap = LinearSegmentedColormap.from_list(
    'plum_mauve',
    [
        '#F6ECEF',
        '#E5C9D2',
        '#C994A7',
        '#A85F80',
        '#743653',
        '#26132A'
    ],
    N=256
)

# 目标分布 p：
# 浅蓝白到深科技蓝
blue_cmap = LinearSegmentedColormap.from_list(
    'tech_blue',
    [
        '#F4F8FF',
        '#D9E9FF',
        '#A9D0FF',
        '#68AAEF',
        '#337CCB',
        '#173A78'
    ],
    N=256
)


# =========================================================
# 3. 创建二维网格
# =========================================================

x = np.linspace(
    -XY_RANGE,
    XY_RANGE,
    N_GRID
)

y = np.linspace(
    -XY_RANGE,
    XY_RANGE,
    N_GRID
)

X, Y = np.meshgrid(x, y)


# =========================================================
# 4. 多峰高斯分布生成函数
# =========================================================

def generate_multimodal(X_grid, Y_grid, peaks, sigma):
    """
    生成二维高斯混合分布。

    peaks 中的每个元素格式为：
    (峰中心横坐标, 峰中心纵坐标, 峰权重)
    """

    Z = np.zeros_like(
        X_grid,
        dtype=float
    )

    for center_x, center_y, weight in peaks:

        distance_squared = (
            (X_grid - center_x) ** 2
            + (Y_grid - center_y) ** 2
        )

        Z += weight * np.exp(
            -distance_squared
            / (2.0 * sigma ** 2)
        )

    return Z


# =========================================================
# 5. 三角形峰位置生成函数
# =========================================================

def triangle_peaks(distance):
    """
    生成呈正三角形排列的三个峰。
    """

    return [
        (
            0.0,
            distance * np.sqrt(3.0) / 3.0,
            1.0
        ),
        (
            -distance / 2.0,
            -distance * np.sqrt(3.0) / 6.0,
            0.7
        ),
        (
            distance / 2.0,
            -distance * np.sqrt(3.0) / 6.0,
            0.4
        )
    ]


# =========================================================
# 6. 定义当前分布 q 和目标分布 p
# =========================================================

# 当前分布的峰距离中心较近
peaks_q = triangle_peaks(
    distance=9.5
)

# 目标分布的峰距离中心较远
peaks_p = triangle_peaks(
    distance=18.0
)


# =========================================================
# 7. 计算两个分布
# =========================================================

Z_q = generate_multimodal(
    X_grid=X,
    Y_grid=Y,
    peaks=peaks_q,
    sigma=SIGMA
)

Z_p = generate_multimodal(
    X_grid=X,
    Y_grid=Y,
    peaks=peaks_p,
    sigma=SIGMA
)


# =========================================================
# 8. 分别归一化
# =========================================================

Z_q = Z_q / Z_q.max()
Z_p = Z_p / Z_p.max()


# =========================================================
# 9. 将密度转换为平滑 RGBA 图像
# =========================================================

def density_to_rgba(
    density,
    colormap,
    threshold=0.025,
    max_alpha=1.0
):
    """
    将二维密度转换成 RGBA 图像。

    与 contourf 相比，这种方法不会产生多边形色带之间
    的白色接缝，并且可以配合 bicubic 插值得到平滑边缘。
    """

    normalization = Normalize(
        vmin=threshold,
        vmax=1.0,
        clip=True
    )

    # 根据密度生成渐变颜色
    rgba = colormap(
        normalization(density)
    )

    # 创建平滑透明度过渡
    alpha = np.clip(
        (density - threshold) / 0.10,
        0.0,
        1.0
    )

    rgba[..., 3] = alpha * max_alpha

    return rgba


# 蓝色目标分布
rgba_p = density_to_rgba(
    density=Z_p,
    colormap=blue_cmap,
    threshold=0.025,
    max_alpha=0.88
)

# 紫色当前分布
rgba_q = density_to_rgba(
    density=Z_q,
    colormap=plum_cmap,
    threshold=0.025,
    max_alpha=0.96
)


# =========================================================
# 10. 创建画布
# =========================================================

fig, ax = plt.subplots(
    figsize=(8.0, 5.0),
    dpi=180,
    facecolor='white'
)

ax.set_facecolor('white')

image_extent = (
    -XY_RANGE,
    XY_RANGE,
    -XY_RANGE,
    XY_RANGE
)


# =========================================================
# 11. 绘制目标分布 p
#     蓝色目标分布位于最底层
# =========================================================

ax.imshow(
    rgba_p,

    # 数组第一行对应坐标下方
    origin='lower',

    # 图像对应的实际坐标范围
    extent=image_extent,

    # 使用双三次插值改善边缘平滑度
    interpolation='bicubic',

    # 输出尺寸变化时重新采样
    resample=True,

    # 最底层
    zorder=1
)


# =========================================================
# 12. 绘制目标分布的渐变等高线
# =========================================================

p_contour_levels = [
    0.08,
    0.16,
    0.28,
    0.42,
    0.58,
    0.74,
    0.88
]

p_contour_colors = [
    '#DCEBFF',
    '#BDD9FC',
    '#91C0F4',
    '#65A4E5',
    '#3D83CF',
    '#2862AA',
    '#173A78'
]

p_contour_widths = [
    0.65,
    0.72,
    0.80,
    0.90,
    1.02,
    1.15,
    1.30
]

ax.contour(
    X,
    Y,
    Z_p,
    levels=p_contour_levels,
    colors=p_contour_colors,
    linewidths=p_contour_widths,
    antialiased=True,
    zorder=2
)


# =========================================================
# 13. 绘制当前分布 q
#     紫色当前分布位于蓝色目标分布上方
# =========================================================

ax.imshow(
    rgba_q,
    origin='lower',
    extent=image_extent,
    interpolation='bicubic',
    resample=True,
    zorder=3
)


# =========================================================
# 14. 绘制当前分布的渐变等高线
# =========================================================

q_contour_levels = [
    0.08,
    0.16,
    0.28,
    0.42,
    0.58,
    0.74,
    0.88
]

q_contour_colors = [
    '#E8D4DB',
    '#D7B4C0',
    '#C28EA1',
    '#A86682',
    '#86445F',
    '#5D2B48',
    '#26132A'
]

q_contour_widths = [
    0.65,
    0.72,
    0.80,
    0.90,
    1.02,
    1.15,
    1.30
]

ax.contour(
    X,
    Y,
    Z_q,
    levels=q_contour_levels,
    colors=q_contour_colors,
    linewidths=q_contour_widths,
    antialiased=True,
    zorder=4
)


# =========================================================
# 15. 绘制移动箭头
#     箭头位于所有图形的最上层
# =========================================================

for q_peak, p_peak in zip(peaks_q, peaks_p):

    q_x, q_y, _ = q_peak
    p_x, p_y, _ = p_peak

    ax.annotate(
        '',
        xy=(p_x, p_y),
        xytext=(q_x, q_y),

        arrowprops={
            'arrowstyle': '-|>',
            'color': '#F0445E',

            # 箭头线宽
            'lw': 2.4,

            # 箭头头部尺寸
            'mutation_scale': 17,

            # 避免箭头从峰值正中心开始
            'shrinkA': 10,

            # 避免箭头完全覆盖目标峰
            'shrinkB': 8,

            # 轻微弯曲
            'connectionstyle': 'arc3,rad=0.035',

            # 使用圆角改善箭头边缘
            'joinstyle': 'round',
            'capstyle': 'round'
        },

        zorder=5
    )


# =========================================================
# 添加中心峰值小圆圈
# 放在箭头代码之后、画面设置代码之前
# =========================================================

# 当前分布 q 的三个峰值坐标
q_peak_x = [peak[0] for peak in peaks_q]
q_peak_y = [peak[1] for peak in peaks_q]

# 紫色当前分布：深紫色实心圆
ax.scatter(
    q_peak_x,
    q_peak_y,
    s=34,
    facecolors='#26132A',
    edgecolors='#F6ECEF',
    linewidths=0,
    antialiased=True,
    zorder=6,
    alpha=0.8
)


# 目标分布 p 的三个峰值坐标
p_peak_x = [peak[0] for peak in peaks_p]
p_peak_y = [peak[1] for peak in peaks_p]

# 蓝色目标分布：浅蓝圆心、深蓝边框
ax.scatter(
    p_peak_x,
    p_peak_y,
    s=42,
    facecolors='#F4F8FF',
    edgecolors='#173A78',
    linewidths=0,
    antialiased=True,
    zorder=6,
    alpha=0.4
)


# =========================================================
# 16. 设置画面范围
# =========================================================

ax.set_xlim(
    -XY_RANGE,
    XY_RANGE
)

ax.set_ylim(
    -XY_RANGE,
    XY_RANGE
)

# 保持横纵坐标比例一致
# 防止圆形分布被拉伸成椭圆
ax.set_aspect(
    'equal',
    adjustable='box'
)

# 删除坐标轴、刻度、边框和所有文字
ax.axis('off')


# =========================================================
# 17. 删除外围空白
# =========================================================

fig.subplots_adjust(
    left=0,
    right=1,
    bottom=0,
    top=1
)


# =========================================================
# 18. 保存 600 DPI 高清图片
# =========================================================

output_filename = (
    'step4_training_objective_smooth.png'
)

fig.savefig(
    output_filename,
    dpi=600,
    bbox_inches='tight',
    pad_inches=0.0,
    facecolor='white',
    edgecolor='white',
    transparent=False
)

plt.show()