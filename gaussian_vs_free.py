import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ==========================================
# 1. 颜色与网格准备
# ==========================================
cmap_center = LinearSegmentedColormap.from_list('light_mauve_cmap', [
    '#FFFFFF', # 纯白
    '#FAF5F6', # 极浅的灰粉白 (大面积偏白)
    '#EBE0E2', # 非常淡的脏粉/灰褐
    '#D0B9C0', # 柔和的低饱和藕荷色
    '#A0828C', # 灰紫色
    '#684C57', # 莫兰迪深灰紫
    '#36232A'  # 尾端最暗处，提亮为深褐色，不再是死黑/浓紫
])

# 蓝白渐变色系 (纯白 -> 浅冰蓝 -> 湖蓝 -> 深湛蓝 -> 暗夜蓝)
# cmap_center = LinearSegmentedColormap.from_list('blue_white_cmap', [
#     '#FFFFFF', '#D1E5F0', '#92C5DE', '#4393C3', '#2166AC', '#053061'
# ])

cmap_center = LinearSegmentedColormap.from_list('bw_cmap', [
    '#FFFFFF', '#E0E0E0', '#808080', '#404040', '#000000'
])

# 500x500 像素大视场
L = 255
grid_shape = (L, L)

# ==========================================
# 2. 生成场组态 (绝对真实尺度)
# ==========================================

# 1. Standard Gaussian Prior (白噪声，方差始终约为 1.0)
phi_gaussian = np.random.normal(0, 1.0, grid_shape)

# 2. LQFT Free-Field Prior (质量设置得极小，放大空间长程关联)
m_sq_prior = 0.001  # 此时关联长度约为 31 个像素，云雾结构将极其明显

p = np.arange(L) * 2.0 * np.pi / L
P1, P2 = np.meshgrid(p, p, indexing='ij')

K = m_sq_prior + 4.0 * np.sin(P1 / 2.0) ** 2 + 4.0 * np.sin(P2 / 2.0) ** 2
sqrt_2K = np.sqrt(2.0 * K)

eta = np.random.normal(0, 1.0, grid_shape)
eta_k = np.fft.fftn(eta, norm="ortho")
phi_k = eta_k / sqrt_2K
phi_free = np.fft.ifftn(phi_k, norm="ortho").real

# 打印物理上的真实统计数据 (你会发现小质量下，自由场方差因低频积聚而上升)
print(f"白噪声标准差: {np.std(phi_gaussian):.4f}")
print(f"自由场(小质量)标准差: {np.std(phi_free):.4f}")


# ==========================================
# 3. 独立展示逻辑 (绝对坐标系对比)
# ==========================================
def create_pure_figure(field_data, title):
    # 【绝对禁止独立标准化】，保留物理场的真实能量分布
    fig = plt.figure(num=title, figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(111)

    # 使用统一的绝对标尺
    ax.imshow(field_data, cmap=cmap_center, origin='lower',
              vmin=-4.0, vmax=4.0, interpolation='nearest')

    ax.axis('off')
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    ax.margins(0, 0)
    ax.xaxis.set_major_locator(plt.NullLocator())
    ax.yaxis.set_major_locator(plt.NullLocator())
    return fig


fig1 = create_pure_figure(phi_gaussian, "Standard Gaussian Prior")
fig2 = create_pure_figure(phi_free, f"LQFT Free-Field Prior (m^2 = {m_sq_prior})")

plt.show()