import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

# ==========================================
# 1. 颜色与网格准备 (高明度/低饱和的灰粉偏白版本)
# ==========================================
cmap_center = LinearSegmentedColormap.from_list('light_mauve_cmap', [
    '#FFFFFF', '#FAF5F6', '#EBE0E2', '#D0B9C0', '#A0828C', '#684C57', '#36232A'
])

L = 500
grid_shape = (L, L)

# ==========================================
# 2. 生成场组态 (真实尺度)
# ==========================================
# 1. Standard Gaussian Prior
phi_gaussian = np.random.normal(0, 1.0, grid_shape)

# 2. LQFT Free-Field Prior (小质量)
m_sq_prior = 0.001
p = np.arange(L) * 2.0 * np.pi / L
P1, P2 = np.meshgrid(p, p, indexing='ij')
K = m_sq_prior + 4.0 * np.sin(P1 / 2.0) ** 2 + 4.0 * np.sin(P2 / 2.0) ** 2
sqrt_2K = np.sqrt(2.0 * K)

eta = np.random.normal(0, 1.0, grid_shape)
eta_k = np.fft.fftn(eta, norm="ortho")
phi_k = eta_k / sqrt_2K
phi_free = np.fft.ifftn(phi_k, norm="ortho").real

# ==========================================
# 3. 对两个场进行高斯模糊 (低通滤波)
# ==========================================
# sigma=3.0 表示模糊半径约为 3 个晶格像素
sigma_blur = 3.0
phi_gaussian_blurred = gaussian_filter(phi_gaussian, sigma=sigma_blur)
phi_free_blurred = gaussian_filter(phi_free, sigma=sigma_blur)

# 打印方差崩塌现象！
print(f"【模糊前】白噪声 std: {np.std(phi_gaussian):.4f}, 自由场 std: {np.std(phi_free):.4f}")
print(f"【模糊后】白噪声 std: {np.std(phi_gaussian_blurred):.4f}, 自由场 std: {np.std(phi_free_blurred):.4f}")


# ==========================================
# 4. 独立展示逻辑 (绝对坐标系对比)
# ==========================================
def create_pure_figure(field_data, title):
    fig = plt.figure(num=title, figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(111)

    # 为了能勉强看清模糊后的白噪声，将标尺略微缩放到 [-2.0, 2.0]
    ax.imshow(field_data, cmap=cmap_center, origin='lower',
              vmin=-2.0, vmax=2.0, interpolation='nearest')

    ax.axis('off')
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    ax.margins(0, 0)
    ax.xaxis.set_major_locator(plt.NullLocator())
    ax.yaxis.set_major_locator(plt.NullLocator())
    return fig


fig1 = create_pure_figure(phi_gaussian_blurred, f"Blurred Gaussian (sigma={sigma_blur})")
fig2 = create_pure_figure(phi_free_blurred, f"Blurred Free-Field (m^2={m_sq_prior}, sigma={sigma_blur})")

plt.show()