import numpy as np
import pyvista as pv

# -----------------------------
# 创建十二面体
# -----------------------------
mesh = pv.Dodecahedron()

# -----------------------------
# 淡色系颜色（Pastel）
# -----------------------------
colors = [
    "#F8D7DA",
    "#FDEBD0",
    "#FCF3CF",
    "#D5F5E3",
    "#D6EAF8",
    "#EBDEF0",
    "#FADBD8",
    "#D4EFDF",
    "#D6DBDF",
    "#F9E79F",
    "#AED6F1",
    "#A9DFBF",
]

# 给每个面一个编号
mesh.cell_data["id"] = np.arange(mesh.n_cells)

plotter = pv.Plotter(window_size=(1200, 1200))
plotter.set_background("white")

# 每个面单独画，方便设置颜色
for i in range(mesh.n_cells):
    cell = mesh.extract_cells(i)

    plotter.add_mesh(
        cell,
        color=colors[i],
        smooth_shading=True,
        show_edges=True,
        edge_color="gray",
        line_width=1.5,
    )

# -----------------------------
# 在每个面中心写数字
# -----------------------------
centers = mesh.cell_centers().points

for i, c in enumerate(centers):
    plotter.add_point_labels(
        c.reshape(1, 3),
        [str(i + 1)],
        font_size=24,
        text_color="black",
        point_size=0,
        shape=None,
        always_visible=True,
    )

plotter.camera_position = "iso"

plotter.show()