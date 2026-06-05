import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 绘图配置
# ==========================================
# 顶刊配色：红（输出箭头）、蓝（输入箭头）、黑（节点/网格）
COLOR_OUT = '#DE2D26'  # 深红
COLOR_IN = '#3182BD'   # 深蓝
COLOR_GRID = 'white'   # 黑底白字

def draw_f_lattice(filename='f_lattice.png'):
    print(f"🚀 开始绘制 F-网格原理图...")

    # 创建黑底图形
    fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')

    # 定义网格点（3x3，展示中心节点及其邻居）
    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])
    X, Y = np.meshgrid(x, y)

    # 1. 绘制背景网格线
    for xi in x:
        ax.axvline(xi, color=COLOR_GRID, linestyle='-', linewidth=1, alpha=0.3, zorder=1)
    for yi in y:
        ax.axhline(yi, color=COLOR_GRID, linestyle='-', linewidth=1, alpha=0.3, zorder=1)

    # 2. 绘制节点
    ax.scatter(X, Y, color=COLOR_GRID, s=150, zorder=2)
    # 突出中心节点 (1,1)
    ax.scatter(1, 1, color=COLOR_GRID, s=400, edgecolors=COLOR_GRID, linewidth=2, zorder=3)
    ax.text(1, 1, 'v', color='black', fontsize=16, fontweight='bold', ha='center', va='center', zorder=4)

    # 3. 绘制核心：F-网格的有向箭头 (展示节点 v 的输入和输出)
    arrow_props_out = dict(color=COLOR_OUT, linewidth=4, head_width=0.15, head_length=0.2, zorder=5)
    arrow_props_in = dict(color=COLOR_IN, linewidth=4, head_width=0.15, head_length=0.2, zorder=5)

    # --- 输出箭头 (Toppling directions from v) ---
    # v (1,1) -> 右 (2,1)
    ax.arrow(1.1, 1, 0.6, 0, **arrow_props_out)
    # v (1,1) -> 上 (1,2)
    ax.arrow(1, 1.1, 0, 0.6, **arrow_props_out)

    # --- 输入箭头 (Incoming edges to v) ---
    # 左 (0,1) -> v (1,1)
    ax.arrow(0.1, 1, 0.6, 0, **arrow_props_in)
    # 下 (1,0) -> v (1,1)
    ax.arrow(1, 0.1, 0, 0.6, **arrow_props_in)

    # 4. 添加标注文字 (支持 LaTeX)
    text_offset = 0.25
    # 输入标注
    ax.text(0.5, 1 + text_offset, r'In $e_{x}$', color=COLOR_IN, fontsize=14, fontweight='bold', ha='center')
    ax.text(1 - text_offset, 0.5, r'In $e_{y}$', color=COLOR_IN, fontsize=14, fontweight='bold', va='center', rotation=90)
    # 输出标注
    ax.text(1.5, 1 + text_offset, r'Out $e_{x}$', color=COLOR_OUT, fontsize=14, fontweight='bold', ha='center')
    ax.text(1 + text_offset, 1.5, r'Out $e_{y}$', color=COLOR_OUT, fontsize=14, fontweight='bold', va='center', rotation=90)

    # 突出中心节点的局部规则说明
    rect = plt.Rectangle((0.7, 0.7), 0.6, 0.6, linewidth=2, edgecolor=COLOR_GRID, facecolor='none', linestyle='--', alpha=0.5, zorder=0)
    ax.add_patch(rect)
    ax.text(1, 0.6, 'Broken $Z_4$ Symmetry', color=COLOR_GRID, fontsize=12, style='italic', ha='center', alpha=0.7)

    # 坐标轴设置
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 2.5)
    ax.set_aspect('equal')
    ax.axis('off') # 隐藏所有坐标轴

    # 保存图片
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', pad_inches=0, facecolor='black')
    print(f"🎉 F-网格原理图已生成并保存为: {filename}")
    plt.close()

if __name__ == '__main__':
    draw_f_lattice()