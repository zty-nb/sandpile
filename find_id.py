import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

class SandpileTraditional:
    def __init__(self):
        self.topple_kernel = np.array([[0, 1, 0], 
                                       [1,-4, 1], 
                                       [0, 1, 0]])

    def get_epsilon(self, n):
        eps = np.zeros((n, n), dtype=int) 
        eps[0, :] += 1
        eps[-1, :] += 1
        eps[:, 0] += 1
        eps[:, -1] += 1
        return eps

    def natural_stabilize(self, grid):
        curr = grid.copy()
        while np.any(curr >= 4):
            unstable = (curr >= 4).astype(int)
            curr += convolve2d(unstable, self.topple_kernel, mode='same')
        return curr

    def generate_identity(self, n):
        c = self.get_epsilon(n)
        while True:
            next_c = self.natural_stabilize(c + c)
            if np.array_equal(next_c, c):
                return c
            c = next_c

def plot_sandpile_numbers_only(grid, title="Sandpile Identity"):
    n = grid.shape[0]
    
    # 动态调整字体大小，防止 n 变大时数字挤在一起
    font_size = max(6, 400 // n)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 画一个纯白色的背景底图
# 画一个纯白色的背景底图 (0 在 binary 中是白色)
    ax.imshow(np.zeros_like(grid), cmap='binary', vmin=0, vmax=1)
    
    # 遍历矩阵，在每个格子的中心写上数字
    for (i, j), val in np.ndenumerate(grid):
        ax.text(j, i, str(val), ha='center', va='center', 
                color='black', fontsize=font_size, fontweight='bold')
    
    # 设置细线网格
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=1.5)
    ax.tick_params(which="minor", size=0)
    
    # 隐藏坐标轴上的刻度数字
    ax.set_xticks([])
    ax.set_yticks([])
    
    plt.title(f"{title} (n={n})", pad=20, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    solver = SandpileTraditional()
    
    # 设置网格大小，建议保持在 25 以下，否则数字会太小看不清
    n = 3 
    
    print(f"⏳ 正在使用传统方法硬算 n={n} 的单位元，请稍候...")
    identity_matrix = solver.generate_identity(n)
    
    print("✅ 计算完成！正在生成纯数字可视化图表...")
    plot_sandpile_numbers_only(identity_matrix, title="Traditional Identity Matrix")