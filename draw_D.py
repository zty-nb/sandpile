import numpy as np
import sympy as sp
from scipy.signal import convolve2d
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import time
import math
from functools import reduce

class SandpileFractalExplorer:
    def __init__(self, n):
        self.n = n
        self.topple_kernel = np.array([[0, 1, 0], 
                                       [1,-4, 1], 
                                       [0, 1, 0]])
        # 定义沙堆专用高级色盘 (0:黑, 1:紫, 2:橙, 3:黄)
        self.cmap = plt.get_cmap('magma')
        self.norm = mcolors.Normalize(vmin=0, vmax=3)

    # ==========================================
    # 物理引擎模块
    # ==========================================
    def natural_stabilize(self, grid):
        curr = grid.copy()
        while np.any(curr >= 4):
            unstable = (curr >= 4).astype(int)
            curr += convolve2d(unstable, self.topple_kernel, mode='same')
        return curr

    def get_epsilon(self):
        eps = np.zeros((self.n, self.n), dtype=int) 
        eps[0, :] += 1; eps[-1, :] += 1
        eps[:, 0] += 1; eps[:, -1] += 1
        return eps

    def generate_identity(self):
        print(f"⏳ 正在计算 {self.n}x{self.n} 的单位元 e_n ...")
        c = self.get_epsilon()
        while True:
            next_c = self.natural_stabilize(c + c)
            if np.array_equal(next_c, c):
                return c
            c = next_c

    # ==========================================
    # 代数求 D 模块 (最小公倍数法)
    # ==========================================
    def find_order_algebraic(self):
        print(f"📐 正在使用代数降维法计算群阶数 D ...")
        N = self.n * self.n
        L = np.zeros((N, N), dtype=int)
        for i in range(self.n):
            for j in range(self.n):
                idx = i * self.n + j
                L[idx, idx] = 4
                if i > 0: L[idx, (i-1)*self.n + j] = -1
                if i < self.n-1: L[idx, (i+1)*self.n + j] = -1
                if j > 0: L[idx, i*self.n + (j-1)] = -1
                if j < self.n-1: L[idx, i*self.n + (j+1)] = -1
        
        L_A_sym = sp.Matrix(L)
        A_sym = sp.ones(N, 1)
        H_sym = L_A_sym.LUsolve(A_sym)
        denominators = [val.q for val in H_sym]
        D = reduce(math.lcm, denominators)
        print(f"✅ 瞬间算出 D = {D}")
        return int(D)

    # ==========================================
    # 核心算法：沙堆快速幂 (Binary Exponentiation)
    # ==========================================
    def fast_power(self, target_k, e_n):
        """用快速幂计算 A 的 target_k 次方"""
        result = e_n.copy() # 购物车，初始为沙堆的“零”
        base = np.ones((self.n, self.n), dtype=int) # 流水线材料，从 A 开始
        current_k = target_k
        
        while current_k > 0:
            if current_k % 2 == 1:
                result = self.natural_stabilize(result + base)
            base = self.natural_stabilize(base + base)
            current_k //= 2
            
        return result

    # ==========================================
    # 绘图与保存模块
    # ==========================================
    def plot_and_save(self, images_dict, D):
        num_plots = len(images_dict)
        
        # 核心修改：智能动态计算完美的行列排版
        if num_plots == 4:
            cols = 2
            rows = 2
        elif num_plots <= 3:
            cols = num_plots
            rows = 1
        else:
            cols = 3
            rows = math.ceil(num_plots / cols)
            
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
        
        # 防止只有1张图时 axes 不是数组导致的报错
        if num_plots == 1:
            axes = np.array([axes])
        else:
            axes = axes.flatten() # 展平方便遍历
        
        fig.suptitle(f"n={self.n}, D={D}", 
                     fontsize=24, fontweight='bold', y=0.98 if rows > 1 else 1.05)
        
        for idx, (title, grid) in enumerate(images_dict.items()):
            ax = axes[idx]
            im = ax.imshow(grid, cmap=self.cmap, norm=self.norm)
            ax.set_title(title, fontsize=16, pad=10)
            ax.axis('off')
            
            # 如果 n <= 15，把具体数字也标上去
            if self.n <= 15:
                for i in range(self.n):
                    for j in range(self.n):
                        color = 'white' if grid[i, j] < 2 else 'black'
                        ax.text(j, i, str(grid[i, j]), ha='center', va='center', 
                                color=color, fontsize=10, fontweight='bold')
        
        # 隐藏多余的空白子图
        for i in range(num_plots, len(axes)):
            axes[i].axis('off')
            
        plt.tight_layout(rect=[0, 0, 1, 0.95]) # 给大标题留出空间
        filename = f"sandpile_fractals_n{self.n}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"🎉 绘图完成！已保存为: {filename}")
        plt.show()

# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    n = 2  # 💡 你可以尝试 8, 10, 12... (n越大计算D时解方程越慢，但快速幂画图依然极速)
    
    print("="*50)
    print(f"🚀 启动高阶碎形探索 (n={n})")
    print("="*50)
    
    explorer = SandpileFractalExplorer(n)
    t0 = time.time()
    
    # 1. 算 e_n 和 D
    e_n = explorer.generate_identity()
    D = explorer.find_order_algebraic()
    
    # 2. 确定要计算的 K 值 (严格要求 D 能被 2 的幂完美整除)
    k_values = []
    power = 1
    while True:
        k = 2 ** power
        # 核心修改：如果 D 无法被 k 整除，说明已经到达完美拆分的极限，直接退出
        if D % k != 0:
            break
            
        k_values.append(k)
        power += 1
        
        # 为了防止特殊情况下图片太多，最多取前 8 个
        if len(k_values) >= 8: 
            break
            
    images_dict = {}


    # 4. 最后把单位元 e_n 也加进字典，作为对比终点
    images_dict["Identity e_n (A^D)"] = e_n
    
    # 3. 用快速幂计算所有的 A^(D/k)
    for k in k_values:
        target_power = D // k
        if target_power == 0:
            continue
        print(f"⚡ 正在用快速幂计算 A^{target_power} (即 D/{k}) ...")
        grid = explorer.fast_power(target_power, e_n)
        images_dict[f"A^(D/{k}) = A^{target_power}"] = grid
        
    
    # 5. 画图并保存
    print(f"\n🎨 开始绘制组合拼图并保存...")
    explorer.plot_and_save(images_dict, D)
    
    print(f"⏱️ 全流程总耗时: {time.time() - t0:.3f} 秒")
    print("="*50)