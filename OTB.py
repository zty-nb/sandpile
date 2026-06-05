import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from scipy.sparse import diags, kron, eye
from scipy.sparse.linalg import spsolve
from scipy.ndimage import zoom

class AbelianSandpileOTB:
    def __init__(self):
        # 定义拉普拉斯卷积核 (表示崩塌规则：中心-4，四周+1)
        self.topple_kernel = np.array([[0, 1, 0], 
                                       [1,-4, 1], 
                                       [0, 1, 0]])

    def build_laplacian_matrix(self, n):
        """构建 n x n 网格的严格拉普拉斯矩阵 L_A"""
        main_diag = 2 * np.ones(n)
        off_diag = -1 * np.ones(n - 1)
        L1D = diags([off_diag, main_diag, off_diag], [-1, 0, 1])
        I = eye(n)
        L2D = kron(I, L1D) + kron(L1D, I)
        return L2D.tocsr()

    def generate_exact_identity(self, n):
        """
        [新增功能]：传统倍增法 (Doubling Algorithm)
        用于计算微型网格 (如 16x16) 的绝对真实单位元，作为 OTB 算法的“种子”。
        """
        print(f"[*] 正在使用传统倍增法计算 {n}x{n} 的真实单位元种子...")
        
        # 1. 构造初始的 eps = \epsilon(A) (边缘为1，角落为2，内部为0)
        eps = np.zeros((n, n), dtype=int)
        eps[0, :] += 1
        eps[-1, :] += 1
        eps[:, 0] += 1
        eps[:, -1] += 1
        
        # 内部定义一个传统的自然稳定函数 (允许同一个点反复崩塌)
        def natural_stabilize(grid):
            curr = grid.copy()
            while np.any(curr >= 4):
                unstable = (curr >= 4).astype(int)
                curr += convolve2d(unstable, self.topple_kernel, mode='same')
            return curr

        # 2. 迭代倍增 (c_{k+1} = c_k + c_k)
        c = eps.copy()
        iteration = 0
        while True:
            iteration += 1
            next_c = natural_stabilize(c + c)
            
            # 如果翻倍后崩塌的结果和之前一模一样，说明已经收敛到真正的单位元！
            if np.array_equal(next_c, c):
                print(f"   -> 迭代收敛！在第 {iteration} 次倍增后找到了完美单位元。")
                return c
            c = next_c

    def step1_smooth(self, e_n):
        """第一步：平滑化。h_n = L_A^-1 * e_n"""
        print(f"[*] 正在使用逆拉普拉斯矩阵平滑化 {e_n.shape[0]}x{e_n.shape[0]} 网格...")
        n = e_n.shape[0]
        L_A = self.build_laplacian_matrix(n)
        e_flat = e_n.flatten()
        h_flat = spsolve(L_A, e_flat)
        return h_flat.reshape((n, n))

    def step2_stretch(self, h_n):
        """第二步：几何拉伸。将平滑的曲面长宽各放大 2 倍"""
        print("[*] 正在进行跨尺度几何插值拉伸...")
        return zoom(h_n, 2, order=1)

    def step3_roughen(self, h_2n):
        """第三步：粗糙化。e_guess = L_A * h_2n"""
        n2 = h_2n.shape[0]
        print(f"[*] 正在恢复 {n2}x{n2} 网格的粗糙沙堆猜测值...")
        L_A_2n = self.build_laplacian_matrix(n2)
        h_flat = h_2n.flatten()
        e_guess_flat = L_A_2n.dot(h_flat)
        return np.round(e_guess_flat).reshape((n2, n2)).astype(int)

    def step4_otb_fix(self, grid):
        """第四步：One-Time-Burning (OTB) 微调，抹平 O(n) 级微小误差"""
        print("[*] 启动 OTB 算法修补误差...")
        grid = np.where(grid < 0, 0, grid)
        
        iteration = 0
        while np.any(grid >= 4):
            unstable_mask = (grid >= 4).astype(int)
            grid += convolve2d(unstable_mask, self.topple_kernel, mode='same')
            iteration += 1
            if iteration % 100 == 0:
                print(f"   OTB 扫描轮次: {iteration}...")
                
        print(f"[*] 稳定完成！OTB 共执行了 {iteration} 轮。")
        return grid

    def visualize(self, e_n, h_n, e_2n):
        """画图函数：使用论文中常用的色彩映射"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 设置漂亮的沙堆配色 (0:空, 1:蓝, 2:黄, 3:红)
        # 这里使用 gist_stern 或者直接用 tab10 里的颜色来增强对比度
        cmap = plt.get_cmap('CMRmap', 4) 
        
        ax1 = axes[0]
        ax1.set_title("1. 真实单位元种子 (16x16)")
        mat1 = ax1.matshow(e_n, cmap=cmap, vmin=0, vmax=3)
        fig.colorbar(mat1, ax=ax1, ticks=[0,1,2,3], fraction=0.046, pad=0.04)

        ax2 = axes[1]
        ax2.set_title("2. L_A^-1 熨平后的山丘 (可拉伸)")
        mat2 = ax2.matshow(h_n, cmap='plasma')
        fig.colorbar(mat2, ax=ax2, fraction=0.046, pad=0.04)

        ax3 = axes[2]
        ax3.set_title("3. OTB 放大的完美单位元 (32x32)")
        mat3 = ax3.matshow(e_2n, cmap=cmap, vmin=0, vmax=3)
        fig.colorbar(mat3, ax=ax3, ticks=[0,1,2,3], fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.show()

# ==========================================
# 测试驱动代码
# ==========================================
if __name__ == "__main__":
    solver = AbelianSandpileOTB()
    
    # 1. 不再使用随机噪声！生成一个真实的 16x16 单位元种子
    e_small = solver.generate_exact_identity(16)
    
    # 2. 跑一遍 OTB 四步曲，将其放大到 32x32
    h_smooth = solver.step1_smooth(e_small)         # 1. 变平滑
    h_large = solver.step2_stretch(h_smooth)        # 2. 拉伸到 32x32
    e_guess = solver.step3_roughen(h_large)         # 3. 变粗糙
    e_final = solver.step4_otb_fix(e_guess)         # 4. OTB 抹平误差
    
    # 3. 渲染最终的奇迹
    solver.visualize(e_small, h_smooth, e_final)