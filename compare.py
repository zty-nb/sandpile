import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from scipy.sparse import diags, kron, eye
from scipy.sparse.linalg import spsolve
import os

class ShibazakiOTBPerfect:
    def __init__(self):
        self.topple_kernel = np.array([[0, 1, 0], 
                                       [1,-4, 1], 
                                       [0, 1, 0]])

    def build_laplacian_matrix(self, n):
        main_diag = 2 * np.ones(n)   
        off_diag = -1 * np.ones(n - 1)
        L1D = diags([off_diag, main_diag, off_diag], [-1, 0, 1])
        I = eye(n)
        return (kron(I, L1D) + kron(L1D, I)).tocsr()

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

    def generate_identity_traditional(self, n):
        c = self.get_epsilon(n)
        while True:
            next_c = self.natural_stabilize(c + c)
            if np.array_equal(next_c, c):
                return c
            c = next_c

    def run_shibazaki_otb_strict(self, e_seed):
        n = e_seed.shape[0]
        target_size = n * 2
        
        L_A_n = self.build_laplacian_matrix(n) 
        H_n = spsolve(L_A_n, e_seed.flatten()).reshape((n, n))
        
        H_padded = np.zeros((n + 1, n + 1))
        H_padded[0:n, 0:n] = H_n
        
        H_guess = np.zeros((target_size, target_size))
        for x in range(target_size):
            for y in range(target_size):
                xf, xc = x // 2, (x + 1) // 2
                yf, yc = y // 2, (y + 1) // 2
                H_guess[x, y] = (H_padded[xf, yf] + H_padded[xf, yc] + 
                                 H_padded[xc, yf] + H_padded[xc, yc])
                                 
        H_int = np.round(H_guess).astype(int)
        
        L_A_2n = self.build_laplacian_matrix(target_size)
        c_guess_raw = L_A_2n.dot(H_int.flatten()).reshape((target_size, target_size))
        
        eps_large = self.get_epsilon(target_size)
        h = c_guess_raw.copy()
        otb_loops = 0
        
        while True:
            current = h + eps_large
            toppled = np.zeros_like(h, dtype=bool)
            
            while True:
                unstable = (current >= 4) & (~toppled)
                if not np.any(unstable):
                    break
                current += convolve2d(unstable.astype(int), self.topple_kernel, mode='same')
                toppled |= unstable
                
            otb_loops += 1
            if np.array_equal(current, h):
                print(f"      -> [OTB] 成功在第 {otb_loops} 轮收敛至代数不动点！")
                break
            h = current
            
        # 返回完美的单位元，以及原始的草稿 c_guess_raw
        return self.natural_stabilize(h), c_guess_raw


if __name__ == "__main__":
    solver = ShibazakiOTBPerfect()
    
    target_input = input("请输入你想生成的最终网格尺寸 n (建议输入偶数，如 16, 32): ")
    target_size = int(target_input)
    seed_size = target_size // 2 
    
    print(f"\n[1/4] 正在硬算 {target_size}x{target_size} 真实单位元...")
    identity_trad = solver.generate_identity_traditional(target_size)
    
    print(f"[2/4] 正在生成 {seed_size}x{seed_size} 种子并使用 OTB 映射...")
    e_seed = solver.generate_identity_traditional(seed_size)
    identity_otb, c_guess_raw = solver.run_shibazaki_otb_strict(e_seed)
    
    print("\n[3/4] 正在对猜测草稿进行强行物理崩塌 (Natural Stabilize)...")
    # 核心修改：让原始草稿也经历一次无限制的自然崩塌
    c_guess_stabilized = solver.natural_stabilize(c_guess_raw)
    
    print("\n[4/4] 正在导出图像并渲染弹窗...")
    
    cmap = plt.get_cmap('CMRmap', 4) 
    actual_filename = f"{target_size}x{target_size}_actual.png"
    guess_filename = f"{target_size}x{target_size}_guess.png"
    
    # 依然保留静默保存文件的功能，保存的是经过崩塌后的猜测图
    plt.imsave(actual_filename, identity_trad, cmap=cmap, vmin=0, vmax=3)
    plt.imsave(guess_filename, c_guess_stabilized, cmap=cmap, vmin=0, vmax=3)
    
    current_dir = os.getcwd()
    print("==================================================")
    print(" 🎉 任务完成！")
    print(f" 图片已自动保存至: {current_dir}")
    print(" -> 正在弹出预览窗口...")
    print("==================================================")

    # 创建一个大尺寸的可视化弹窗
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # 渲染左图
    axes[0].set_title(f"Actual Identity ({target_size}x{target_size})", fontsize=18, pad=15)
    axes[0].matshow(identity_trad, cmap=cmap, vmin=0, vmax=3)
    axes[0].axis('off')
    
    # 渲染右图：强行崩塌后的猜测图
    axes[1].set_title(f"Stabilized Guess ({target_size}x{target_size})", fontsize=18, pad=15)
    axes[1].matshow(c_guess_stabilized, cmap=cmap, vmin=0, vmax=3)
    axes[1].axis('off') 
    
    # 调整布局并直接显示
    plt.tight_layout()
    plt.show()