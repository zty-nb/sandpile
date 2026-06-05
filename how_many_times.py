import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from collections import deque
import time

# 顶刊标准的沙堆配色
COLORS = ['#FFFFFF', '#FCAE91', '#FB6A4A', '#DE2D26', '#A50F15']
CMAP = ListedColormap(COLORS)

def relax_sandpile(eta):
    """极速队列物理引擎"""
    L = eta.shape[0]
    queue = deque()
    
    for i in range(L):
        for j in range(L):
            if eta[i, j] >= 4:
                queue.append((i, j))

    while queue:
        i, j = queue.popleft()
        if eta[i, j] >= 4:
            topples = eta[i, j] // 4
            eta[i, j] %= 4
            
            for ni, nj in [(i-1, j), (i+1, j), (i, j-1), (i, j+1)]:
                if 0 <= ni < L and 0 <= nj < L:
                    eta[ni, nj] += topples
                    if eta[ni, nj] >= 4:
                        queue.append((ni, nj))
    return eta

def save_matrix_image(matrix, filename):
    # 保存无边框高清图
    plt.imsave(filename, matrix, cmap=CMAP, vmin=0, vmax=4)

if __name__ == '__main__':
    L = 101 # 使用 51x51 网格
    print(f"🚀 开始计算沙堆单位元 (网格: {L}x{L})，开启自动收敛检测...")
    start_time = time.time()

    # 1. 火种初始化
    C = np.zeros((L, L), dtype=int)
    C[0, :] += 1; C[-1, :] += 1
    C[:, 0] += 1; C[:, -1] += 1

    k = 0
    while True:
        k += 1
        # 记录上一代的状态 (必须用 .copy() 深拷贝)
        C_prev = C.copy()
        
        # 翻倍并物理崩塌
        C = relax_sandpile(C + C)
        
        # 保存这一代的图片
        save_matrix_image(C, f'identity_iter{k}.png')
        print(f"    -> 完成第 {k} 次翻倍迭代")

        # 【核心逻辑】：对比这一代和上一代是否一模一样
        if np.array_equal(C, C_prev):
            print("\n" + "="*50)
            print(f"✨ 见证奇迹！在第 {k} 次迭代时，图案彻底锁死！")
            print(f"   这意味着 C ⊕ C = C 已经成立，我们找到了绝对的单位元 e！")
            print("="*50 + "\n")
            break # 自动停机！

    print(f"🎉 算法圆满结束！共生成了 {k} 张演化图。总耗时: {time.time() - start_time:.2f} 秒")