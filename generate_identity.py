import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from collections import deque
import time

# 定义顶刊标准的沙堆配色 (0: White, 1: Light Red, 2: Red, 3: Dark Red, 4: Black)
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
    # 保存无边框高清纯净图
    plt.imsave(filename, matrix, cmap=CMAP, vmin=0, vmax=4)

if __name__ == '__main__':
    L = 51 # 使用 51x51 网格，兼顾清晰度与计算速度
    total_frames = 12 # 你要求的生成12张图
    
    print(f"🚀 开始生成 12 帧沙堆单位元演化 (网格: {L}x{L})...")
    start_time = time.time()

    # 1. 火种初始化
    C = np.zeros((L, L), dtype=int)
    C[0, :] += 1; C[-1, :] += 1
    C[:, 0] += 1; C[:, -1] += 1

    # 2. 连续跑 12 次翻倍迭代
    for k in range(1, total_frames + 1):
        # 翻倍并在物理引擎中崩塌撫平
        C = relax_sandpile(C + C)
        # 保存这一代的图片，名字是 'identity_iter1.png' ... 'identity_iter12.png'
        save_matrix_image(C, f'identity_iter{k}.png')
        print(f"    -> 生成第 {k} 帧 (沙子倍数: 2^{k})")

    print(f"\n🎉 全部 12 张图像已生成完毕！总耗时: {time.time() - start_time:.2f} 秒")