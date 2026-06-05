import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from collections import deque
import time

# 顶刊标准的沙堆配色
COLORS = ['#FFFFFF', '#FCAE91', '#FB6A4A', '#DE2D26', '#A50F15']
CMAP = ListedColormap(COLORS)

def generate_checkerboard_sandpile(L, M):
    """在棋盘背景上生成沙堆"""
    # 1. 初始化全空网格
    eta = np.zeros((L, L), dtype=int)

    # 2. 【核心魔法】：铺设 0 和 1 交替的棋盘背景
    eta[1::2, ::2] = 1
    eta[::2, 1::2] = 1

    # 3. 在中心点一次性投入 M 颗沙子
    center = L // 2
    eta[center, center] += M

    # 4. 极速崩塌引擎
    queue = deque([(center, center)])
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

if __name__ == '__main__':
    # 使用大网格和海量沙子，以展现边缘编织纹理的细节
    L_SIZE = 201
    M_GRAINS = 30000

    print(f"🚀 开始在棋盘背景上生成沙堆 (网格: {L_SIZE}x{L_SIZE}, 沙子: {M_GRAINS})...")
    start_time = time.time()
    
    final_eta = generate_checkerboard_sandpile(L_SIZE, M_GRAINS)
    print(f"✅ 崩塌计算完成！耗时: {time.time() - start_time:.2f} 秒")

    # 生成无白边的高清大图
    print("📸 正在渲染高清图像...")
    plt.figure(figsize=(10, 10), dpi=300)
    plt.imshow(final_eta, cmap=CMAP, vmin=0, vmax=4)
    plt.axis('off')
    
    filename = 'checkerboard_final1.png'
    plt.savefig(filename, bbox_inches='tight', pad_inches=0, facecolor='black')
    print(f"🎉 大功告成！图像已保存为: {filename}")