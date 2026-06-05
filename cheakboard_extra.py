import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from collections import deque
import time

def simulate_true_f_lattice():
    # ==========================================
    # 1. 参数严格设定 (按你的要求)
    # ==========================================
    L = 201         # 网格大小
    M = 30000       # 中心投放的沙子总数
    
    print(f"🚀 初始化真正的 F-网格沙堆引擎...")
    print(f"   网格大小: {L}x{L} | 投放沙子: {M} 颗")
    print(f"   物理规则: 阈值为 2。偶数点(左/右)扩散，奇数点(上/下)扩散。")
    
    # ==========================================
    # 2. 环境初始化 (全空网格 + 棋盘背景)
    # ==========================================
    # 高效生成 0 和 1 交替的棋盘背景
    x, y = np.meshgrid(np.arange(L), np.arange(L))
    eta = ((x + y) % 2 == 1).astype(int)
    
    # 在最中心点投放所有沙子
    center = L // 2
    eta[center, center] += M
    
    # ==========================================
    # 3. 极速交织崩塌引擎 (True F-lattice Avalanche)
    # ==========================================
    # in_queue 矩阵用于防止重复入队，极大提高运算效率
    queue = deque([(center, center)])
    in_queue = np.zeros((L, L), dtype=bool)
    in_queue[center, center] = True
    
    start_time = time.time()
    
    while queue:
        i, j = queue.popleft()
        in_queue[i, j] = False  # 出队后取消标记
        
        # F-网格的崩塌阈值是 2
        if eta[i, j] >= 2:
            topples = eta[i, j] // 2
            eta[i, j] %= 2  # 崩塌后留在原地的沙子 (必然是 0 或 1)
            
            # 【核心拓扑规则】：根据坐标奇偶性决定流向
            if (i + j) % 2 == 0:
                # 偶数点：只向左和向右掉落
                neighbors = [(i, j-1), (i, j+1)]
            else:
                # 奇数点：只向上和向下掉落
                neighbors = [(i-1, j), (i+1, j)]
                
            for ni, nj in neighbors:
                # 确保沙子没有飞出边界 (飞出边界的沙子相当于掉进了 Sink 销毁)
                if 0 <= ni < L and 0 <= nj < L:
                    eta[ni, nj] += topples
                    
                    # 如果邻居接受沙子后达到阈值，且不在队列中，则入队
                    if eta[ni, nj] >= 2 and not in_queue[ni, nj]:
                        queue.append((ni, nj))
                        in_queue[ni, nj] = True

    print(f"✅ 物理崩塌计算完成！耗时: {time.time() - start_time:.2f} 秒")
    
    # ==========================================
    # 4. 高清图像渲染
    # ==========================================
    print("📸 正在渲染代数几何图像...")
    # F-网格稳定态只有 0 和 1 两种高度，使用白、红双色
    cmap = ListedColormap(['#FFFFFF', '#DE2D26']) 
    
    plt.figure(figsize=(10, 10), dpi=300)
    # vmin=0, vmax=1 对应白色和红色
    plt.imshow(eta, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    plt.axis('off')
    
    filename = 'f_lattice_true_shape1.png'
    plt.savefig(filename, bbox_inches='tight', pad_inches=0, facecolor='black')
    print(f"🎉 大功告成！图像已保存为: {filename}")

if __name__ == '__main__':
    simulate_true_f_lattice()