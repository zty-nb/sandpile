import numpy as np
from collections import deque
import time

def run_sandpile_fast(L, M):
    """
    极速纯净版沙堆物理引擎（无画图，纯算力）
    """
    eta = np.zeros((L, L), dtype=int)
    toppled = np.zeros((L, L), dtype=bool)
    center = L // 2

    # 【终极优化】：利用阿贝尔性质，一口气把 M 颗沙子全放在中心，而不是每次加 1 颗！
    eta[center, center] = M
    queue = deque([(center, center)])

    while queue:
        i, j = queue.popleft()
        if eta[i, j] >= 4:
            toppled[i, j] = True
            topples = eta[i, j] // 4  # 批量除法
            eta[i, j] %= 4
            
            for ni, nj in [(i-1, j), (i+1, j), (i, j-1), (i, j+1)]:
                if 0 <= ni < L and 0 <= nj < L:
                    eta[ni, nj] += topples
                    # 只有当邻居真正达到崩塌阈值时，才加入队列
                    if eta[ni, nj] >= 4:
                        queue.append((ni, nj))
                        
    return eta, toppled

def calculate_metrics(eta, toppled, L):
    """
    计算项目要求的各项指标，明确返回 Radius (R)
    """
    # 1. 统计高度占比
    heights, counts = np.unique(eta, return_counts=True)
    height_dict = {0: 0, 1: 0, 2: 0, 3: 0}
    total_sites = L * L
    for h, c in zip(heights, counts):
        if h <= 3:
            height_dict[h] = c / total_sites * 100 # 换算成百分比
            
    # 2. 计算崩塌半径 (R)
    toppled_coords = np.argwhere(toppled)
    if len(toppled_coords) > 0:
        center = L // 2
        # Radius 定义为：离中心点最远的曼哈顿/切比雪夫距离
        radius = int(np.max(np.abs(toppled_coords - center)))
    else:
        radius = 0
        
    return radius, height_dict

if __name__ == '__main__':
    # 为了保证 60000 颗沙子不会碰到边界（影响自然半径），把网格开大一点
    L_SIZE = 201 
    
    # 你要求的：同时跑三个不同的沙子数量
    M_LIST = [10000, 30000, 60000]
    
    print("="*60)
    print(f"🚀 开始批量生成沙堆数据 (网格大小: {L_SIZE}x{L_SIZE})")
    print("="*60)
    print(f"{'M Grains':<12} | {'Radius (R)':<12} | {'h=0 (%)':<10} | {'h=1 (%)':<10} | {'h=2 (%)':<10} | {'h=3 (%)':<10}")
    print("-" * 60)
    
    # 记录给画图代码用的数组
    r_values_for_plot = []
    
    total_start_time = time.time()
    
    for M in M_LIST:
        start_time = time.time()
        
        # 1. 极速崩塌
        final_eta, toppled_mask = run_sandpile_fast(L_SIZE, M)
        
        # 2. 提取数据 (你最关心的 R 就在这里被提取出来了)
        radius, h_pct = calculate_metrics(final_eta, toppled_mask, L_SIZE)
        r_values_for_plot.append(radius)
        
        # 3. 按照 LaTeX 表格的格式完美打印出来
        print(f"{M:<12} | {radius:<12} | {h_pct[0]:<8.2f} % | {h_pct[1]:<8.2f} % | {h_pct[2]:<8.2f} % | {h_pct[3]:<8.2f} %")

    print("="*60)
    print(f"🎉 全部三组数据计算完毕！总耗时: {time.time() - total_start_time:.2f} 秒\n")
    
    print("💡 【下一步提示】：")
    print("1. 请把上面的数字，直接填进你 LaTeX 代码里的 Table 1。")
    print(f"2. 请把你画折线图 (plot_scaling.py) 里的 R_values 改为: np.array({r_values_for_plot})")