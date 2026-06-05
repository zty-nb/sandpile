import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap
from collections import deque
import time

# --- 视觉配置 ---
COLORS = ['#FFFFFF', '#FCAE91', '#FB6A4A', '#DE2D26', '#A50F15']
CMAP = ListedColormap(COLORS)

def relax(grid):
    """
    核心物理崩塌引擎
    """
    L = grid.shape[0]
    queue = deque()
    
    for i in range(L):
        for j in range(L):
            if grid[i, j] >= 4:
                queue.append((i, j))
                
    while queue:
        i, j = queue.popleft()
        if grid[i, j] >= 4:
            topples = grid[i, j] // 4
            grid[i, j] %= 4
            
            for ni, nj in [(i-1, j), (i+1, j), (i, j-1), (i, j+1)]:
                if 0 <= ni < L and 0 <= nj < L:
                    grid[ni, nj] += topples
                    if grid[ni, nj] >= 4:
                        queue.append((ni, nj))
    return grid

def compute_identity_frames(L, extra_steps=3):
    """
    计算单位元，并在找到后【继续迭代 extra_steps 次】以展示其稳定性
    """
    print(f"\n[*] 🚀 开始计算 {L}x{L} 网格的沙堆单位元...")
    
    grid = np.zeros((L, L), dtype=int)
    grid[0, :] += 1
    grid[-1, :] += 1
    grid[:, 0] += 1
    grid[:, -1] += 1
    
    current_state = relax(grid.copy())
    frames = [current_state.copy()]
    
    iteration = 0
    found_at_iteration = -1  # 记录在第几次真正找到了单位元
    steps_after_found = 0    # 记录找到后多跑了多少次
    
    while True:
        iteration += 1
        print(f"    -> 正在计算第 {iteration} 次翻倍 (Squaring) 并崩塌...")
        
        next_state = current_state + current_state
        next_state = relax(next_state)
        frames.append(next_state.copy())
        
        # 检查是否达到代数零点
        if np.array_equal(current_state, next_state):
            if found_at_iteration == -1:
                print(f"[+] ✨ 奇迹出现！在第 {iteration} 次迭代后收敛，成功找到单位元！")
                print(f"    -> 正在往后多迭代 {extra_steps} 次，以验证其绝对稳定性...")
                found_at_iteration = iteration
                
            steps_after_found += 1
            
            # 如果多迭代的次数达到了我们的要求，就停止运算
            if steps_after_found >= extra_steps:
                print("[+] ✅ 稳定性验证完毕，运算结束。")
                break
        
        current_state = next_state
        
    return frames, found_at_iteration

def save_identity_animation(frames, found_at, filename='identity_evolution.gif', fps=1):
    """
    渲染动图。fps=1 表示每一帧停留 1 秒，如果觉得还不够慢，可以改成 0.5 (停留2秒)
    """
    print(f"\n[*] 🎞️ 正在生成可视化动图 (帧率设为极慢的 {fps} FPS)...")
    
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150) 
    ax.axis('off')
    fig.patch.set_facecolor('black') 
    im = ax.imshow(frames[0], cmap=CMAP, vmin=0, vmax=4, interpolation='nearest')
    
    title = ax.text(0.5, 1.05, "Iteration: 0", 
                    transform=ax.transAxes, 
                    ha="center", color="white", fontsize=18, fontweight='bold')

    def update(frame_idx):
        im.set_data(frames[frame_idx])
        
        # 动态更新文字：如果当前帧已经达到了找到单位元的代数，显示 "Stable"
        if found_at != -1 and frame_idx >= found_at:
            title.set_text(f"Iteration: {frame_idx} (Identity Stable)")
            title.set_color("#FCAE91")  # 变成浅红色，提示观众已经收敛
        else:
            title.set_text(f"Iteration: {frame_idx}")
            title.set_color("white")
            
        return [im, title]

    ani = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)
    
    ani.save(filename, writer='pillow', fps=fps)
    plt.close()
    print(f"[+] 动图已成功保存至: {filename}")

# ==========================================
# 主程序入口
# ==========================================
if __name__ == '__main__':
    L_SIZE = 31 
    
    # 你可以在这里修改 extra_steps 来控制找到单位元后多跑几次
    EXTRA_ITERATIONS = 4 

    start_time = time.time()
    
    # 接收两个返回值：胶卷列表，以及找到单位元的代数
    frames_list, found_iter = compute_identity_frames(L_SIZE, extra_steps=EXTRA_ITERATIONS)
    
    # 动图渲染阶段
    # 【修改】：将 fps 从 2 降到了 1 (即每代停留 1 秒)。你想更慢可以写 fps=0.5 (停留 2 秒)
    save_identity_animation(frames_list, found_iter, filename=f'identity_evolution_L{L_SIZE}.gif', fps=1)
    
    print(f"\n🎉 求解与渲染全部完成！总耗时: {time.time() - start_time:.2f} 秒")
    print("end")