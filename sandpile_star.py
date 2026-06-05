import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap
from collections import deque
import time


COLORS = ['#FFFFFF', '#FCAE91', '#FB6A4A', '#DE2D26', '#A50F15']
CMAP = ListedColormap(COLORS)

def run_sandpile_and_animate(L, M, frames=120, filename='sandpile_growth.gif'):

    print(f"[*] start")
    print(f"    size: {L}x{L}, total sand grains: {M}")
    
    #init the sandpile grid and the queue for unstable sites
    eta = np.zeros((L, L), dtype=int)

    eta[1::2, ::2] = 1
    eta[::2, 1::2] = 1

    
    #record which sites have toppled to avoid redundant processing
    toppled = np.zeros((L, L), dtype=bool)
    center = L // 2

    #create a queue to keep track of unstable sites that need to be relaxed
    queue = deque() 

    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
    ax.axis('off')
    fig.patch.set_facecolor('black') 
    im = ax.imshow(eta, cmap=CMAP, vmin=0, vmax=4, interpolation='nearest')

    steps_per_frame = max(1, M // frames)

    def update(frame):
        for _ in range(steps_per_frame):
            #add a grain to the center
            eta[center, center] += 1
            if eta[center, center] >= 4:
                queue.append((center, center))

            #relax the sandpile until it's stable
            while queue:
                i, j = queue.popleft()
                if eta[i, j] >= 4:
                    toppled[i, j] = True
                    topples = eta[i, j] // 4
                    eta[i, j] %= 4
                    
                    for ni, nj in [(i-1, j), (i+1, j), (i, j-1), (i, j+1)]:
                        if 0 <= ni < L and 0 <= nj < L:
                            eta[ni, nj] += topples
                            if eta[ni, nj] >= 4:
                                queue.append((ni, nj))
                                
        #update the image data for the current frame
        im.set_data(eta)
        current_grains = min((frame + 1) * steps_per_frame, M)
        print(f"    -> render : {current_grains} / {M} grains")
        return [im]

    #Produces images of \eta(i,j) (As an animation)
    ani = animation.FuncAnimation(fig, update, frames=frames, blit=True)
    ani.save(filename, writer='pillow', fps=15)
    plt.close()
    print(f"[+] store in path : {filename}")
    
    return eta, toppled

def save_high_res_image(eta, filename='sandpile_final.png'):

    print(f"[*] 正在生成超高清最终图像...")
    plt.figure(figsize=(10, 10), dpi=300) 
    plt.imshow(eta, cmap=CMAP, vmin=0, vmax=4, interpolation='nearest')
    plt.axis('off')
    # bbox_inches='tight' 和 pad_inches=0 可以完美切除所有白边
    plt.savefig(filename, bbox_inches='tight', pad_inches=0, facecolor='black')
    plt.close()
    print(f"[+] 高清图像已成功保存至当前目录: {filename}")

# 【新增】计算并打印项目要求的所有测量指标
def print_project_statistics(eta, toppled, L):
    print("\n" + "="*40)
    print(" 📊 项目要求统计数据 (What to measure)")
    print("="*40)
    
    # 1. Height counts (高度计数)
    heights, counts = np.unique(eta, return_counts=True)
    print("[1] Height counts (各高度的格子数量):")
    for h, c in zip(heights, counts):
        if h <= 3: # 过滤掉动画渲染过程中的 4
            print(f"    -> 包含 {h} 颗沙子的格子: {c} 个")
            
    # 2. Toppled region & Radius (崩塌区域与半径)
    toppled_coords = np.argwhere(toppled)
    if len(toppled_coords) > 0:
        center = L // 2
        # 计算离中心点的最大距离
        radius = np.max(np.abs(toppled_coords - center))
        print(f"\n[2] Toppled region (崩塌区域面积):")
        print(f"    -> 共有 {len(toppled_coords)} 个格子至少发生过一次崩塌。")
        print(f"\n[3] Radius (崩塌半径):")
        print(f"    -> 崩塌区域距离中心蔓延了 {radius} 个格子的距离。")
    else:
        print("\n[!] 警告: 没有任何格子发生崩塌。")
    print("="*40 + "\n")


if __name__ == '__main__':

    L_SIZE = 151
    M_GRAINS = 30000

    start_time = time.time()
    
    final_eta, toppled_mask = run_sandpile_and_animate(L_SIZE, M_GRAINS, frames=120, filename='sandpile_growth.gif')

    save_high_res_image(final_eta, filename='sandpile_final.png')

    print_project_statistics(final_eta, toppled_mask, L_SIZE)
    print(f"\n🎉 全部任务圆满完成！总耗时: {time.time() - start_time:.2f} 秒")