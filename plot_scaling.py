import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 填入你的实验数据
# ==========================================
M_values = np.array([10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000, 110000, 120000])  
R_values = np.array([36, 51, 63, 73, 82, 89, 96, 103, 109, 115, 121, 126])           

# ==========================================
# 2. 数据处理与线性拟合
# ==========================================
# 计算横坐标: M 的平方根
sqrt_M = np.sqrt(M_values)

# 进行一次多项式拟合 (y = kx + b)，算出斜率 k 和截距 b
coefficients = np.polyfit(sqrt_M, R_values, 1)
k = coefficients[0]
b = coefficients[1] 

# 生成拟合直线的 Y 坐标
fit_line = k * sqrt_M + b   

# ==========================================
# 3. 绘制顶刊级别的高清图表
# ==========================================
# 稍微放大画布尺寸到 9x6，给文字留出更充足的呼吸空间
plt.figure(figsize=(9, 6), dpi=300) 

# 画出实验数据的散点
plt.scatter(sqrt_M, R_values, color='#DE2D26', s=80, label='Experimental Data', zorder=5)

# 画出理论拟合的虚线
plt.plot(sqrt_M, fit_line, color='#3182BD', linestyle='--', linewidth=2, 
         label=f'Linear Fit: $R \\approx {k:.2f} \\sqrt{{M}}$')

# 【彻底修复】：使用 plt.annotate 完美实现数值悬浮
for i in range(len(sqrt_M)):
    plt.annotate(f"{R_values[i]}",                      # 要显示的文字 (R的值)
                 (sqrt_M[i], R_values[i]),              # 瞄准的数据点坐标
                 textcoords="offset points",            # 使用像素点偏移
                 xytext=(0, 8),                         # 向上偏移 8 个像素
                 ha='center', va='bottom',              # 居中对齐，底部贴靠
                 fontsize=10, fontweight='bold', color='#DE2D26')

# 设置坐标轴标签 
plt.xlabel('Square Root of Injected Grains ($\\sqrt{M}$)', fontsize=14, fontweight='bold')
plt.ylabel('Toppling Radius ($R$)', fontsize=14, fontweight='bold')
plt.title('Scaling Law of the Abelian Sandpile Model', fontsize=16, fontweight='bold', pad=15)

# 增加辅助网格和图例
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(fontsize=12, loc='upper left')

# 【魔法修复指令】：自动调整所有元素的间距，确保文字绝对不会被切断！
plt.tight_layout()

# ==========================================
# 4. 保存图片
# ==========================================
filename = 'scaling_plot.png'
plt.savefig(filename, bbox_inches='tight') 
print(f"✅ 大功告成！带有数据标签的图表已保存为: {filename}")

# 在屏幕上显示
plt.show()