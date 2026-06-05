import numpy as np
from scipy.signal import convolve2d
import time
import math
from functools import reduce
from fractions import Fraction

class SandpileGroupAnalyzer:
    def __init__(self):
        self.topple_kernel = np.array([[0, 1, 0], 
                                       [1,-4, 1], 
                                       [0, 1, 0]])

    # ==========================================
    # 物理引擎基础功能
    # ==========================================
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

    def generate_identity(self, n):
        c = self.get_epsilon(n)
        while True:
            next_c = self.natural_stabilize(c + c)
            if np.array_equal(next_c, c):
                return c
            c = next_c

    # ==========================================
    # 方法 1：传统迭代叠加法
    # ==========================================
    def find_order_iterative(self, n):
        e_n = self.generate_identity(n)
        A = np.ones((n, n), dtype=int)
        C = A.copy()
        D = 1
        
        t0 = time.time()
        while True:
            if np.array_equal(C, e_n):
                return D, time.time() - t0
            
            C = self.natural_stabilize(C + A)
            D += 1
            
            if D % 5000 == 0:
                print(f"      [警告] 传统方法还在苦苦挣扎，已累加 {D} 次...")

    # ==========================================
    # 方法 2：纯原生 Python 降维打击法 (无需 Sympy)
    # ==========================================
    def generate_laplacian(self, n):
        N = n * n
        L = np.zeros((N, N), dtype=int)
        for i in range(n):
            for j in range(n):
                idx = i * n + j
                L[idx, idx] = 4
                if i > 0: L[idx, (i-1)*n + j] = -1
                if i < n-1: L[idx, (i+1)*n + j] = -1
                if j > 0: L[idx, i*n + (j-1)] = -1
                if j < n-1: L[idx, i*n + (j+1)] = -1
        return L

    def exact_solve_fractions(self, A_mat, b_vec):
        """用 Python 内置的 Fraction 实现精确的高斯消元法求解线性方程组"""
        N = len(b_vec)
        # 构造增广矩阵，全用精确分数
        M = [[Fraction(A_mat[i][j], 1) for j in range(N)] + [Fraction(b_vec[i], 1)] for i in range(N)]
        
        for i in range(N):
            # 寻找主元
            pivot_row = i
            for j in range(i+1, N):
                if abs(M[j][i]) > abs(M[pivot_row][i]):
                    pivot_row = j
            M[i], M[pivot_row] = M[pivot_row], M[i]
            
            pivot = M[i][i]
            # 归一化当前行
            for j in range(i, N+1):
                M[i][j] /= pivot
            
            # 消元
            for j in range(N):
                if i != j:
                    factor = M[j][i]
                    for k in range(i, N+1):
                        M[j][k] -= factor * M[i][k]
                        
        # 返回解向量
        return [M[i][N] for i in range(N)]

    def find_order_algebraic(self, n):
        t0 = time.time()
        
        # 1. 生成拉普拉斯矩阵和全 1 向量
        L_A = self.generate_laplacian(n)
        A_vec = [1] * (n * n)
        
        # 2. 调用手写的精确高斯消元法求 H 向量
        H_frac = self.exact_solve_fractions(L_A.tolist(), A_vec)
        
        # 3. 提取所有分母 (frac.denominator)
        denominators = [frac.denominator for frac in H_frac]
        
        # 4. 求最小公倍数 LCM
        D = reduce(math.lcm, denominators)
        
        return int(D), time.time() - t0

if __name__ == "__main__":
    analyzer = SandpileGroupAnalyzer()
    
    # 测试 2 和 3，如果你敢挑战 4，传统方法会非常慢！
    user_inputs = list(range(1,11,1)) 
    
    print("\n🚀 正在启动终极竞速 Benchmark (无需 sympy)...\n")
    
    results = {}
    # for n in user_inputs:
    #     print(f"正在测试 n={n} ...")
        
    #     print("   -> 运行代数降维法...")
    #     d_alg, time_alg = analyzer.find_order_algebraic(n)
        
    #     print("   -> 运行传统叠加法...")
    #     d_iter, time_iter = analyzer.find_order_iterative(n)
        
    #     results[n] = {
    #         'D_alg': d_alg, 'Time_alg': time_alg,
    #         'D_iter': d_iter, 'Time_iter': time_iter
    #     }
        
    # # 打印最终对比大表
    # print("\n" + "="*85)
    # print(f"{'网格 n':<8} | {'阶数 D (代数法)':<18} | {'耗时 (代数法)':<15} | {'阶数 D (传统法)':<18} | {'耗时 (传统法)':<15}")
    # print("-" * 85)
    # for n, data in results.items():
    #     match_marker = "✅" if data['D_alg'] == data['D_iter'] else "❌"
    #     print(f"n = {n:<4} {match_marker} | {data['D_alg']:<18} | {data['Time_alg']:<10.4f} 秒   | {data['D_iter']:<18} | {data['Time_iter']:<10.4f} 秒")
    # print("="*85)



    for n in user_inputs:
        print(f"正在测试 n={n} ...")
    
        
        print("   -> 运行传统叠加法...")
        d_iter, time_iter = analyzer.find_order_iterative(n)
        
        results[n] = {
            'D_iter': d_iter, 'Time_iter': time_iter
        }
        
    # 打印最终对比大表
    print("\n" + "="*85)
    print(f"{'n':<8} | {' D ':<18} | {'Time':<15}")
    print("-" * 85)
    for n, data in results.items():
        print(f"n = {n:<4} | {data['D_iter']:<18} | {data['Time_iter']:<10.4f} 秒")
    print("="*85)



    # for n in user_inputs:
    #     print(f"正在测试 n={n} ...")
        
    #     print("   -> 运行代数降维法...")
    #     d_alg, time_alg = analyzer.find_order_algebraic(n)
        
        
    #     results[n] = {
    #         'D_alg': d_alg, 'Time_alg': time_alg,
    #     }
        
    # # 打印最终对比大表
    # print("\n" + "="*85)
    # print(f"{'n':<8} | {'D':<18} | {'Time':<15}")
    # print("-" * 85)
    # for n, data in results.items():
    #     print(f"n = {n:<4}  | {data['D_alg']:<18} | {data['Time_alg']:<10.4f} seconds")
    # print("="*85)