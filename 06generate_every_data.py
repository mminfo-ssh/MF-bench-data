import os
import csv
import numpy as np


def generate_formula8_data(
    n: int = 1000,
    new_idx: int = 8,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式（LaTeX）：
        T_{t} = T \\left(1 + \\frac{\\kappa - 1}{2} M^{2} \\right)

    物理意义：
        可压缩流中理想气体在等熵条件下的总温（滞止温度）与静温和马赫数之间的关系。

    ⚠ 推荐数据量级（含平方的非线性耦合，强非线性）：500 – 2000
    默认 n = 1000

    参数
    - n: 采样点个数（默认 1000，用户可自定义）
    - new_idx: 数据文件编号
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选自定义采样范围，格式：
        {
            "T": (min, max),        # >0，对数均匀
            "kappa": (min, max),    # >1，线性均匀
            "M": (min, max),        # >=0，线性均匀
        }
    - noise_std: 噪声强度系数（相对于 y 标准差），None 表示无噪声

    输出
    - 返回生成的 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """


    # 默认范围（结合物理常识与数值稳定性）
    default_ranges = {
        "T": (50.0, 3000.0),       # K，正值，log-uniform
        "kappa": (1.05, 1.67),     # 比热比 > 1
        "M": (0.0, 10.0),          # 马赫数
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # ---------- 变量采样 ----------
    # 温度：始终为正且跨数量级 → 对数均匀
    T_min, T_max = default_ranges["T"]
    T = 10 ** rng.uniform(np.log10(T_min), np.log10(T_max), size=n)

    # 比热比：小范围正值 → 线性均匀
    kappa = rng.uniform(*default_ranges["kappa"], size=n)

    # 马赫数：无量纲速度比 → 线性均匀
    M = rng.uniform(*default_ranges["M"], size=n)

    # ---------- 公式计算（严格使用给定表达式） ----------
    Tt_clean = T * (1.0 + ((kappa - 1.0) / 2.0) * (M**2))

    # ---------- 噪声控制 ----------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(Tt_clean), size=n)
        Tt = Tt_clean + noise
    else:
        Tt = Tt_clean

    # ---------- 写入 CSV ----------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["T", "kappa", "M", "Tt"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([T[i], kappa[i], M[i], Tt[i]])

    return out_path


def generate_formula9_data(
    n: int = 1000,
    new_idx: int = 9,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
    ) -> str:
    """
    根据公式（LaTeX）：
        M = \\frac{\\dot{m} \\sqrt{r T}}{A \\, p \\, \\sqrt{\\kappa}}

    物理意义：
        一维可压缩理想气体流动中，由质量流量与截面热力状态量反推局部马赫数的工程关系式。

    ⚠ 推荐数据量级（乘除 + 根号耦合，强非线性）：500 – 2000
    默认 n = 1000

    参数
    - n: 采样点个数（默认 1000）
    - new_idx: 数据文件编号
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选自定义采样范围，格式：
        {
            "mdot": (min, max),   # >0，对数均匀
            "A": (min, max),      # >0，对数均匀
            "p": (min, max),      # >0，对数均匀
            "T": (min, max),      # >0，对数均匀
            "r": (min, max),      # >0，线性均匀
            "kappa": (min, max),  # >1，线性均匀
        }
    - noise_std: 噪声强度系数（相对于 y 标准差），None 表示无噪声

    输出
    - 返回生成的 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    # 默认范围（依据物理背景并保证数值稳定）
    default_ranges = {
        "mdot": (1e-3, 1e5),      # kg/s，>0
        "A": (1e-6, 10.0),        # m^2，>0
        "p": (1e2, 1e8),          # Pa，>0
        "T": (50.0, 3000.0),      # K，>0
        "r": (150.0, 600.0),      # 气体常数
        "kappa": (1.05, 1.67),    # 比热比 > 1
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # ---------- 变量采样 ----------
    # 始终为正且跨数量级 → 对数均匀
    mdot = 10 ** rng.uniform(np.log10(default_ranges["mdot"][0]), np.log10(default_ranges["mdot"][1]), size=n)
    A = 10 ** rng.uniform(np.log10(default_ranges["A"][0]), np.log10(default_ranges["A"][1]), size=n)
    p = 10 ** rng.uniform(np.log10(default_ranges["p"][0]), np.log10(default_ranges["p"][1]), size=n)
    T = 10 ** rng.uniform(np.log10(default_ranges["T"][0]), np.log10(default_ranges["T"][1]), size=n)

    # 正值但范围不跨数量级太大 → 线性均匀
    r = rng.uniform(*default_ranges["r"], size=n)
    kappa = rng.uniform(*default_ranges["kappa"], size=n)

    # ---------- 公式计算（严格使用给定表达式） ----------
    M_clean = (mdot * (r * T) ** 0.5) / (A * p * (kappa ** 0.5))

    # ---------- 噪声控制 ----------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(M_clean), size=n)
        M = M_clean + noise
    else:
        M = M_clean

    # ---------- 写入 CSV ----------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["mdot", "r", "T", "A", "p", "kappa", "M"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([mdot[i], r[i], T[i], A[i], p[i], kappa[i], M[i]])

    return out_path


def generate_formula21_data(
    n: int = 200,
    new_idx: int = 21,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式（LaTeX）：
        R(x) = \\frac{(L - x) R_{1} + x R_{2}}{L}

    物理意义：
        一维区间内利用端点值进行线性插值得到位置 x 处标量场取值的关系式。

    ⚠ 推荐数据量级（乘除耦合的线性插值形式）：100 – 500
    默认 n = 200

    参数
    - n: 采样点个数（默认 200）
    - new_idx: 数据文件编号
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选自定义采样范围，格式：
        {
            "L": (min, max),     # >0，对数均匀
            "x": (min, max),     # 通常在 [0, L]
            "R1": (min, max),    # 线性均匀
            "R2": (min, max),    # 线性均匀
        }
    - noise_std: 噪声强度系数（相对于 y 标准差），None 表示无噪声

    输出
    - 返回生成的 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    # 默认范围（保证 L>0 且 x 主要位于区间内部）
    default_ranges = {
        "L": (1e-3, 10.0),      # m，几何尺度 → log-uniform
        "x": (0.0, 1.0),        # 将作为 L 的比例因子
        "R1": (-10.0, 10.0),
        "R2": (-10.0, 10.0),
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # ---------- 变量采样 ----------
    # 长度 L：正值、跨尺度 → 对数均匀
    L_min, L_max = default_ranges["L"]
    L = 10 ** rng.uniform(np.log10(L_min), np.log10(L_max), size=n)

    # x 先采样 0~1 的比例，再映射到 [0, L]
    xi = rng.uniform(*default_ranges["x"], size=n)
    x = xi * L

    # 端点值：可正可负 → 线性均匀
    R1 = rng.uniform(*default_ranges["R1"], size=n)
    R2 = rng.uniform(*default_ranges["R2"], size=n)

    # ---------- 公式计算（严格使用给定表达式） ----------
    R_clean = ((L - x) * R1 + x * R2) / L

    # ---------- 噪声控制 ----------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(R_clean), size=n)
        R = R_clean + noise
    else:
        R = R_clean

    # ---------- 写入 CSV ----------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["L", "x", "R1", "R2", "R"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([L[i], x[i], R1[i], R2[i], R[i]])

    return out_path

def generate_formula106_data(
    n: int = 80,
    new_idx: int = 106,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式（LaTeX）：
        q = h (T - T_{0})

    物理意义：
        经典对流换热边界条件，单位面积热流密度与壁面和环境温度差成正比。

    ⚠ 推荐数据量级（线性组合，仅乘法与加减）：50 – 100
    默认 n = 80

    参数
    - n: 采样点个数（默认 80）
    - new_idx: 数据文件编号
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选自定义采样范围，格式：
        {
            "h": (min, max),    # >0，对数均匀
            "T": (min, max),    # >0，对数均匀
            "T0": (min, max),   # >0，对数均匀或线性均匀
        }
    - noise_std: 噪声强度系数（相对于 y 标准差），None 表示无噪声

    输出
    - 返回生成的 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    # 默认范围（工程常见量级）
    default_ranges = {
        "h": (1.0, 1e4),       # W/(m^2·K)，正值，跨数量级
        "T": (200.0, 1500.0),  # K
        "T0": (200.0, 350.0),  # K
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # ---------- 变量采样 ----------
    # 换热系数：正值且跨数量级 → 对数均匀
    h_min, h_max = default_ranges["h"]
    h = 10 ** rng.uniform(np.log10(h_min), np.log10(h_max), size=n)

    # 温度：正值但不跨极端数量级 → 线性均匀
    T = rng.uniform(*default_ranges["T"], size=n)
    T0 = rng.uniform(*default_ranges["T0"], size=n)

    # ---------- 公式计算（严格使用给定表达式） ----------
    q_clean = h * (T - T0)

    # ---------- 噪声控制 ----------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(q_clean), size=n)
        q = q_clean + noise
    else:
        q = q_clean

    # ---------- 写入 CSV ----------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["h", "T", "T0", "q"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([h[i], T[i], T0[i], q[i]])

    return out_path

def generate_formula111_data(
    n: int = 80,
    new_idx: int = 111,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式（LaTeX）：
        \\beta_i = \\frac{\\nu_i}{1 - 2\\nu_i}

    物理意义：
        线性弹性材料中由泊松比转换得到的材料参数变换关系。

    ⚠ 推荐数据量级（乘除耦合的有理式）：100 – 500
    默认 n = 80

    参数
    - n: 采样点个数（默认 80）
    - new_idx: 数据文件编号
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选自定义采样范围，格式：
        {
            "nu_i": (min, max),   # 通常在 [0, 0.5)
        }
    - noise_std: 噪声强度系数（相对于 y 标准差），None 表示无噪声

    输出
    - 返回生成的 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    # 默认范围（远离奇异点 nu_i = 0.5）
    default_ranges = {
        "nu_i": (0.0, 0.49),
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # ---------- 变量采样 ----------
    nu_min, nu_max = default_ranges["nu_i"]
    nu_i = rng.uniform(nu_min, nu_max, size=n)

    # 数值安全：避免分母过小
    eps = 1e-6
    nu_i = np.clip(nu_i, nu_min, 0.5 - eps)

    # ---------- 公式计算（严格使用给定表达式） ----------
    beta_clean = nu_i / (1 - 2 * nu_i)

    # ---------- 噪声控制 ----------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(beta_clean), size=n)
        beta_i = beta_clean + noise
    else:
        beta_i = beta_clean

    # ---------- 写入 CSV ----------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["nu_i", "beta_i"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([nu_i[i], beta_i[i]])

    return out_path

def generate_formula52_data(
    n: int = 80,
    new_idx: int = 52,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式（LaTeX）：
        \\mathbf{r}_i = \\mathbf{x}_i - \\mathbf{x}_{cg}

    物理意义：
        点 i 相对质心位置的位矢，用于将坐标从全局参考系转换到质心参考系。

    ⚠ 推荐数据量级（线性向量差，仅加减）：50 – 100
    默认 n = 80

    参数
    - n: 采样点个数（默认 80）
    - new_idx: 数据文件编号
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选自定义采样范围，格式（各分量范围）：
        {
            "x_i": (min, max),
            "x_cg": (min, max),
        }
      实际生成三维向量分量：x_i_x, x_i_y, x_i_z 等
    - noise_std: 噪声强度系数（相对于 |r| 标准差），None 表示无噪声

    输出
    - 返回生成的 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    # 默认几何尺度范围（米）
    default_ranges = {
        "x_i": (-10.0, 10.0),
        "x_cg": (-5.0, 5.0),
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # ---------- 变量采样（三维向量逐分量） ----------
    xi_min, xi_max = default_ranges["x_i"]
    xcg_min, xcg_max = default_ranges["x_cg"]

    x_i = rng.uniform(xi_min, xi_max, size=(n, 3))
    x_cg = rng.uniform(xcg_min, xcg_max, size=(n, 3))

    # ---------- 公式计算（严格使用给定表达式的向量形式） ----------
    r_clean = x_i - x_cg

    # ---------- 噪声控制（对每个分量加噪声） ----------
    if noise_std is not None:
        std = np.std(r_clean, axis=0)
        noise = rng.normal(0.0, noise_std * std, size=(n, 3))
        r_i = r_clean + noise
    else:
        r_i = r_clean

    # ---------- 写入 CSV ----------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = [
        "x_i_x", "x_i_y", "x_i_z",
        "x_cg_x", "x_cg_y", "x_cg_z",
        "r_i_x", "r_i_y", "r_i_z",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([
                x_i[i, 0], x_i[i, 1], x_i[i, 2],
                x_cg[i, 0], x_cg[i, 1], x_cg[i, 2],
                r_i[i, 0], r_i[i, 1], r_i[i, 2],
            ])

    return out_path


def generate_formula71_data(
    n: int = 80,
    new_idx: int = 71,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式（LaTeX）：
        q = h (T - T_{0})

    物理意义：
        对流换热边界条件中热流密度与表面温度和环境温度差之间的线性关系。

    ⚠ 推荐数据量级（线性组合，仅乘法与加减）：50 – 100
    默认 n = 80

    参数
    - n: 采样点个数（默认 80）
    - new_idx: 数据文件编号
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选自定义采样范围，格式：
        {
            "h": (min, max),    # >0，对数均匀
            "T": (min, max),    # >0，线性均匀
            "T0": (min, max),   # >0，线性均匀
        }
    - noise_std: 噪声强度系数（相对于 y 标准差），None 表示无噪声

    输出
    - 返回生成的 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    # 默认范围（依据工程常见工况）
    default_ranges = {
        "h": (1.0, 1e4),       # W/(m^2·K)，正值且跨数量级
        "T": (200.0, 2000.0),  # K
        "T0": (250.0, 350.0),  # K（环境温度附近）
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # ---------- 变量采样 ----------
    # 换热系数：正值且跨数量级 → 对数均匀
    h_min, h_max = default_ranges["h"]
    h = 10 ** rng.uniform(np.log10(h_min), np.log10(h_max), size=n)

    # 温度：物理量，常规区间 → 线性均匀
    T = rng.uniform(*default_ranges["T"], size=n)
    T0 = rng.uniform(*default_ranges["T0"], size=n)

    # ---------- 公式计算（严格使用给定表达式） ----------
    q_clean = h * (T - T0)

    # ---------- 噪声控制 ----------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(q_clean), size=n)
        q = q_clean + noise
    else:
        q = q_clean

    # ---------- 写入 CSV ----------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["h", "T", "T0", "q"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([h[i], T[i], T0[i], q[i]])

    return out_path


def generate_formula187_data(
    n: int = 1000,
    new_idx: int = 187,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式（LaTeX）：
        ℓ_str = r * sqrt( V_f * (G_f / G_m) )

    物理意义：
        复合材料中纤维增强区域的特征长度，反映纤维半径、体积分数以及
        纤维与基体剪切模量比值对增强尺度的耦合影响。

    ⚠ 推荐数据量级（幂 + 根号 + 乘除耦合，强非线性）：500 – 2000
    默认 n = 1000

    参数
    - n: 采样点个数（默认 1000）
    - new_idx: 数据文件编号
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选自定义采样范围
        {
            "r": (min, max),      # 纤维半径
            "V_f": (min, max),    # 体积分数
            "G_f": (min, max),    # 纤维剪切模量
            "G_m": (min, max),    # 基体剪切模量
        }
    - noise_std: 噪声强度系数（相对于 y 标准差），None 表示无噪声

    输出
    - 返回 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    default_ranges = {
        "r": (1e-6, 1e-3),     # m
        "V_f": (0.0, 1.0),     # 体积分数
        "G_f": (1e6, 1e12),    # Pa
        "G_m": (1e6, 1e12),    # Pa
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # -------- 变量采样 --------
    # r：跨尺度 → 对数均匀
    r = 10 ** rng.uniform(np.log10(default_ranges["r"][0]),
                          np.log10(default_ranges["r"][1]), size=n)

    # V_f：比例量 → 线性均匀
    V_f = rng.uniform(*default_ranges["V_f"], size=n)

    # 模量：跨数量级 → 对数均匀
    G_f = 10 ** rng.uniform(np.log10(default_ranges["G_f"][0]),
                            np.log10(default_ranges["G_f"][1]), size=n)
    G_m = 10 ** rng.uniform(np.log10(default_ranges["G_m"][0]),
                            np.log10(default_ranges["G_m"][1]), size=n)

    # -------- 公式计算 --------
    ell_clean = r * np.sqrt(V_f * (G_f / G_m))

    # -------- 噪声 --------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(ell_clean), size=n)
        ell_str = ell_clean + noise
    else:
        ell_str = ell_clean

    # -------- 写 CSV --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["r", "V_f", "G_f", "G_m", "ell_str"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([r[i], V_f[i], G_f[i], G_m[i], ell_str[i]])

    return out_path

def generate_formula198_data(
    n: int = 500,
    new_idx: int = 198,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式：
        E_tot = 1/2 * alpha * (V - V0)^2

    物理意义：
        体积偏离平衡态时的弹性势能（二次型能量势井）

    ⚙ 复杂度：单变量二次非线性
    📊 推荐数据量：200 – 800
    默认 n = 500

    参数
    - n: 样本数量
    - new_idx: 数据编号
    - out_dir: 输出目录
    - seed: 随机种子
    - ranges: 自定义采样范围
        {
            "V": (min, max),
            "V0": (min, max),
            "alpha": (min, max),
        }
    - noise_std: 噪声强度（相对于 y 标准差）
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    default_ranges = {
        "V": (1e-4, 1e-3),      # m^3
        "V0": (1e-4, 1e-3),     # m^3
        "alpha": (1e9, 1e12),   # J/m^6
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # 体积类量 → 线性均匀即可
    V = rng.uniform(*default_ranges["V"], size=n)
    V0 = rng.uniform(*default_ranges["V0"], size=n)

    # 刚度跨数量级 → 对数均匀
    alpha = 10 ** rng.uniform(np.log10(default_ranges["alpha"][0]),
                              np.log10(default_ranges["alpha"][1]), size=n)

    # -------- 公式 --------
    E_clean = 0.5 * alpha * (V - V0) ** 2

    # -------- 噪声 --------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(E_clean), size=n)
        E_tot = E_clean + noise
    else:
        E_tot = E_clean

    # -------- 保存 --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["V", "V0", "alpha", "E_tot"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([V[i], V0[i], alpha[i], E_tot[i]])

    return out_path

def generate_formula239_data(
    n: int = 1200,
    new_idx: int = 239,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式：
        Delta_A = (tau * b * L_eff^3) / (2 * T)

    物理意义：
        位错作用导致的有效面积变化，随有效长度三次方增长

    ⚙ 复杂度：强非线性（立方项 + 乘除耦合）
    📊 推荐数据量：500 – 2000
    默认 n = 1200

    参数
    - n: 样本数量（用户仍可任意指定）
    - new_idx: 数据编号
    - out_dir: 输出目录
    - seed: 随机种子
    - ranges: 自定义采样范围
        {
            "tau": (min, max),
            "b": (min, max),
            "L_eff": (min, max),
            "T": (min, max),
        }
    - noise_std: 噪声强度（相对于 y 标准差）
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    default_ranges = {
        "tau": (1e5, 1e9),      # Pa
        "b": (1e-10, 3e-10),    # m
        "L_eff": (1e-6, 1e-3),  # m
        "T": (1e-6, 1e-3),      # m
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # 应力跨数量级 → 对数均匀
    tau = 10 ** rng.uniform(np.log10(default_ranges["tau"][0]),
                            np.log10(default_ranges["tau"][1]), size=n)

    # 原子尺度量 → 线性均匀
    b = rng.uniform(*default_ranges["b"], size=n)

    # 长度尺度 → 对数均匀更合理
    L_eff = 10 ** rng.uniform(np.log10(default_ranges["L_eff"][0]),
                              np.log10(default_ranges["L_eff"][1]), size=n)

    T = 10 ** rng.uniform(np.log10(default_ranges["T"][0]),
                          np.log10(default_ranges["T"][1]), size=n)

    # -------- 公式 --------
    Delta_A_clean = (tau * b * L_eff**3) / (2.0 * T)

    # -------- 噪声 --------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(Delta_A_clean), size=n)
        Delta_A = Delta_A_clean + noise
    else:
        Delta_A = Delta_A_clean

    # -------- 保存 --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["tau", "b", "L_eff", "T", "Delta_A"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([tau[i], b[i], L_eff[i], T[i], Delta_A[i]])

    return out_path

def generate_formula284_data(
    n: int = 800,
    new_idx: int = 284,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式：
        K_Ic = Y * sigma * sqrt(pi * a)

    物理意义：
        线弹性断裂力学中的 I 型应力强度因子

    ⚙ 复杂度：平方根非线性 + 乘法耦合
    📊 推荐数据量：400 – 1200
    默认 n = 800

    参数
    - n: 样本数量（允许任意指定）
    - new_idx: 数据编号
    - out_dir: 输出目录
    - seed: 随机种子
    - ranges: 自定义采样范围
        {
            "Y": (min, max),
            "sigma": (min, max),
            "a": (min, max),
        }
    - noise_std: 噪声强度（相对于 y 标准差）
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    default_ranges = {
        "Y": (0.8, 1.5),        # 几何因子
        "sigma": (10, 1500),    # MPa
        "a": (1e-6, 1e-2),      # m
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    Y = rng.uniform(*default_ranges["Y"], size=n)

    # 应力与裂纹尺寸跨数量级 → 对数均匀更合理
    sigma = 10 ** rng.uniform(np.log10(default_ranges["sigma"][0]),
                              np.log10(default_ranges["sigma"][1]), size=n)

    a = 10 ** rng.uniform(np.log10(default_ranges["a"][0]),
                          np.log10(default_ranges["a"][1]), size=n)

    pi = np.pi

    # -------- 公式 --------
    K_clean = Y * sigma * np.sqrt(pi * a)

    # -------- 噪声 --------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(K_clean), size=n)
        K_Ic = K_clean + noise
    else:
        K_Ic = K_clean

    # -------- 保存 --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["Y", "sigma", "a", "K_Ic"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([Y[i], sigma[i], a[i], K_Ic[i]])

    return out_path


def generate_formula200_data(
    n: int = 1500,
    new_idx: int = 200,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    根据公式：
        W = (E / (2*(1 + nu))) * (6 * delta^2 * a_0^4 / r^6)

    物理意义：
        晶体中位错或缺陷之间的相互作用能

    ⚙ 复杂度：强非线性（高阶幂 + 分母变量 r^6）
    📊 推荐数据量：1200 – 2000
    默认 n = 1500

    参数
    - n: 样本数量（允许用户任意指定）
    - new_idx: 数据编号
    - out_dir: 输出目录
    - seed: 随机种子
    - ranges: 自定义采样范围
        {
            "E": (min, max),
            "nu": (min, max),
            "delta": (min, max),
            "a_0": (min, max),
            "r": (min, max),
        }
    - noise_std: 噪声强度（相对于 y 标准差）
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    default_ranges = {
        "E": (1e9, 1e12),        # Pa
        "nu": (0.0, 0.49),       # 避免 1+nu 过小问题
        "delta": (1e-12, 1e-9),  # m
        "a_0": (1e-10, 5e-10),   # m
        "r": (1e-9, 1e-6),       # m
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # 跨数量级参数 → 对数均匀
    E = 10 ** rng.uniform(np.log10(default_ranges["E"][0]),
                          np.log10(default_ranges["E"][1]), size=n)

    delta = 10 ** rng.uniform(np.log10(default_ranges["delta"][0]),
                              np.log10(default_ranges["delta"][1]), size=n)

    a_0 = rng.uniform(*default_ranges["a_0"], size=n)

    r = 10 ** rng.uniform(np.log10(default_ranges["r"][0]),
                          np.log10(default_ranges["r"][1]), size=n)

    # 比例型参数 → 线性均匀
    nu = rng.uniform(*default_ranges["nu"], size=n)

    # -------- 公式 --------
    W_clean = (E / (2.0 * (1.0 + nu))) * (6.0 * delta**2 * a_0**4 / r**6)

    # -------- 噪声 --------
    if noise_std is not None:
        noise = rng.normal(0.0, noise_std * np.std(W_clean), size=n)
        W = W_clean + noise
    else:
        W = W_clean

    # -------- 保存 --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["E", "nu", "delta", "a_0", "r", "W"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([E[i], nu[i], delta[i], a_0[i], r[i], W[i]])

    return out_path

def generate_formula49_data(
    n: int = 1200,
    new_idx: int = 49,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    对应公式（LaTeX）：
        Q = C^{*} b h_c \\sqrt{2 g (h - h_c)}

    物理意义：
        孔口/堰流形式的出流流量经验公式，流量由有效过流面积与有效水头差共同决定。

    复杂度说明：
        含乘法耦合与平方根非线性，属于中等偏强非线性问题。
        推荐数据量级：500 – 2000
        默认 n = 1200

    参数
    - n: 采样点数量（可任意指定）
    - new_idx: 公式编号，用于输出文件命名
    - out_dir: CSV 输出目录
    - seed: 随机种子
    - ranges: 可选，自定义变量采样范围，格式示例：
        {
            "C_star": (0.5, 1.2),
            "b": (0.1, 10.0),
            "h_c": (0.01, 5.0),
            "h": (0.01, 10.0),
            "g": (9.7, 9.9),
        }
    - noise_std: 若不为 None，则按 y 标准差比例加入高斯噪声

    输出
    - 返回生成的 CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    # 默认范围（工程合理化，避免 sqrt 负数与除零问题）
    default_ranges = {
        "C_star": (0.5, 1.2),   # 经验流量系数
        "b": (0.05, 50.0),      # m，正且跨尺度 → log-uniform
        "h_c": (0.01, 20.0),    # m，>0 → log-uniform
        "h": (0.02, 40.0),      # m，>0，之后会保证 h >= h_c
        "g": (9.7, 9.9),        # m/s^2，近似常数 → 线性均匀
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # 正且跨数量级 → 对数均匀
    b = 10 ** rng.uniform(np.log10(default_ranges["b"][0]),
                          np.log10(default_ranges["b"][1]), size=n)

    h_c = 10 ** rng.uniform(np.log10(default_ranges["h_c"][0]),
                            np.log10(default_ranges["h_c"][1]), size=n)

    # 先采样 h，再强制满足 h >= h_c
    h_raw = 10 ** rng.uniform(np.log10(default_ranges["h"][0]),
                              np.log10(default_ranges["h"][1]), size=n)
    h = np.maximum(h_raw, h_c)

    # 其余线性均匀
    C_star = rng.uniform(*default_ranges["C_star"], size=n)
    g = rng.uniform(*default_ranges["g"], size=n)

    # -------- 公式计算（严格基于 python_expr 的等价实现）--------
    head = np.maximum(h - h_c, 0.0)
    Q_clean = C_star * b * h_c * np.sqrt(2.0 * g * head)

    # -------- 噪声 --------
    if noise_std is not None:
        Q = Q_clean + rng.normal(0.0, noise_std * np.std(Q_clean), size=n)
    else:
        Q = Q_clean

    # -------- 保存 CSV --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["C_star", "b", "h_c", "h", "g", "Q"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([C_star[i], b[i], h_c[i], h[i], g[i], Q[i]])

    return out_path

def generate_formula94_data(
    n: int = 1200,
    new_idx: int = 94,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    对应公式（LaTeX）：
        M = \\sqrt{ \\frac{v_i v_i}{\\gamma r T} }

    物理意义：
        马赫数定义式，表示流速大小与局部声速之比，用于衡量可压缩流动中的压缩性效应强弱。

    复杂度说明：
        含平方和、分式与平方根的多变量耦合，属于非线性问题。
        推荐数据量级：500 – 2000
        默认 n = 1200

    参数
    - n: 采样点数量
    - new_idx: 公式编号
    - out_dir: 输出目录
    - seed: 随机种子
    - ranges: 自定义采样范围，例如：
        {
            "vx": (-500, 500),
            "vy": (-500, 500),
            "vz": (-500, 500),
            "gamma": (1.1, 1.67),
            "r": (200, 400),
            "T": (200, 1500),
        }
    - noise_std: 若不为 None，则加入相对标准差比例的高斯噪声

    输出
    - CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    default_ranges = {
        "vx": (-2000.0, 2000.0),   # m/s
        "vy": (-2000.0, 2000.0),
        "vz": (-2000.0, 2000.0),
        "gamma": (1.05, 1.67),     # >0
        "r": (50.0, 1000.0),       # J/(kg·K) >0
        "T": (50.0, 5000.0),       # K >0
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # 速度分量：可正可负 → 线性均匀
    vx = rng.uniform(*default_ranges["vx"], size=n)
    vy = rng.uniform(*default_ranges["vy"], size=n)
    vz = rng.uniform(*default_ranges["vz"], size=n)

    # 始终为正的热力学量 → 对数均匀更稳健
    gamma = rng.uniform(*default_ranges["gamma"], size=n)  # 范围窄，线性即可
    r = 10 ** rng.uniform(np.log10(default_ranges["r"][0]),
                          np.log10(default_ranges["r"][1]), size=n)
    T = 10 ** rng.uniform(np.log10(default_ranges["T"][0]),
                          np.log10(default_ranges["T"][1]), size=n)

    # -------- 公式计算（等价于给定 python_expr）--------
    Vi2 = vx * vx + vy * vy + vz * vz
    M_clean = np.sqrt(Vi2 / (gamma * r * T))

    # -------- 噪声 --------
    if noise_std is not None:
        M = M_clean + rng.normal(0.0, noise_std * np.std(M_clean), size=n)
    else:
        M = M_clean

    # -------- 保存 CSV --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["vx", "vy", "vz", "gamma", "r", "T", "M"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([vx[i], vy[i], vz[i], gamma[i], r[i], T[i], M[i]])

    return out_path

def generate_formula257_data(
    n: int = 1200,
    new_idx: int = 257,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    对应公式（LaTeX）：
        i(t) = F (c_{n+1} - c_n) \\sqrt{ \\frac{D}{\\pi t} }

    物理意义：
        扩散控制条件下的瞬态电流响应（Cottrell 型行为），电流随时间按 t^{-1/2} 衰减。

    复杂度说明：
        含差分、乘法耦合、分式与平方根，并带时间反幂衰减，属于中等偏强非线性问题。
        推荐数据量级：500 – 2000
        默认 n = 1200

    参数
    - n: 样本数量
    - new_idx: 数据编号
    - out_dir: 输出目录
    - seed: 随机种子
    - ranges: 自定义采样范围，例如：
        {
            "c_n": (10, 1000),
            "c_n1": (10, 1000),
            "D": (1e-11, 1e-9),
            "t": (1e-3, 100),
        }
    - noise_std: 若不为 None，则加入相对标准差比例的高斯噪声

    输出
    - CSV 文件路径：{out_dir}/{new_idx}-{n}.csv
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n 必须为正整数")

    default_ranges = {
        "F": (96485.0, 96485.0),      # 法拉第常数（固定）
        "c_n": (1.0, 1e4),            # mol/m^3
        "c_n1": (1.0, 1e4),           # mol/m^3
        "D": (1e-12, 1e-8),           # m^2/s  → log-uniform
        "t": (1e-4, 1e4),             # s      → log-uniform
        "pi": (np.pi, np.pi),         # 常数
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # 常数
    F = np.full(n, default_ranges["F"][0])
    pi = np.full(n, default_ranges["pi"][0])

    # 浓度：线性均匀
    c_n = rng.uniform(*default_ranges["c_n"], size=n)
    c_n1 = rng.uniform(*default_ranges["c_n1"], size=n)

    # 扩散系数与时间：跨数量级 → 对数均匀
    D = 10 ** rng.uniform(np.log10(default_ranges["D"][0]),
                          np.log10(default_ranges["D"][1]), size=n)

    t = 10 ** rng.uniform(np.log10(default_ranges["t"][0]),
                          np.log10(default_ranges["t"][1]), size=n)

    # -------- 公式计算（基于 python_expr 等价实现）--------
    i_clean = F * (c_n1 - c_n) * np.sqrt(D / (pi * t))

    # -------- 噪声 --------
    if noise_std is not None:
        i_val = i_clean + rng.normal(0.0, noise_std * np.std(i_clean), size=n)
    else:
        i_val = i_clean

    # -------- 保存 CSV --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["F", "c_n", "c_n1", "D", "t", "pi", "i"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for k in range(n):
            writer.writerow([F[k], c_n[k], c_n1[k], D[k], t[k], pi[k], i_val[k]])

    return out_path


def generate_formula183_data(
    n: int = 1500,
    new_idx: int = 183,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    对应公式：
    G_L* = G2* + V1 / ( 1/(G1* - G2*) +
            (6 (K2* + 2G2*) V2) / (5 (3K2* + 4G2*) G2*) )

    含义：
        复合材料等效剪切模量的微观力学模型表达式，
        体现两相模量差、基体体积模量以及体积分数的耦合影响。

    复杂度：
        强非线性 + 多层分式嵌套 + 参数强耦合
        👉 推荐样本量 1000–3000
        👉 默认 n = 1500
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n must be positive")

    default_ranges = {
        "G_1_star": (1e6, 1e12),
        "G_2_star": (1e6, 1e12),
        "K_2_star": (1e6, 1e12),
        "V_1": (0.0, 1.0),
        "V_2": (0.0, 1.0),
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # -------- 体积分数（保证物理合理：V1 + V2 = 1）--------
    V1 = rng.uniform(*default_ranges["V_1"], size=n)
    V2 = 1.0 - V1

    # -------- 模量（跨数量级 → log-uniform）--------
    def log_uniform(low, high, size):
        return 10 ** rng.uniform(np.log10(low), np.log10(high), size=size)

    G1 = log_uniform(*default_ranges["G_1_star"], n)
    G2 = log_uniform(*default_ranges["G_2_star"], n)
    K2 = log_uniform(*default_ranges["K_2_star"], n)

    # 避免 G1 ≈ G2 导致分母数值爆炸
    eps = 1e-9
    close_mask = np.isclose(G1, G2, rtol=0, atol=eps)
    G1[close_mask] *= 1.05

    # -------- 公式计算 --------
    denom = (1.0 / (G1 - G2)) + (6 * (K2 + 2 * G2) * V2) / (5 * (3 * K2 + 4 * G2) * G2)
    G_L_clean = G2 + V1 / denom

    # -------- 噪声 --------
    if noise_std is not None:
        G_L = G_L_clean + rng.normal(0.0, noise_std * np.std(G_L_clean), size=n)
    else:
        G_L = G_L_clean

    # -------- 保存 --------
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["G_1_star", "G_2_star", "K_2_star", "V_1", "V_2", "G_L_star"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([G1[i], G2[i], K2[i], V1[i], V2[i], G_L[i]])

    return out_path


def generate_formula280_data(
    n: int = 1200,
    new_idx: int = 280,
    out_dir: str = "data",
    seed: int | None = 42,
    ranges: dict | None = None,
    noise_std: float | None = None,
) -> str:
    """
    Bridgman 颈缩修正公式数据生成

    公式：
        sigma = sigma_av / ((1 + 2R/r_n) * ln(1 + r_n/(2R)))

    含义：
        用于拉伸试样发生颈缩后，将“平均轴向应力”修正为
        更接近真实三轴应力状态下的等效应力。

    特点：
        - 强非线性
        - 含对数项与几何比值 R/r_n
        - 对 r_n → 0 或 R → 0 较敏感
    """

    import os
    import csv
    import numpy as np

    if n <= 0:
        raise ValueError("n must be positive")

    default_ranges = {
        "sigma_av": (1e7, 1.5e9),
        "R": (1e-4, 1e-2),
        "r_n": (1e-4, 5e-3),
    }

    if ranges is not None:
        default_ranges.update(ranges)

    rng = np.random.default_rng(seed)

    # --- 采用对数均匀分布（几何尺寸跨数量级） ---
    def log_uniform(low, high, size):
        return 10 ** rng.uniform(np.log10(low), np.log10(high), size=size)

    sigma_av = log_uniform(*default_ranges["sigma_av"], n)
    R = log_uniform(*default_ranges["R"], n)
    r_n = log_uniform(*default_ranges["r_n"], n)

    # --- 避免极端比值造成 ln(1 + r_n/(2R)) → 0 ---
    ratio = r_n / (2 * R)
    ratio = np.clip(ratio, 1e-6, None)

    denom = (1 + 2 * R / r_n) * np.log(1 + ratio)
    sigma_clean = sigma_av / denom

    # --- 可选噪声 ---
    if noise_std is not None:
        sigma = sigma_clean + rng.normal(0.0, noise_std * np.std(sigma_clean), size=n)
    else:
        sigma = sigma_clean

    # --- 保存 ---
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["sigma_av", "R", "r_n", "sigma"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([sigma_av[i], R[i], r_n[i], sigma[i]])

    return out_path

def generate_formula296_data(
    n: int = 2000,
    new_idx: int = 296,
    out_dir: str = "data",
    seed: int | None = 42,
    noise_std: float | None = None,
):
    """
    无量纲位错强化屈服模型数据生成

    无量纲公式：
        tau_hat = tau_m_hat +
                  1 / (2.38*pi*sqrt(1-nu)) * ln(r0_hat) / x_hat

    其中：
        tau_hat   = tau_y / G
        tau_m_hat = tau_m / G
        x_hat     = x / b
        r0_hat    = r0 / b
    """

    import os
    import csv
    import numpy as np

    rng = np.random.default_rng(seed)

    # ---- 无量纲变量采样范围 ----
    tau_m_hat = 10 ** rng.uniform(-4, -1, n)   # 0.0001 ~ 0.1
    x_hat = 10 ** rng.uniform(1, 4, n)         # 10 ~ 10000
    r0_hat = 10 ** rng.uniform(1, 5, n)        # 10 ~ 1e5
    nu = rng.uniform(0.2, 0.35, n)

    pi = np.pi

    tau_clean = tau_m_hat + (1 / (2.38 * pi * np.sqrt(1 - nu))) * np.log(r0_hat) / x_hat

    if noise_std is not None:
        tau_hat = tau_clean + rng.normal(0.0, noise_std * np.std(tau_clean), size=n)
    else:
        tau_hat = tau_clean

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["tau_m_hat", "r0_hat", "x_hat", "nu", "tau_hat"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([tau_m_hat[i], r0_hat[i], x_hat[i], nu[i], tau_hat[i]])

    return out_path

def generate_formula199_data(
    n: int = 2000,
    new_idx: int = 199,
    out_dir: str = "data",
    seed: int | None = 42,
    noise_std: float | None = None,
):
    """
    理想混合熵 无量纲形式

        s = -x ln x - (1-x) ln(1-x)

    其中 s = S/(Nk)
    """

    import os
    import csv
    import numpy as np

    rng = np.random.default_rng(seed)

    # 避免 ln(0)
    eps = 1e-6
    x = rng.uniform(eps, 1 - eps, n)

    s_clean = -x * np.log(x) - (1 - x) * np.log(1 - x)

    if noise_std is not None:
        s = s_clean + rng.normal(0.0, noise_std * np.std(s_clean), size=n)
    else:
        s = s_clean

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["x", "s"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([x[i], s[i]])

    return out_path


def generate_formula293_data(
    n: int = 2000,
    new_idx: int = 293,
    out_dir: str = "data",
    seed: int | None = 42,
    noise_std: float | None = None,
):
    """
    裂纹尖端塑性区形状（无量纲）

        ρ = cos²(θ/2) * [4(1-ν+ν²) - 3cos²(θ/2)]

    其中
        ρ = r_y / (K_I² / (2πσ_y²))
    """

    import os
    import csv
    import numpy as np

    rng = np.random.default_rng(seed)

    theta = rng.uniform(-np.pi, np.pi, n)
    nu = rng.uniform(0.2, 0.35, n)

    c2 = np.cos(theta / 2.0) ** 2
    rho_clean = c2 * (4 * (1 - nu + nu**2) - 3 * c2)

    if noise_std is not None:
        rho = rho_clean + rng.normal(0.0, noise_std * np.std(rho_clean), size=n)
    else:
        rho = rho_clean

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{new_idx}-{n}.csv")

    header = ["theta", "nu", "rho"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([theta[i], nu[i], rho[i]])

    return out_path


# 示例用法：
if __name__ == "__main__":
    generate_formula293_data(seed=293)

