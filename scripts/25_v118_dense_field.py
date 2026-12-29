"""v1.18 全轴 1-lu 壁面剪切场反演：局地相速、稳定行波段、传递函数与反射检验。

为什么做
--------
v1.17 §32.7 把下一步写成「(a) 双波拟合或把站点加密到 Δx=10 lu（一次 70T 重跑）；
(b) 用 A(x)e^{iφ(x)} 反推 τ_− 对 Cl 的传递函数（纯分析）」。

但 `results/v117_tau_spectrum.npz` 里 `tau_low/tau_up` 本来就是 **全长 320 个壁面节点**
（Δx=1 lu）的时程；v1.17 只取了 14 个剖面站（x=10,30,…,270，Δx=20 lu）做 lock-in，
于是人为把空间 Nyquist 压到 k_nyq=π/20=0.157 rad/lu、把 λ=4.74D 当成了"单一波长"。
这一轮不跑 LBM，直接用同一份 npz 的 **全 320 点** 做纯分析：
1. 全轴 lock-in 复振幅 C(x)=A(x)e^{iφ(x)}（反对称 τ_− 在 f0；对称 τ_+ 在 2f0 备用）；
2. 相位线性度 / 局地波数 k(x) 扫描 —— 检验"整段 wake 是不是单一平面波"；
3. 用滑窗找最像平面波的 40 lu 稳定段（预登记规则：残差 std 最小的窗口），
   给出该段的 k、λ、c，并与 v1.16 剖面**中心线速度** u_cl（y=ny/2=40）和
   剖面峰值 u_max（v1.16 的 u_core）对照；
4. 波数模型比较（BIC）：M1 单一下游行波 / M2 入射+反射（相同 |k|，驻波型）/
   M3 行波+空间常数偏移 / M4 两个下行波 —— 检验反射假说；
5. 传递函数 H(x)=C_τ−(x)/C_Cl：幅比（按局地平均剪切归一）与相位延迟沿 x；
6. 2f0 对称分量的空间波数 k2，检验"二次谐波"关系 k2≈2k1。

预登记判据（先写死，汇总不改）
------------------------------
- 相位线性度：wake 窗 x∈[90,285]（圆柱下游 x≥88，sponge 从 nx−32=288 起）上
  对 unwrapped φ(x) 做直线拟合；残差 std ≤0.10 rad ⇒ `single_plane_wave`，否则 `phase_curved`。
- 稳定行波段：宽 40 lu 的滑窗（步长 1 lu）在 [90,285] 内取残差 std 最小者；
  `stable_travelling_band` 当且仅当 残差 std ≤0.05 rad 且 段内 max/min 振幅 ≤2。
  稳健性：宽 30/40/50/60 lu 各取最优窗，k 的相对极差 ≤5% ⇒ `width_robust`。
- 对流速度归属：c/u_cl 与 c/u_max 都报；|c/u_cl−1| < |c/u_max−1| ⇒
  `closer_to_centerline`，否则 `closer_to_profile_peak`（不设硬 1.0 阈值，直接比偏差）。
- 反射：在 [90,285] 比较 M1–M4 的 BIC（n_obs=2N 实分量，p=3/5/5/6）。
  `reflection_supported` 当且仅当 BIC(M2) ≤ BIC(M1)−10 且 M2 的 R=|B−|/|B+| ≥0.2；
  BIC(M2) ≤ BIC(M1)−2 且 R≥0.15 ⇒ `reflection_marginal`；否则 `no_reflection_evidence`。
  winner 按最小 BIC。
- 谐波：在**同一个**稳定行波段内对 τ_+ 的 2f0 相位（按 amp·R² 加权）做直线拟合得 k2；
  |k2/(2k1)−1| ≤0.15 ⇒ `consistent_within_15pct`，否则 `harmonic_inconsistent`。
- 传递函数只定义在 no_slip 臂；free_slip 臂 τ_w≡0（解析），与 v1.12 壁面 Δ 的
  "传递函数对照"不可做，不去造。

口径
----
- t 以 T_ref 为单位（T_ref=824.606 步，同 v1.16/v1.17）；f0=Cl 记录段谱峰（1.2783975/T）。
- lock-in 复用 v1.17 的 `lockin_fit`；τ_−=(τ_low−τ_up)/2，τ_+=(τ_low+τ_up)/2。
- 相位沿 +x 递减为下游行波：y≈A cos(ωt+φ0−k x)，k>0。
- 空间 Nyquist：全轴 Δx=1 lu ⇒ k_nyq=π rad/lu（不再受 14 站 20 lu 的 0.157 限制）。
- 中心线速度 u_cl(x)：v1.17 npz 的 prof（记录段平均）在 y=40 的值；u_max(x)=剖面的
  max（即 v1.16 的 u_core，在 y≈13–16 的肩部峰，不是尾迹中心线）。
- 模型拟合都在记录段 40–70T 的 lock-in 复振幅上做，不涉及新的 LBM。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lbm.postprocess import literature_st  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "v117_cache"
NPZ_IN = RESULTS / "v117_tau_spectrum.npz"
NPZ_OUT = RESULTS / "v118_dense_field.npz"
SUMMARY = RESULTS / "v118_dense_field.json"
JSON_IN = RESULTS / "v117_tau_spectrum.json"
JSON_V116 = RESULTS / "v116_wallshear.json"

RE = 250.0
D = 16.0
U_IN = 0.1
T_TRANS = 40.0
T_REC = 30.0
NY = 80
Y_CENTER = 40
WAKE_LO, WAKE_HI = 90, 285
BAND_WIDTH = 40
BAND_RESID_TOL = 0.05
BAND_AMP_TOL = 2.0
GLOBAL_RESID_TOL = 0.10
LOCAL_HALF_WIDTH = 10
K_GRID = np.linspace(0.02, 0.16, 281)
K2_GRID = np.linspace(0.02, 0.16, 57)
K_SEP_MIN = 0.008
HARMONIC_TOL = 0.15


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 纯函数
def _as_1d(x, phase, name_x="x", name_p="phase"):
    x = np.asarray(x, dtype=float)
    p = np.asarray(phase, dtype=float)
    if x.ndim != 1 or p.ndim != 1 or x.size != p.size:
        raise ValueError(f"{name_x}/{name_p} 必须同为 1D 且等长")
    if x.size < 3:
        raise ValueError("至少需要 3 个点")
    return x, p


def phase_line_fit(x, phase, lo: float, hi: float) -> dict:
    """在 [lo,hi] 内对相位做解缠+直线拟合，返回 k=-slope 与残差。"""
    x, p = _as_1d(x, phase)
    m = (x >= lo) & (x <= hi) & np.isfinite(p)
    if int(m.sum()) < 3:
        raise ValueError("窗口内有效点不足 3")
    xs, ps = x[m], np.unwrap(p[m])
    A = np.vstack([xs, np.ones_like(xs)]).T
    slope, icpt = np.linalg.lstsq(A, ps, rcond=None)[0]
    res = ps - (slope * xs + icpt)
    return {"k": float(-slope), "intercept": float(icpt),
            "residual_std": float(res.std()),
            "residual_max": float(np.abs(res).max()),
            "n": int(m.sum())}


def sliding_phase_windows(x, phase, width: int, lo: float, hi: float,
                          step: int = 1) -> list[dict]:
    """宽 width lu 的滑窗（起点 t 满足 [t,t+width]⊂[lo,hi]）逐窗拟合。"""
    x, p = _as_1d(x, phase)
    if width <= 0 or step <= 0:
        raise ValueError("width/step 必须为正")
    if hi - lo < width:
        raise ValueError("区间短于窗宽")
    out = []
    t = int(np.ceil(lo))
    while t + width <= hi:
        w = (x >= t) & (x <= t + width) & np.isfinite(p)
        if int(w.sum()) >= 3:
            fit = phase_line_fit(x, p, t, t + width)
            out.append({"x0": t, "x1": t + width, **fit})
        t += step
    return out


def best_phase_window(x, phase, amp, width: int = BAND_WIDTH,
                      lo: float = WAKE_LO, hi: float = WAKE_HI) -> dict:
    """滑窗中取残差 std 最小者，并附段内振幅变化比 max/min。"""
    x, p = _as_1d(x, phase)
    a = np.asarray(amp, dtype=float)
    if a.shape != x.shape:
        raise ValueError("amp 与 x 不等长")
    wins = sliding_phase_windows(x, p, width, lo, hi)
    if not wins:
        raise ValueError("无有效窗口")
    best = min(wins, key=lambda r: r["residual_std"])
    m = (x >= best["x0"]) & (x <= best["x1"]) & (a > 0)
    if int(m.sum()) < 3:
        raise ValueError("最优窗口内正振幅点不足")
    best = dict(best)
    best["amp_min"] = float(a[m].min())
    best["amp_max"] = float(a[m].max())
    best["amp_variation"] = float(a[m].max() / a[m].min())
    return best


def local_wavenumber(x, phase, half_width: int = LOCAL_HALF_WIDTH,
                     lo: float = WAKE_LO, hi: float = WAKE_HI) -> dict:
    """中心差分式局部波数：每个中心 c 在 [c−hw,c+hw] 内线性拟合。"""
    x, p = _as_1d(x, phase)
    if half_width <= 0:
        raise ValueError("half_width 必须为正")
    centers, ks, rss = [], [], []
    for c in range(int(np.ceil(lo + half_width)), int(np.floor(hi - half_width)) + 1):
        w = (x >= c - half_width) & (x <= c + half_width) & np.isfinite(p)
        if int(w.sum()) < 5:
            continue
        xs, ps = x[w], np.unwrap(p[w])
        slope = np.polyfit(xs, ps, 1)[0]
        res = ps - np.polyval(np.polyfit(xs, ps, 1), xs)
        centers.append(c)
        ks.append(float(-slope))
        rss.append(float(res.std()))
    if not ks:
        raise ValueError("无有效中心点")
    ks = np.asarray(ks)
    i_min, i_max = int(np.argmin(ks)), int(np.argmax(ks))
    return {"x": centers, "k": ks, "residual_std": rss,
            "k_min": float(ks[i_min]), "k_min_x": int(centers[i_min]),
            "k_max": float(ks[i_max]), "k_max_x": int(centers[i_max])}


def bic_from_rss(rss: float, n_obs: int, n_params: int) -> float:
    """BIC = n·ln(RSS/n) + p·ln(n)（n_obs 为实观测数）。"""
    if not (rss > 0) or n_obs <= 0 or n_params <= 0:
        raise ValueError("rss/n_obs/n_params 必须为正")
    return float(n_obs * np.log(rss / n_obs) + n_params * np.log(n_obs))


def _ls(E: np.ndarray, C: np.ndarray):
    B, *_ = np.linalg.lstsq(E, C, rcond=None)
    pred = E @ B
    return B, float(np.sum(np.abs(C - pred) ** 2))


def compare_wave_models(x, amp, phase, kgrid=K_GRID, k2grid=K2_GRID,
                        k_sep_min: float = K_SEP_MIN) -> dict:
    """在同一 wake 窗比较 M1–M4 四个线性波模型（复振幅 LS，BIC 定标）。

    M1: B e^{-ikx}（k 自由）
    M2: B+ e^{-ikx} + B− e^{+ikx}（相同 |k|，入射+反射）
    M3: B e^{-ikx} + D（下行波 + 空间常数）
    M4: B1 e^{-ik1 x} + B2 e^{-ik2 x}（两个下行波，k2−k1≥k_sep_min）
    """
    x, p = _as_1d(x, phase)
    a = np.asarray(amp, dtype=float)
    if a.shape != x.shape or np.any(a < 0):
        raise ValueError("amp 必须非负且与 x 等长")
    kg = np.asarray(kgrid, dtype=float)
    k2g = np.asarray(k2grid, dtype=float)
    if kg.size < 2 or k2g.size < 2:
        raise ValueError("波数网格太小")
    C = a * np.exp(1j * p)
    tot = float(np.sum(np.abs(C) ** 2))
    if not (tot > 0):
        raise ValueError("总功率为 0")
    N = int(x.size)
    n_obs = 2 * N

    best1 = None
    for k in kg:
        B, rss = _ls(np.exp(-1j * k * x)[:, None], C)
        if best1 is None or rss < best1[0]:
            best1 = (rss, float(k), complex(B[0]))
    best2 = None
    for k in kg:
        E = np.column_stack([np.exp(-1j * k * x), np.exp(1j * k * x)])
        B, rss = _ls(E, C)
        if best2 is None or rss < best2[0]:
            best2 = (rss, float(k), complex(B[0]), complex(B[1]))
    best3 = None
    for k in kg:
        E = np.column_stack([np.exp(-1j * k * x), np.ones_like(x)])
        B, rss = _ls(E, C)
        if best3 is None or rss < best3[0]:
            best3 = (rss, float(k), complex(B[0]), complex(B[1]))
    best4 = None
    for ka in k2g:
        for kb in k2g:
            if kb - ka < k_sep_min:
                continue
            E = np.column_stack([np.exp(-1j * ka * x), np.exp(-1j * kb * x)])
            B, rss = _ls(E, C)
            if best4 is None or rss < best4[0]:
                best4 = (rss, float(ka), float(kb), complex(B[0]), complex(B[1]))
    models = {
        "M1": {"label": "single_downstream_wave", "n_params": 3,
               "rss": best1[0], "rel_rss": best1[0] / tot,
               "bic": bic_from_rss(best1[0], n_obs, 3),
               "params": {"k": best1[1], "abs_B": abs(best1[2])}},
        "M2": {"label": "counterprop_reflection", "n_params": 5,
               "rss": best2[0], "rel_rss": best2[0] / tot,
               "bic": bic_from_rss(best2[0], n_obs, 5),
               "params": {"k": best2[1],
                          "R": abs(best2[3]) / max(abs(best2[2]), 1e-300),
                          "phase_diff": float(np.angle(best2[3] / best2[2]))
                          if abs(best2[2]) > 0 else float("nan")}},
        "M3": {"label": "wave_plus_spatial_offset", "n_params": 5,
               "rss": best3[0], "rel_rss": best3[0] / tot,
               "bic": bic_from_rss(best3[0], n_obs, 5),
               "params": {"k": best3[1],
                          "D_over_B": abs(best3[3]) / max(abs(best3[2]), 1e-300)}},
        "M4": {"label": "two_downstream_waves", "n_params": 6,
               "rss": best4[0], "rel_rss": best4[0] / tot,
               "bic": bic_from_rss(best4[0], n_obs, 6),
               "params": {"k1": best4[1], "k2": best4[2],
                          "abs_B1": abs(best4[3]), "abs_B2": abs(best4[4])}},
    }
    return {"models": models, "n_obs": n_obs, "window": [float(x.min()), float(x.max())]}


def reflection_verdict(fit: dict, delta_bic: float = 10.0,
                       delta_marginal: float = 2.0, r_min: float = 0.2,
                       r_marginal: float = 0.15) -> dict:
    """从 M1/M2 的 BIC 差与 R 给反射标签，并按最小 BIC 给 winner。"""
    ms = fit["models"]
    if not all(k in ms for k in ("M1", "M2", "M3", "M4")):
        raise ValueError("缺模型")
    d_m1 = ms["M1"]["bic"]
    d_m2 = ms["M2"]["bic"]
    r = float(ms["M2"]["params"]["R"])
    diff = float(d_m2 - d_m1)               # <0 表示 M2 更好
    if diff <= -delta_bic and r >= r_min:
        label = "reflection_supported"
    elif diff <= -delta_marginal and r >= r_marginal:
        label = "reflection_marginal"
    else:
        label = "no_reflection_evidence"
    winner = min(ms, key=lambda k: ms[k]["bic"])
    return {"verdict": label, "winner": winner,
            "winner_label": ms[winner].get("label", winner),
            "R_reflection": r, "delta_bic_M2_minus_M1": diff}


def centerline_velocity(prof: np.ndarray, y_center: int = Y_CENTER) -> dict:
    """记录段平均剖面 → 各站中心线速度与剖面峰值（(ny,n_station)）。"""
    p = np.asarray(prof, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("prof 需 (ny, n_station)")
    if not (0 <= y_center < p.shape[0]):
        raise ValueError("y_center 越界")
    return {"u_cl": p[y_center, :].copy(), "u_max": p.max(axis=0),
            "y_max": p.argmax(axis=0)}


def convection_verdict(c_phase: float, u_cl: float, u_max: float) -> dict:
    """比较相速更贴近中心线速度还是剖面峰值。"""
    if not (c_phase > 0 and u_cl > 0 and u_max > 0):
        raise ValueError("速度必须为正")
    r_cl, r_max = c_phase / u_cl, c_phase / u_max
    closer = "closer_to_centerline" if abs(r_cl - 1.0) < abs(r_max - 1.0) \
        else "closer_to_profile_peak"
    return {"c_over_u_cl": float(r_cl), "c_over_u_max": float(r_max),
            "dev_cl": float(abs(r_cl - 1.0)), "dev_max": float(abs(r_max - 1.0)),
            "label": closer}


def harmonic_verdict(k1: float, k2: float, tol: float = HARMONIC_TOL) -> dict:
    """2f0 空间波数是否等于基频波数的 2 倍（±tol 相对容差）。"""
    if not (k1 > 0 and k2 > 0):
        raise ValueError("k1/k2 必须为正")
    ratio = k2 / (2.0 * k1)
    dev = abs(ratio - 1.0)
    return {"k2_over_2k1": float(ratio), "dev_from_2": float(k2 / k1 - 2.0),
            "c2_over_c1": float(2.0 * k1 / k2),
            "label": "consistent_within_15pct" if dev <= tol
            else "harmonic_inconsistent"}


def transfer_function(amp_tau, phase_tau, mean_tau, cl_amp, cl_phase,
                      x=None) -> dict:
    """H(x)=C_τ/C_Cl：归一化幅比 A/(mean·A_Cl) 与相位延迟（解缠）。"""
    a = np.asarray(amp_tau, dtype=float)
    p = np.asarray(phase_tau, dtype=float)
    m = np.asarray(mean_tau, dtype=float)
    if not (a.shape == p.shape == m.shape) or a.ndim != 1:
        raise ValueError("amp/phase/mean 必须同为等长 1D")
    if not (cl_amp > 0):
        raise ValueError("cl_amp 必须为正")
    amp_norm = np.where(m > 0, a / np.maximum(m, 1e-300) / cl_amp, np.nan)
    if x is None:
        x = np.arange(a.size, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.shape != a.shape:
        raise ValueError("x 与 amp 不等长")
    ok = np.isfinite(p) & (a > 0)
    lag = np.full(a.size, np.nan)
    if ok.any():
        idx = np.where(ok)[0]
        raw = p[idx] - cl_phase
        lag[idx] = np.unwrap(raw)
    return {"x": x, "amp_norm": amp_norm, "phase_lag_unwrapped": lag,
            "phase_lag_wrapped": np.angle(np.exp(1j * (p - cl_phase)))}


# ---------------------------------------------------------------- 数据汇总
def compute_fields() -> dict:
    """全轴 320 点 lock-in（复用 v1.17 函数与 npz）。"""
    if not NPZ_IN.exists():
        raise SystemExit(f"缺 {NPZ_IN.name}，先跑 24 --run")
    v117 = _load("v117", "scripts/24_v117_tau_spectrum.py")
    z = np.load(NPZ_IN)
    t = z["t"].astype(float)
    cl = z["cl"].astype(float)
    tl = z["tau_low"].astype(float)
    tu = z["tau_up"].astype(float)
    prof = z["prof"].astype(float)
    m = t >= T_TRANS
    tr = t[m]
    clr = cl[m]
    sp = v117.spectrum_peak(tr, clr, v117.freq_of_st(0.05),
                            v117.freq_of_st(0.6))
    f0 = float(sp["f_peak"])
    st0 = float(v117.st_of_freq(f0))
    cl_li = v117.lockin_fit(tr, clr, f0)
    anti = (tl - tu) / 2.0
    sym = (tl + tu) / 2.0
    nx = tl.shape[1]
    amp = np.full(nx, np.nan); ph = np.full(nx, np.nan); r2 = np.full(nx, np.nan)
    mean = np.full(nx, np.nan)
    amp2 = np.full(nx, np.nan); ph2 = np.full(nx, np.nan); r22 = np.full(nx, np.nan)
    amp_s = np.full(nx, np.nan); ph_s = np.full(nx, np.nan); r2_s = np.full(nx, np.nan)
    for x in range(nx):
        la = v117.lockin_fit(tr, anti[m, x], f0)
        ls = v117.lockin_fit(tr, sym[m, x], f0)
        l2 = v117.lockin_fit(tr, sym[m, x], 2.0 * f0)
        amp[x], ph[x], r2[x] = la["amp"], la["phase"], la["r2"]
        amp_s[x], ph_s[x], r2_s[x] = ls["amp"], ls["phase"], ls["r2"]
        amp2[x], ph2[x], r22[x] = l2["amp"], l2["phase"], l2["r2"]
        mean[x] = float(np.mean(0.5 * (tl[m, x] + tu[m, x])))
    return {"t": t, "m": m, "tr": tr, "f0": f0, "st0": st0, "sp_cl": sp,
            "cl_li": cl_li, "anti": anti[m], "sym": sym[m],
            "amp": amp, "phase": ph, "r2": r2, "mean": mean,
            "amp_sym": amp_s, "phase_sym": ph_s, "r2_sym": r2_s,
            "amp_2f": amp2, "phase_2f": ph2, "r2_2f": r22,
            "prof": prof, "prof_rec": prof[m], "x_stations": z["x_stations"].astype(int)}


def summarize() -> dict:
    v117 = _load("v117", "scripts/24_v117_tau_spectrum.py")
    F = compute_fields()
    x = np.arange(F["amp"].size, dtype=float)
    amp, ph, r2 = F["amp"], F["phase"], F["r2"]
    mean = F["mean"]
    f0, st0 = F["f0"], F["st0"]
    T_REF = float(v117.T_REF)
    omega = 2.0 * np.pi * f0 / T_REF

    # 与 v1.17 的 14 站逐位/数值核对
    j117 = json.loads(JSON_IN.read_text(encoding="utf-8"))
    st = j117["stations"]
    xs_ref = np.asarray(st["x"], float)
    diffs = {}
    for key, arr in (("amp", amp), ("phase", ph), ("r2", r2)):
        ref = np.asarray(st[f"{key}_anti"], float)
        idx = xs_ref.astype(int)
        diffs[key] = float(np.nanmax(np.abs(arr[idx] - ref)))
    wake_mask = (x >= WAKE_LO) & (x <= WAKE_HI)
    cross = {
        "n_x": int(x.size), "wake": [WAKE_LO, WAKE_HI],
        "max_abs_diff_amp": diffs["amp"],
        "max_abs_diff_phase": diffs["phase"],
        "max_abs_diff_r2": diffs["r2"],
        "same_as_v117": bool(max(diffs.values()) <= 1e-12),
        "r2_wake_min": float(np.nanmin(r2[wake_mask])),
        "r2_wake_median": float(np.nanmedian(r2[wake_mask])),
        "r2_wake_max": float(np.nanmax(r2[wake_mask])),
        "f0": f0, "st0": st0,
    }

    # 全局相位线性度（wake 90–285）
    gfit = phase_line_fit(x, ph, WAKE_LO, WAKE_HI)
    g_lambda = 2.0 * np.pi / gfit["k"]
    g_c = omega / gfit["k"]
    global_phase = {
        "lo": WAKE_LO, "hi": WAKE_HI, "n": gfit["n"],
        "k": gfit["k"], "wavelength_lu": g_lambda,
        "wavelength_over_D": g_lambda / D,
        "phase_speed": g_c, "phase_speed_over_U": g_c / U_IN,
        "residual_std_rad": gfit["residual_std"],
        "residual_max_rad": gfit["residual_max"],
        "verdict": "single_plane_wave" if gfit["residual_std"] <= GLOBAL_RESID_TOL
        else "phase_curved",
    }

    # 40 lu 最优窗 + 宽 30/40/50/60 敏感性
    band = best_phase_window(x, ph, amp, BAND_WIDTH, WAKE_LO, WAKE_HI)
    w_sens = []
    for w in (30, 40, 50, 60):
        b = best_phase_window(x, ph, amp, w, WAKE_LO, WAKE_HI)
        w_sens.append({"width": w, "x0": b["x0"], "x1": b["x1"],
                       "k": b["k"], "residual_std": b["residual_std"],
                       "amp_variation": b["amp_variation"]})
    ks = np.asarray([r["k"] for r in w_sens])
    k_spread = float((ks.max() - ks.min()) / np.median(ks))
    bk = band["k"]
    b_lambda = 2.0 * np.pi / bk
    b_c = omega / bk
    band_ok = (band["residual_std"] <= BAND_RESID_TOL
               and band["amp_variation"] <= BAND_AMP_TOL)
    stable_band = {
        "width": BAND_WIDTH, "x0": band["x0"], "x1": band["x1"],
        "center": 0.5 * (band["x0"] + band["x1"]),
        "k": bk, "wavelength_lu": b_lambda,
        "wavelength_over_D": b_lambda / D,
        "phase_speed": b_c, "phase_speed_over_U": b_c / U_IN,
        "residual_std_rad": band["residual_std"],
        "residual_max_rad": band["residual_max"],
        "amp_min": band["amp_min"], "amp_max": band["amp_max"],
        "amp_variation": band["amp_variation"],
        "verdict": "stable_travelling_band" if band_ok else "no_stable_band",
        "width_sensitivity": w_sens,
        "width_k_spread_pct": k_spread * 100.0,
        "width_robust": bool(k_spread <= 0.05),
    }

    # 局地波数剖面（21 lu 滑窗，step=1）
    loc = local_wavenumber(x, ph, LOCAL_HALF_WIDTH, WAKE_LO, WAKE_HI)
    # JSON 里只放每 5 lu 的稀疏剖面，完整数组进 npz
    sparse = [{"x": loc["x"][i], "k": float(loc["k"][i])}
              for i in range(0, len(loc["x"]), 5)]
    local_summary = {
        "half_width_lu": LOCAL_HALF_WIDTH,
        "k_min": loc["k_min"], "k_min_x": loc["k_min_x"],
        "k_max": loc["k_max"], "k_max_x": loc["k_max_x"],
        "profile_every5": sparse,
    }

    # 对流速度归属：中心线 vs 剖面峰值
    prof_mean = F["prof_rec"].mean(axis=0)          # (ny, n_station)
    cv = centerline_velocity(prof_mean, Y_CENTER)
    xp = F["x_stations"].astype(float)
    ccx = 0.5 * (band["x0"] + band["x1"])
    u_cl_c = float(np.interp(ccx, xp, cv["u_cl"]))
    u_max_c = float(np.interp(ccx, xp, cv["u_max"]))
    conv = convection_verdict(b_c, u_cl_c, u_max_c)
    v116_u = 0.11713404791249382                  # v1.17 JSON spatial.u_core_mid
    v117k = float(j117["spatial"]["k_downstream_rad_per_lu"])
    v117c = float(j117["spatial"]["phase_speed"])
    v117cu = float(j117["spatial"]["phase_speed_over_ucore_mid"])
    convection = {
        "band_center_x": ccx,
        "u_cl_at_center": u_cl_c, "u_max_at_center": u_max_c,
        "u_cl_stations": {str(int(k)): float(v) for k, v in zip(xp, cv["u_cl"])},
        "u_max_stations": {str(int(k)): float(v) for k, v in zip(xp, cv["u_max"])},
        "c_over_u_cl": conv["c_over_u_cl"],
        "c_over_u_max": conv["c_over_u_max"],
        "verdict": conv["label"],
        "v117_comparison": {
            "k_v117_14sta": v117k, "c_v117": v117c,
            "u_core_v117": v116_u, "c_over_ucore_v117": v117cu,
            "k_ratio_v117_over_band": v117k / bk,
            "u_ratio_max_over_cl": u_max_c / u_cl_c,
            "product": (v117k / bk) * (u_max_c / u_cl_c),
        },
    }

    # 模型比较（wake 90–285）+ 子段稳健性
    wsel = wake_mask
    models = compare_wave_models(x[wsel], amp[wsel], ph[wsel])
    rv = reflection_verdict(models)
    seg_models = []
    for lo, hi in ((100, 280), (120, 270), (90, 270), (110, 275)):
        w2 = (x >= lo) & (x <= hi)
        m2 = compare_wave_models(x[w2], amp[w2], ph[w2])
        r2v = reflection_verdict(m2)
        seg_models.append({"lo": lo, "hi": hi, "winner": r2v["winner"],
                           "verdict": r2v["verdict"],
                           "R": r2v["R_reflection"],
                           "delta_bic": r2v["delta_bic_M2_minus_M1"],
                           "bic": {k: m2["models"][k]["bic"] for k in m2["models"]}})
    reflection = {
        "window": [WAKE_LO, WAKE_HI], "n_obs": models["n_obs"],
        "models": models["models"],
        "verdict": rv["verdict"], "winner": rv["winner"],
        "winner_label": rv["winner_label"],
        "R_reflection": rv["R_reflection"],
        "delta_bic_M2_minus_M1": rv["delta_bic_M2_minus_M1"],
        "segments": seg_models,
    }

    # 2f0 对称分量在稳定段内的空间波数
    wb = (x >= band["x0"]) & (x <= band["x1"])
    xs_b = x[wb]
    pb = np.unwrap(F["phase_2f"][wb])
    ww = F["amp_2f"][wb] * np.nan_to_num(F["r2_2f"][wb])
    W = np.sqrt(np.maximum(ww, 0.0))
    Ab = np.vstack([xs_b, np.ones_like(xs_b)]).T
    sol = np.linalg.lstsq(Ab * W[:, None], pb * W, rcond=None)[0]
    res2 = pb - Ab @ sol
    k2 = float(-sol[0])
    lam2 = 2.0 * np.pi / k2
    hv = harmonic_verdict(bk, k2)
    # 全局（wake）k2 作为参考
    pw = np.unwrap(F["phase_2f"][wsel])
    xw = x[wsel]
    ww2 = F["amp_2f"][wsel] * np.nan_to_num(F["r2_2f"][wsel])
    W2 = np.sqrt(np.maximum(ww2, 0.0))
    Aw = np.vstack([xw, np.ones_like(xw)]).T
    k2_glob = float(-np.linalg.lstsq(Aw * W2[:, None], pw * W2, rcond=None)[0][0])
    harmonic = {
        "band": [band["x0"], band["x1"]],
        "k2": k2, "wavelength2_lu": lam2, "wavelength2_over_D": lam2 / D,
        "k2_over_k1": float(k2 / bk),
        "k2_over_2k1": hv["k2_over_2k1"],
        "dev_from_2": hv["dev_from_2"],
        "c2_over_c1": hv["c2_over_c1"],
        "c2_over_U": float(2.0 * omega / k2 / U_IN),
        "residual_std_rad": float(res2.std()),
        "r2_median": float(np.nanmedian(F["r2_2f"][wb])),
        "k2_wake": k2_glob,
        "k2_over_k1_wake": float(k2_glob / bk),
        "verdict": hv["label"],
    }

    # 传递函数（全轴），给关键站与稳定段中心的值
    tf = transfer_function(amp, ph, mean, F["cl_li"]["amp"],
                           F["cl_li"]["phase"], x=x)
    # 解缠的整周偏移任意：以稳定段中心的相位延迟为锚，落在 (-π, π]
    ci = int(round(ccx))
    shift = round(float(tf["phase_lag_unwrapped"][ci]) / (2.0 * np.pi)) * 2.0 * np.pi
    tf["phase_lag_unwrapped"] = tf["phase_lag_unwrapped"] - shift
    idx_st = xs_ref.astype(int)
    rel_amp = np.where(mean > 0, amp / np.maximum(mean, 1e-300), np.nan)
    transfer = {
        "cl_amp": float(F["cl_li"]["amp"]),
        "cl_phase": float(F["cl_li"]["phase"]),
        "cl_r2": float(F["cl_li"]["r2"]),
        "stations": [
            {"x": int(xi),
             "rel_amp": float(rel_amp[xi]),
             "amp_over_cl": float(amp[xi] / F["cl_li"]["amp"]),
             "amp_norm": float(tf["amp_norm"][xi]),
             "phase_lag_wrapped": float(tf["phase_lag_wrapped"][xi]),
             "phase_lag_continuous": float(tf["phase_lag_unwrapped"][xi]),
             "r2_anti": float(r2[xi])} for xi in idx_st
        ],
        "band_center": {
            "x": int(round(ccx)),
            "rel_amp": float(rel_amp[ci]),
            "amp_over_cl": float(amp[ci] / F["cl_li"]["amp"]),
            "amp_norm": float(tf["amp_norm"][ci]),
            "phase_lag_wrapped": float(tf["phase_lag_wrapped"][ci]),
            "phase_lag_continuous": float(tf["phase_lag_unwrapped"][ci]),
            "phase_lag_cycles_continuous": float(tf["phase_lag_unwrapped"][ci]
                                                 / (2.0 * np.pi)),
            "phase_lag_equivalent_negative":
                float(tf["phase_lag_wrapped"][ci] - 2.0 * np.pi),
        },
        "wall_condition_contrast": "v1.12 free-slip 臂 tau_w≡0（解析），无传递函数可对照",
    }

    # 保存稠密数组（供复算）
    np.savez_compressed(
        NPZ_OUT,
        x=x, amp_anti=amp, phase_anti=ph, r2_anti=r2, mean_tau=mean,
        rel_amp_anti=rel_amp,
        amp_sym=F["amp_sym"], phase_sym=F["phase_sym"], r2_sym=F["r2_sym"],
        amp_2f_sym=F["amp_2f"], phase_2f_sym=F["phase_2f"],
        r2_2f_sym=F["r2_2f"],
        transfer_amp_norm=tf["amp_norm"],
        transfer_phase_lag_unwrapped=tf["phase_lag_unwrapped"],
        local_k_x=np.asarray(loc["x"], int), local_k=np.asarray(loc["k"]),
        local_k_resid=np.asarray(loc["residual_std"]),
        x_stations=xp.astype(int), u_cl=cv["u_cl"], u_max=cv["u_max"],
        y_max=cv["y_max"],
    )

    out = {
        "protocol": {
            "re": RE, "d": D, "u_in": U_IN, "ny": NY, "y_center": Y_CENTER,
            "t_trans": T_TRANS, "t_rec": T_REC,
            "st_lit": float(literature_st(RE)), "T_ref": T_REF,
            "f0": f0, "st0": st0, "omega_rad_per_step": omega,
            "n_x": int(x.size), "dx_lu": 1,
            "k_nyquist_full": float(np.pi),
            "k_nyquist_14sta": float(np.pi / 20.0),
            "wake_window": [WAKE_LO, WAKE_HI],
            "band_width": BAND_WIDTH,
            "local_half_width": LOCAL_HALF_WIDTH,
            "band_resid_tol": BAND_RESID_TOL,
            "band_amp_tol": BAND_AMP_TOL,
            "global_resid_tol": GLOBAL_RESID_TOL,
            "harmonic_tol": HARMONIC_TOL,
        },
        "crosscheck_v117": cross,
        "global_phase": global_phase,
        "stable_band": stable_band,
        "local_wavenumber": local_summary,
        "convection": convection,
        "reflection": reflection,
        "harmonic_2f0": harmonic,
        "transfer": transfer,
        "verdict": {
            "phase": global_phase["verdict"],
            "band": stable_band["verdict"],
            "band_width_robust": stable_band["width_robust"],
            "convection": convection["verdict"],
            "reflection": reflection["verdict"],
            "winner": reflection["winner"],
            "winner_label": reflection["winner_label"],
            "harmonic": harmonic["verdict"],
        },
    }
    SUMMARY.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    make_figure(out, F, loc, band, tf)
    try:
        shown = SUMMARY.relative_to(ROOT)
    except ValueError:
        shown = SUMMARY
    print(f"summary -> {shown}", flush=True)
    print(f"crosscheck v1.17 same={cross['same_as_v117']} | phase: "
          f"k_global={gfit['k']:.4f} res={gfit['residual_std']:.3f} rad "
          f"({global_phase['verdict']})", flush=True)
    print(f"band [{band['x0']},{band['x1']}]: k={bk:.5f} lambda="
          f"{b_lambda:.2f} lu ({b_lambda / D:.2f}D) c/U={b_c / U_IN:.3f} "
          f"res={band['residual_std']:.4f} -> {stable_band['verdict']} "
          f"(width spread {k_spread * 100:.2f}%)", flush=True)
    print(f"convection: c/u_cl={conv['c_over_u_cl']:.3f} "
          f"c/u_max={conv['c_over_u_max']:.3f} -> {conv['label']}", flush=True)
    print(f"reflection: R={rv['R_reflection']:.3f} dBIC(M2-M1)="
          f"{rv['delta_bic_M2_minus_M1']:+.1f} -> {rv['verdict']} | "
          f"winner={rv['winner']} ({rv['winner_label']})", flush=True)
    print(f"harmonic: k2={k2:.4f} k2/k1={k2 / bk:.2f} c2/c1="
          f"{hv['c2_over_c1']:.2f} -> {hv['label']}", flush=True)
    return out


def make_figure(out, F, loc, band, tf) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.8),
                             constrained_layout=True)
    x = np.arange(F["amp"].size, dtype=float)
    rel = np.where(F["mean"] > 0, F["amp"] / np.maximum(F["mean"], 1e-300),
                   np.nan)
    b0, b1 = band["x0"], band["x1"]

    a = axes[0, 0]
    a.axvspan(72, 88, color="#bdc3c7", alpha=0.5, lw=0)
    a.axvspan(288, 320, color="#bdc3c7", alpha=0.5, lw=0)
    a.axvspan(b0, b1, color="#f9e79f", alpha=0.7, lw=0)
    a.plot(x, rel, "-", color="#c0392b", lw=1.3, label="A/mean(tau)")
    a.set_xlim(0, 319)
    a.set_xlabel("x / lu", fontsize=7.5)
    a.set_ylabel("A / mean(tau)", fontsize=7.5, color="#c0392b",
                 labelpad=1)
    a.tick_params(axis="y", labelcolor="#c0392b", labelsize=7)
    a2 = a.twinx()
    a2.plot(x, F["amp"] * 1e5, "--", color="#2980b9", lw=0.9,
            label="A x1e-5")
    a2.set_ylabel("A x1e5", fontsize=7.5, color="#2980b9")
    a2.tick_params(axis="y", labelcolor="#2980b9", labelsize=7)
    a.set_title(f"lock-in amplitude f0 (band {b0}-{b1} lu shaded)",
                fontsize=8.5)
    a.grid(alpha=0.25, lw=0.5)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=6.2, loc="upper left")

    b = axes[0, 1]
    lag = tf["phase_lag_unwrapped"]
    m = (x >= 80) & (x <= 290) & np.isfinite(lag)
    b.plot(x[m], lag[m], "-", color="#2c3e50", lw=1.2,
           label="dphi = phase(tau-) - phase(Cl)")
    # band fit line
    w = (x >= b0) & (x <= b1) & np.isfinite(lag)
    k_band = out["stable_band"]["k"]
    xs_b = x[w]
    ys = lag[w]
    coef = np.polyfit(xs_b - xs_b.mean(), ys, 1)
    b.plot(xs_b, np.polyval(coef, xs_b - xs_b.mean()), "--",
           color="#c0392b", lw=1.1, label=f"band fit k={k_band:.4f}")
    b.axvspan(b0, b1, color="#f9e79f", alpha=0.5, lw=0)
    b.set_xlabel("x / lu", fontsize=7.5)
    b.set_ylabel("phase lag / rad", fontsize=7.5)
    b.set_title(f"transfer phase lag (lambda={out['stable_band']['wavelength_over_D']:.2f}D, "
                f"c/U={out['stable_band']['phase_speed_over_U']:.2f})",
                fontsize=8.5)
    b.grid(alpha=0.25, lw=0.5)
    b.legend(fontsize=6.0, loc="lower left")

    c = axes[1, 0]
    c.plot(loc["x"], loc["k"], "-", color="#8e44ad", lw=1.3,
           label="local k (21 lu window)")
    c.axhline(k_band, color="#c0392b", ls="--", lw=0.9,
              label=f"band k={k_band:.4f}")
    c.axhline(out["global_phase"]["k"], color="#2980b9", ls=":", lw=0.9,
              label=f"wake global k={out['global_phase']['k']:.4f}")
    c.axhline(np.pi / 20.0, color="#7f7f7f", ls="-.", lw=0.7,
              label="k_nyq(14 sta, 20 lu)=0.157")
    c.axhline(0.0, color="#7f7f7f", lw=0.6)
    c.axvspan(b0, b1, color="#f9e79f", alpha=0.5, lw=0)
    c.set_xlim(80, 300)
    c.set_xlabel("x / lu", fontsize=7.5)
    c.set_ylabel("local k / (rad/lu)", fontsize=7.5)
    c.set_title("phase curvature: local wavenumber", fontsize=8.5)
    c.grid(alpha=0.25, lw=0.5)
    c.legend(fontsize=5.8, loc="upper left")

    d = axes[1, 1]
    ms = out["reflection"]["models"]
    keys = ["M1", "M2", "M3", "M4"]
    names = ["M1 single", "M2 refl", "M3 +offset", "M4 2-down"]
    vals = [ms[k]["rel_rss"] for k in keys]
    bics = [ms[k]["bic"] for k in keys]
    bars = d.bar(range(4), vals, color=["#7f8c8d", "#c0392b",
                                        "#f39c12", "#27ae60"], alpha=0.85)
    d.set_xticks(range(4))
    d.set_xticklabels(names, fontsize=7)
    d.set_ylabel("residual / total power", fontsize=7.5)
    d.set_title(f"wave models [{out['reflection']['window'][0]},"
                f"{out['reflection']['window'][1]}]: winner "
                f"{out['reflection']['winner']} "
                f"({out['reflection']['verdict']})", fontsize=8.5)
    bmin = min(bics)
    for i, (bar, v, bic) in enumerate(zip(bars, vals, bics)):
        d.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
               f"{v:.2f}\ndBIC={bic - bmin:+.0f}", ha="center", va="bottom",
               fontsize=6.2)
    d.set_ylim(0, max(vals) * 1.32)
    d.grid(alpha=0.25, lw=0.5, axis="y")

    fig.suptitle("v1.18 dense 1-lu wall-shear field (Re=250, no_slip, "
                 "from v1.17 npz)", fontsize=9)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES / "v118_dense_field.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    try:
        shown = out_png.relative_to(ROOT)
    except ValueError:
        shown = out_png
    print(f"figure -> {shown}", flush=True)


def smoke() -> None:
    """合成信号自检：相位拟合/窗选择/模型/BIC/谐波/对流标签。"""
    x = np.arange(90.0, 286.0)
    rng = np.random.default_rng(4)
    # 线性相位带（120–170 内嵌于缓弯相位）
    ph = 0.4 - 0.11 * (x - 90.0)
    ph = npload_wrap(ph)
    amp = 1.0 + 0.1 * rng.standard_normal(x.size)
    amp = np.abs(amp) + 0.2
    fit = phase_line_fit(x, ph, 120, 170)
    assert abs(fit["k"] - 0.11) < 1e-9 and fit["residual_std"] < 1e-9
    b = best_phase_window(x, ph, amp, 40, 90, 285)
    assert b["residual_std"] < 1e-6
    # 单下行波 + 噪声：M1 胜
    C = np.exp(-1j * 0.10 * x) + 0.02 * (rng.standard_normal(x.size)
                                          + 1j * rng.standard_normal(x.size))
    m = compare_wave_models(x, np.abs(C), np.angle(C))
    rv = reflection_verdict(m)
    assert rv["winner"] == "M1", rv
    # 入射+反射 R=0.4：M2 胜
    C2 = np.exp(-1j * 0.10 * x) + 0.4 * np.exp(1j * 0.10 * x) + 0.01 * (
        rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
    m2 = compare_wave_models(x, np.abs(C2), np.angle(C2))
    rv2 = reflection_verdict(m2)
    assert rv2["winner"] == "M2", rv2
    assert abs(rv2["R_reflection"] - 0.4) < 0.08
    assert rv2["verdict"] == "reflection_supported"
    # 两个下行波：M4 胜
    C4 = (np.exp(-1j * 0.085 * x) + 0.5 * np.exp(-1j * 0.125 * x)
          + 0.01 * (rng.standard_normal(x.size)
                    + 1j * rng.standard_normal(x.size)))
    m4 = compare_wave_models(x, np.abs(C4), np.angle(C4))
    assert reflection_verdict(m4)["winner"] == "M4"
    # 谐波：k2=2k1 通过，偏差 25% 不通过
    assert harmonic_verdict(0.11, 0.22)["label"] == "consistent_within_15pct"
    assert harmonic_verdict(0.11, 0.22 * 1.25)["label"] == "harmonic_inconsistent"
    # 对流标签
    cv = convection_verdict(0.09, 0.10, 0.13)
    assert cv["label"] == "closer_to_centerline"
    assert convection_verdict(0.09, 0.06, 0.10)["label"] == "closer_to_profile_peak"
    print("smoke ok")


def npload_wrap(p):
    return np.angle(np.exp(1j * np.asarray(p, dtype=float)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
    else:
        summarize()
