"""v1.17 壁面剪切的时空谱与升力谱相干（先修混叠，再问 τ_w 里有没有 ω_s）。

为什么做
--------
v1.16 §31.8 把「用已有 npz 做 τ_w 时空谱」列为下一步 (a)，理由写的是
"频率分辨率够到 St 的 1/3"。这个前提是错的，Nyquist 检验直接否掉它：

- 时间单位 T 由 literature_st(Re=250)=0.194032 定义（T=824.606 步），
  实测 St=0.249013 ⇒ 脱落频率 = 1.2834/T_ref、周期 = 642.6 步；
- v1.16 的 UZ_EVERY=400 ⇒ 每脱落周期只有 **1.606 个采样点**，
  采样 Nyquist St = D/(2·every·U) = **0.200** < 0.249 ⇒ 基频混叠到
  0.400 − 0.249 = **0.151**（0.778/T_ref），v1.16 序列里看到的谱峰
  0.798/T_ref 就是它。

所以「τ_w 里有没有脱落基频、和升力是否相干」只能重采：
- UZ_EVERY=100（Nyquist St=0.8 = 3.2×实测基频，能装下 1/2 次谐波）；
- 探针同时记 **Cl(t)、Cd(t)**（force3 只读缓存），与 τ_w(t,x) **严格同步**
  （同一 it、同一 sim.step() 之后、同一 macros() 快照）；
- 算例与 v1.16 完全一致（Re=250, nz=96, ny=80, Lz=6D, no_slip, 40T+30T,
  同种子）⇒ 轨迹必须逐位复现：`full` 统计与 v116_row.json 全等，且每 4 个
  采样点（400 步整数倍）的 τ_w 与 v1.16 npz 在 float32 舍入内相同。

要回答的问题（预登记判据见下）
------------------------------
1. τ_w 的脉动是不是脱落窄带：在 f0=Cl 谱峰处做单频 lock-in，
   R² = 单频谐波解释的方差占比（沿 14 个 x 站中位数）。
2. 反对称分量 τ_-=(τ_low−τ_up)/2（升力型，上下壁反相）与对称分量
   τ_+=(τ_low+τ_up)/2（阻力/呼吸型）哪个跟升力相干：
   γ²(Cl, τ_±) 在 f0 处的 Welch 相干（nperseg=32 点 ≈ 4.98 个脱落周期，
   50% 重叠，nseg=14），中位数跨 14 站。
3. 是否行波：f0 处复振幅 A(x)e^{iφ(x)} 的波数扫描给出 k、λ、相速度 c。

预登记判据（先写死，跑完不改）
------------------------------
- 主判据 `coherence_verdict`：γ²_med = median_x γ²(Cl, τ_-) at f0；
  γ²_95 = 1 − 0.05^{1/(nseg−1)}。γ²_med < max(0.2, γ²_95) ⇒ `incoherent`；
  max(0.2,γ²_95) ≤ γ²_med < 0.5 ⇒ `marginal`；≥0.5 ⇒ `coherent`。
- 奇偶性：`lift_parity` 当且仅当 γ²_med(anti) > γ²_med(sym) 且
  至少 10/14 站 anti > sym；否则记 `no_lift_parity`。
- 锁相解释率：median_x R²(anti) ≥0.5 `line_dominated`；0.2–0.5 `mixed`；
  <0.2 `broadband`；NaN `insufficient`。
- 行波：波数扫描有序度 r 配合置换检验（保留实际振幅、相位均匀随机 2000 次、
  种子固定）：p ≤0.01 `coherent_travelling_wave`；0.01–0.05 `partial`；>0.05
  `no_coherent_wave`。**不能拿 r 硬卡阈值**——扫描取最大使随机相位的 r 零分布
  中位数约 0.55–0.60（p95≈0.68–0.74），r=0.6 毫无显著性。
  **实现修正（2026-12-17，跑完复盘时发现，写明不改判据）**：首版把波段写成
  k∈[2π/200, 2π/16] 且只扫正号 `e^{i(φ−kx)}`，有两处错——① 上界 0.393 rad/lu
  超过空间 Nyquist k_nyq=π/Δx=0.157（20 lu 站距），允许了跨站 Δφ=4.63 rad 的
  混叠解（报出 λ=1.70D）；② 正号对应上行波，向下游传播的相位沿 +x 递减，
  应扫有符号 `k_d` 并取 `e^{i(φ+k_d x)}`。真实解是 Δφ−2π = −1.65 rad/站 ⇒
  k_d≈+0.083 rad/lu、λ≈76 lu≈4.7D、c≈1.2U（下游）。阈值 p 不变，仅改实现。
- 频率一致性：Cl 记录段谱峰 St 与 v1.16 `full`（60–70T、全步）St 的相对差
  ≤2% ⇒ `same_frequency`（>2% 记 `frequency_mismatch` 并照实报告）。
- 混叠审计：v1.16 npz 实测峰 St 与 aliasing 预测 0.151 的相对差 ≤10% ⇒
  `alias_explained`（这是对"v1.16 npz 不可做时间谱"的正面证据）。

口径
----
- t 以 T_ref 为单位（与 v1.16 相同），f 单位 cycles/T_ref，St = f·0.194032。
- τ_w 二阶单侧差分（复用 23 的 shear_field），壁面 on-node、Δy=1。
- Cl、Cd 的参考动压 qf = 0.5·ρ0·U²·D = 0.08。
- Welch 相干：分段先去均值、Hann 窗；γ²=|ΣX conj(Y)|²/(Σ|X|²Σ|Y|²)，
  phase = angle(ΣX conj(Y)) = φ_x − φ_y（x=Cl, y=τ）。
- lock-in 相位定义 y ≈ mean + amp·cos(2πf(t−t0)+phase)，t0 为记录段首样本。
- 波数拟合：order(k_d) = |Σ A_j e^{i(φ_j + k_d x_j)}| / Σ A_j（k_d 有符号、
  下游为正：y≈A cos(ωt+φ0−k_d x)），网格 k_d∈[−k_nyq, k_nyq]，
  k_nyq = π/Δx = π/20 = 0.157 rad/lu（λ≥40 lu=2.5D 才可分辨），4000 点。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lbm.postprocess import literature_st, strouhal  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "v117_cache"
NPZ = RESULTS / "v117_tau_spectrum.npz"
PARTIAL = RESULTS / "v117_partial.npz"
SUMMARY = RESULTS / "v117_tau_spectrum.json"

RE = 250.0
NZ, NY, D = 96, 80, 16.0
TAU = 0.5192
NU = (TAU - 0.5) / 3.0                 # 0.0064
U_IN = 0.1
T_TRANS, T_REC = 40.0, 30.0
PROBE_EVERY = 100                      # v1.17；v1.16 是 400
V116_EVERY = 400
CKPT_EVERY = 50                        # 每 50 个样本写一次断点 npz
PROGRESS_EVERY = 25
ST_LIT = float(literature_st(RE))      # 0.194032
T_REF = D / (U_IN * ST_LIT)            # 824.606 步
QF = 0.5 * 1.0 * U_IN ** 2 * D         # 0.08

WELCH_NPERSEG = 32                     # 32×0.12127T≈3.88T≈4.98 个脱落周期
WELCH_NOVERLAP = 16
COH_ALPHA = 0.05


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 纯函数
def st_nyquist(u_in: float = U_IN, d: float = D,
               every: int = PROBE_EVERY) -> float:
    """采样 Nyquist 对应的斯特劳哈尔数 St_Nyq = D / (2·every·U)。"""
    if every <= 0:
        raise ValueError(f"every 必须为正，得到 {every}")
    if u_in <= 0 or d <= 0:
        raise ValueError("u_in/d 必须为正")
    return float(d / (2.0 * every * u_in))


def alias_st(st: float, st_nyq: float) -> float:
    """把真实 St 折叠进 [0, st_nyq]：s' = |((st + st_nyq) mod 2·st_nyq) − st_nyq|。"""
    if st_nyq <= 0:
        raise ValueError(f"st_nyq 必须为正，得到 {st_nyq}")
    if st < 0:
        raise ValueError(f"st 不能为负，得到 {st}")
    r = st % (2.0 * st_nyq)
    return float(r if r <= st_nyq else 2.0 * st_nyq - r)


def st_of_freq(f_per_T: float, st_lit: float = ST_LIT) -> float:
    """f 单位 cycles/T_ref → St = f · St_lit（因 T_ref = D/(U·St_lit)）。"""
    return float(f_per_T * st_lit)


def freq_of_st(st: float, st_lit: float = ST_LIT) -> float:
    """St → cycles/T_ref。"""
    if st_lit <= 0:
        raise ValueError("st_lit 必须为正")
    return float(st / st_lit)


def decompose_walls(low, up):
    """τ_+ = (low+up)/2（对称/阻力型），τ_- = (low−up)/2（反对称/升力型）。"""
    a = np.asarray(low, dtype=float)
    b = np.asarray(up, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"上下壁形状不一致：{a.shape} vs {b.shape}")
    return {"sym": 0.5 * (a + b), "anti": 0.5 * (a - b)}


def lockin_fit(t, y, f: float) -> dict:
    """单频 lock-in：y ≈ mean + amp·cos(2πf(t−t0)+phase)。

    返回 amp、phase（以首样本 t[0] 为相位零点）、mean、r2（解释方差占比）。
    """
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)
    if tt.ndim != 1 or yy.ndim != 1 or tt.size != yy.size:
        raise ValueError("t 与 y 必须等长一维")
    if tt.size < 5:
        raise ValueError(f"至少 5 个样本，得到 {tt.size}")
    if not np.isfinite(f):
        raise ValueError("f 必须是有限数")
    w = 2.0 * np.pi * float(f) * (tt - tt[0])
    A = np.column_stack([np.ones_like(tt), np.cos(w), np.sin(w)])
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    mean, a, b = (float(v) for v in coef)
    amp = float(np.hypot(a, b))
    phase = float(np.arctan2(-b, a))
    resid = yy - A @ coef
    ss_res = float(resid @ resid)
    ss_tot = float(((yy - yy.mean()) ** 2).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"mean": mean, "amp": amp, "phase": phase, "r2": r2}


def _spectrum(t, y):
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)
    if tt.ndim != 1 or yy.ndim != 1 or tt.size != yy.size:
        raise ValueError("t 与 y 必须等长一维")
    if tt.size < 8:
        raise ValueError(f"至少 8 个样本，得到 {tt.size}")
    dt = float(np.mean(np.diff(tt)))
    if dt <= 0:
        raise ValueError("时间必须递增")
    x = yy - yy.mean()
    win = np.hanning(x.size)
    power = np.abs(np.fft.rfft(x * win)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=dt)
    return freqs, power


def spectrum_peak(t, y, fmin: float, fmax: float) -> dict:
    """Hann 窗 FFT 主频（抛物线细化）+ 主瓣（±1 bin）功率占带内比例。"""
    if not (fmin >= 0 and fmax > fmin):
        raise ValueError(f"频带非法：[{fmin}, {fmax}]")
    freqs, power = _spectrum(t, y)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        raise ValueError("频带内无频点")
    idxs = np.flatnonzero(band)
    k = int(idxs[int(np.argmax(power[idxs]))])
    p = np.maximum(power, 0.0)
    # 对数功率抛物线插值（仅在带内且两侧存在时）
    f_peak = float(freqs[k])
    if (0 < k < freqs.size - 1 and freqs[k - 1] >= fmin
            and freqs[k + 1] <= fmax and p[k - 1] > 0 and p[k] > 0
            and p[k + 1] > 0):
        y0, y1, y2 = np.log(p[k - 1]), np.log(p[k]), np.log(p[k + 1])
        den = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        f_peak = float(freqs[k] + delta * (freqs[1] - freqs[0]))
    lo, hi = int(idxs[0]), int(idxs[-1]) + 1
    peak_sum = float(p[max(lo, k - 1):min(hi, k + 2)].sum())
    total = float(p[lo:hi].sum())
    return {"f_peak": f_peak, "peak_frac": peak_sum / total if total > 0
            else float("nan"), "freqs": freqs, "power": power,
            "band": (float(fmin), float(fmax))}


def welch_coherence(x, y, nperseg: int = WELCH_NPERSEG,
                    noverlap: int = WELCH_NOVERLAP, fs: float = 1.0) -> dict:
    """Welch 幅度平方相干 γ²(f) 与互谱相位（φ_x − φ_y）。

    分段先去均值、Hann 窗；每段做 rfft 后累加 Sxx、Syy、Sxy=Σ X conj(Y)。
    γ²=|Sxy|²/(Sxx·Syy)；freqs 单位 = cycles / t-unit（fs=1/dt）。
    """
    a = np.asarray(x, dtype=float).ravel()
    b = np.asarray(y, dtype=float).ravel()
    if a.size != b.size:
        raise ValueError(f"x/y 长度不一致：{a.size} vs {b.size}")
    if nperseg < 8:
        raise ValueError(f"nperseg 至少 8，得到 {nperseg}")
    if noverlap < 0 or noverlap >= nperseg:
        raise ValueError(f"noverlap 非法：{noverlap} (nperseg={nperseg})")
    if a.size < nperseg:
        raise ValueError(f"样本数 {a.size} < nperseg {nperseg}")
    if fs <= 0:
        raise ValueError("fs 必须为正")
    step = nperseg - noverlap
    nseg = 1 + (a.size - nperseg) // step
    win = np.hanning(nperseg)
    Sxx = np.zeros(nperseg // 2 + 1)
    Syy = np.zeros_like(Sxx)
    Sxy = np.zeros_like(Sxx, dtype=complex)
    for k in range(nseg):
        i0 = k * step
        xa = (a[i0:i0 + nperseg] - a[i0:i0 + nperseg].mean()) * win
        yb = (b[i0:i0 + nperseg] - b[i0:i0 + nperseg].mean()) * win
        X = np.fft.rfft(xa)
        Y = np.fft.rfft(yb)
        Sxx += np.abs(X) ** 2
        Syy += np.abs(Y) ** 2
        Sxy += X * np.conj(Y)
    den = Sxx * Syy
    gamma2 = np.full(Sxx.shape, np.nan)
    ok = den > 0
    gamma2[ok] = (np.abs(Sxy[ok]) ** 2) / den[ok]
    phase = np.angle(Sxy)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return {"freqs": freqs, "gamma2": gamma2, "phase": phase,
            "Sxx": Sxx, "Syy": Syy, "nseg": int(nseg)}


def gamma_threshold(nseg: int, alpha: float = COH_ALPHA) -> float:
    """零真相干下的 95% 阈值近似 γ²_95 = 1 − α^{1/(nseg−1)}（nseg≥2）。"""
    if nseg < 2:
        raise ValueError(f"nseg 至少 2，得到 {nseg}")
    if not (0 < alpha < 1):
        raise ValueError("alpha 必须在 (0,1)")
    return float(1.0 - alpha ** (1.0 / (nseg - 1.0)))


def nearest_bin(freqs, f: float) -> int:
    """频谱里离 f 最近的 bin 下标（f 必须落在网格范围内）。"""
    fr = np.asarray(freqs, dtype=float)
    if fr.ndim != 1 or fr.size == 0 or not np.all(np.diff(fr) > 0):
        raise ValueError("freqs 必须递增非空")
    if not (fr[0] <= f <= fr[-1]):
        raise ValueError(f"f={f} 落在频带外 [{fr[0]}, {fr[-1]}]")
    return int(np.argmin(np.abs(fr - f)))


def fit_wavenumber(x, amp, phase, kmin: float | None = None,
                   kmax: float | None = None, nk: int = 4000) -> dict:
    """由复振幅 A_j e^{iφ_j} 扫**有符号下游波数** k_d，最大化
    |Σ A_j e^{i(φ_j + k_d x_j)}| / ΣA_j。

    模型：y ≈ A cos(ωt + φ0 − k_d x)（k_d>0 向下游行进，相位沿 +x 递减）。
    默认波段 ±k_nyq，k_nyq = π/Δx（x=20 lu 站距 ⇒ 0.157 rad/lu）：超过
    Nyquist 的波数在 20 lu 采样上不可分辨，必须截掉（v1.17 首版把上界
    放到 0.393 且只扫正 k，算出的 λ=1.70D 是跨站 Δφ=4.63 rad 的混叠像；
    减去 2π 得 −1.65 rad ⇒ k_d≈+0.083、λ≈76 lu）。k_d<0 表示上行。
    注意：有序度 r 的零分布不低（含 k≈0 的随机相位，中位数 ~0.6），
    判读必须用 `wavenumber_pvalue` 的置换检验。
    """
    xs = np.asarray(x, dtype=float)
    aa = np.asarray(amp, dtype=float)
    ph = np.asarray(phase, dtype=float)
    if xs.ndim != 1 or xs.size != aa.size or xs.size != ph.size:
        raise ValueError("x/amp/phase 必须等长一维")
    if xs.size < 3:
        raise ValueError(f"至少 3 站，得到 {xs.size}")
    if np.any(aa < 0) or float(aa.sum()) <= 0:
        raise ValueError("amp 非负且总和为正")
    dx = np.diff(np.sort(xs))
    if np.any(dx <= 0):
        raise ValueError("x 必须互异")
    k_nyq = float(np.pi / np.median(dx))
    lo = -k_nyq if kmin is None else float(kmin)
    hi = k_nyq if kmax is None else float(kmax)
    if not (hi > lo):
        raise ValueError(f"波数范围非法：[{lo}, {hi}]")
    if abs(lo) > k_nyq * (1 + 1e-9) or abs(hi) > k_nyq * (1 + 1e-9):
        raise ValueError(f"波数越出空间 Nyquist ±{k_nyq:.4f}："
                         f"[{lo}, {hi}]")
    if nk < 16:
        raise ValueError("nk 至少 16")
    grid = np.linspace(lo, hi, nk)
    z = aa * np.exp(1j * ph)
    order = np.abs(np.exp(1j * np.outer(xs, grid)).T @ z) / aa.sum()
    i = int(np.argmax(order))
    kb, rb = float(grid[i]), float(order[i])
    if 0 < i < nk - 1:
        y0, y1, y2 = order[i - 1], order[i], order[i + 1]
        den = y0 - 2.0 * y1 + y2
        if den != 0:
            d = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
            kb = float(grid[i] + d * (grid[1] - grid[0]))
    kdom = max(abs(kb), 1e-9)
    return {"k_downstream": kb,
            "wavelength": float(2.0 * np.pi / kdom),
            "direction": "downstream" if kb >= 0 else "upstream",
            "order": rb, "k_nyquist": k_nyq,
            "k_grid": grid, "order_grid": order}


def wavenumber_pvalue(x, amp, obs_order: float, kmin: float,
                      kmax: float, nk: int = 4000,
                      nperm: int = 2000, seed: int = 20261217,
                      block: int = 200) -> dict:
    """置换检验：保留振幅分布、相位均匀随机，在**同一有符号波段**扫描
    取最大有序度（模型同 fit_wavenumber：e^{i(φ+kx)}）。

    p = (1 + #{null_max ≥ obs}) / (1 + nperm)；nperm=2000 时最小可分辨
    p≈5e-4。种子固定，结果可复现。
    """
    xs = np.asarray(x, dtype=float)
    aa = np.asarray(amp, dtype=float)
    if xs.ndim != 1 or xs.size != aa.size or xs.size < 3:
        raise ValueError("x/amp 必须等长一维且至少 3 站")
    if not (kmax > kmin) or nk < 16:
        raise ValueError("波段或网格非法")
    dx = np.diff(np.sort(xs))
    if np.any(dx <= 0):
        raise ValueError("x 必须互异")
    k_nyq = float(np.pi / np.median(dx))
    if abs(kmin) > k_nyq * (1 + 1e-9) or abs(kmax) > k_nyq * (1 + 1e-9):
        raise ValueError(f"波数越出空间 Nyquist ±{k_nyq:.4f}")
    if nperm < 1 or block < 1:
        raise ValueError("nperm/block 必须为正")
    if np.any(aa < 0) or float(aa.sum()) <= 0:
        raise ValueError("amp 非负且总和为正")
    grid = np.linspace(kmin, kmax, nk)
    rot = np.exp(1j * np.outer(xs, grid))       # (nst, nk)
    rng = np.random.default_rng(seed)
    tot = float(aa.sum())
    ge = 0
    done = 0
    nulls = []
    while done < nperm:
        b = min(block, nperm - done)
        ph = rng.uniform(0.0, 2.0 * np.pi, size=(b, xs.size))
        z = aa[None, :] * np.exp(1j * ph)        # (b, nst)
        null_max = np.abs(z @ rot).max(axis=1) / tot
        nulls.append(null_max)
        ge += int(np.sum(null_max >= obs_order))
        done += b
    allnull = np.concatenate(nulls)
    return {"p_value": float((1 + ge) / (1 + nperm)), "nperm": int(nperm),
            "null_median": float(np.median(allnull)),
            "null_p95": float(np.percentile(allnull, 95)),
            "exceed": int(ge)}


def coherence_verdict(gam_anti_med: float, gam_sym_med: float,
                      thr: float) -> dict:
    """预登记主判据：反对称壁剪与 Cl 在 f0 的相干（中位数跨站）。"""
    g = float(gam_anti_med)
    s = float(gam_sym_med)
    if not np.isfinite(g):
        label = "insufficient"
    else:
        cut = max(0.2, float(thr))
        if g < cut:
            label = "incoherent"
        elif g < 0.5:
            label = "marginal"
        else:
            label = "coherent"
    parity = (np.isfinite(g) and np.isfinite(s) and g > s)
    return {"label": label, "gamma_anti_median": g, "gamma_sym_median": s,
            "threshold": float(thr), "anti_better_than_sym": bool(parity)}


def line_verdict(r2_med: float) -> str:
    if not np.isfinite(r2_med):
        return "insufficient"
    if r2_med >= 0.5:
        return "line_dominated"
    if r2_med >= 0.2:
        return "mixed"
    return "broadband"


def travelling_verdict(order: float, p_value: float) -> str:
    """行波判定用置换检验 p，不用有序度硬阈值（随机相位零分布中位数 ~0.54）。"""
    if not (np.isfinite(order) and np.isfinite(p_value)):
        return "insufficient"
    if p_value <= 0.01:
        return "coherent_travelling_wave"
    if p_value <= 0.05:
        return "partial"
    return "no_coherent_wave"


def alias_verdict(st_obs: float, st_pred: float, tol: float = 0.10) -> str:
    if not (np.isfinite(st_obs) and np.isfinite(st_pred)) or st_pred == 0:
        return "insufficient"
    rel = abs(st_obs - st_pred) / abs(st_pred)
    return "alias_explained" if rel <= tol else "alias_not_explained"


def st_agreement(st_a: float, st_b: float, tol: float = 0.02) -> dict:
    if not (np.isfinite(st_a) and np.isfinite(st_b)) or st_b == 0:
        return {"rel_diff": float("nan"), "label": "insufficient"}
    rel = abs(st_a - st_b) / abs(st_b)
    return {"rel_diff": float(rel),
            "label": "same_frequency" if rel <= tol else "frequency_mismatch"}


# ---------------------------------------------------------------- 运行
def run_noslip_dense() -> dict:
    v17 = _load("v17", "scripts/15_v17_window.py")
    v111 = _load("v111", "scripts/20_v111_boxrecheck.py")
    v116 = _load("v116", "scripts/23_v116_wallshear.py")
    v111.wait_for_commit(need_mb=1200.0)
    old_every = v17.UZ_EVERY
    v17.UZ_EVERY = PROBE_EVERY
    print(f"[v1.17] 开跑 τ_w 稠密采样：nz={NZ}, ny={NY}, "
          f"{T_TRANS}T+{T_REC}T, probe_every={PROBE_EVERY} "
          f"(v1.16 是 {old_every}) ...", flush=True)

    rec = {"t": [], "cl": [], "cd": [], "tau_low": [], "tau_up": [],
           "prof": []}
    t_start = time.perf_counter()

    def _save_partial():
        RESULTS.mkdir(parents=True, exist_ok=True)
        np.savez(
            PARTIAL,
            t=np.asarray(rec["t"], float),
            cl=np.asarray(rec["cl"], float),
            cd=np.asarray(rec["cd"], float),
            tau_low=np.asarray(rec["tau_low"], np.float32),
            tau_up=np.asarray(rec["tau_up"], np.float32),
            prof=np.asarray(rec["prof"], np.float32),
            x_stations=np.asarray(v116.X_STATIONS, int),
            cols=np.arange(NY, dtype=int),
        )

    def probe(t_over_T, sim):
        c = sim.case
        qf = 0.5 * c.rho0 * c.u_in ** 2 * c.d
        fx, fy, _fz = sim.force3()
        rho, ux, uy, uz = v17.readonly_retry(sim.macros, label="probe")
        uxy = np.asarray(ux, dtype=float).mean(axis=0)      # (ny,nx)
        low, up = v116.shear_field(uxy)
        rec["t"].append(float(t_over_T))
        rec["cl"].append(float(fy) / qf)
        rec["cd"].append(float(fx) / qf)
        rec["tau_low"].append(low.astype(np.float32))
        rec["tau_up"].append(up.astype(np.float32))
        rec["prof"].append(np.asarray(uxy[:, v116.X_STATIONS],
                                      dtype=np.float32))
        n = len(rec["t"])
        if n % CKPT_EVERY == 0:
            _save_partial()
        if n % PROGRESS_EVERY == 0:
            clv = np.asarray(rec["cl"], float)
            last = clv[max(0, n - 62):]
            wall = (time.perf_counter() - t_start) / 60.0
            print(f"[v1.17] n={n:4d} t={t_over_T:6.2f}T "
                  f"cl_rms(last62)={np.sqrt(np.mean(last ** 2)):.4f} "
                  f"wall={wall:5.1f}min", flush=True)

    try:
        row = v17.run_3d_windowed(
            RE, nz=NZ, ny=NY, t_trans=T_TRANS, t_rec=T_REC,
            tag="v117_dense", case_extra={"top_bottom": "no_slip"},
            probe=probe)
    finally:
        v17.UZ_EVERY = old_every

    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        NPZ,
        t=np.asarray(rec["t"], float),
        cl=np.asarray(rec["cl"], float),
        cd=np.asarray(rec["cd"], float),
        tau_low=np.asarray(rec["tau_low"], np.float32),
        tau_up=np.asarray(rec["tau_up"], np.float32),
        prof=np.asarray(rec["prof"], np.float32),
        x_stations=np.asarray(v116.X_STATIONS, int),
        cols=np.arange(NY, dtype=int),
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "v117_row.json").write_text(
        json.dumps({k: v for k, v in row.items() if k != "windows"},
                   ensure_ascii=False), encoding="utf-8")
    if PARTIAL.exists():
        PARTIAL.replace(CACHE / "v117_partial_last.npz")
    print(f"[v1.17] done steps={row['steps']} "
          f"wall={row['wall_min']:.1f} min samples={len(rec['t'])}",
          flush=True)
    return row


# ---------------------------------------------------------------- 汇总
def _crosscheck_v116(z) -> dict:
    """轨迹逐位复现：full 统计与 v116_row 全等 + 每 4 采样 τ_w 对齐 v1.16。"""
    out = {}
    p116 = RESULTS / "v116_cache" / "v116_row.json"
    if p116.exists():
        old = json.loads(p116.read_text(encoding="utf-8"))
        p117 = CACHE / "v117_row.json"
        new = (json.loads(p117.read_text(encoding="utf-8"))
               if p117.exists() else {})
        diffs = {}
        for k in ("cd_mean", "cl_rms", "st", "fz_rel"):
            a = new.get("full", {}).get(k)
            b = old.get("full", {}).get(k)
            if a is not None and b is not None:
                diffs[k] = abs(a - b) / max(abs(b), 1e-300)
        out["full_rel_diff"] = diffs
        out["same_trajectory"] = bool(
            diffs and all(v <= 1e-9 for v in diffs.values()))
    else:
        out["full_rel_diff"] = {}
        out["same_trajectory"] = False
    pz116 = RESULTS / "v116_wallshear.npz"
    if pz116.exists():
        d = np.load(pz116)
        step = V116_EVERY // PROBE_EVERY
        n = min(d["tau_low"].shape[0], len(z["tau_low"][::step]))
        tl_new = z["tau_low"][::step][:n].astype(float)
        tu_new = z["tau_up"][::step][:n].astype(float)
        tl_old = d["tau_low"][:n].astype(float)
        tu_old = d["tau_up"][:n].astype(float)
        scale = max(float(np.abs(tl_old).mean()), 1e-30)
        out["tau_compare_n"] = int(n)
        out["tau_low_max_abs_diff"] = float(np.abs(tl_new - tl_old).max())
        out["tau_up_max_abs_diff"] = float(np.abs(tu_new - tu_old).max())
        out["tau_max_rel_diff"] = float(
            max(np.abs(tl_new - tl_old).max(), np.abs(tu_new - tu_old).max())
            / scale)
        out["tau_deterministic"] = bool(out["tau_max_rel_diff"] <= 1e-6)
        p116p = d["prof"][:n].astype(float)
        p117p = z["prof"][::step][:n].astype(float)
        out["prof_max_abs_diff"] = float(np.abs(p116p - p117p).max())
        # 记录段 30T 平均：v1.17 的 248 点 vs v1.16 的 62 点（同窗口）
        m117 = z["t"] >= T_TRANS
        m116 = d["t"] >= T_TRANS
        a117 = 0.5 * (z["tau_low"][m117].astype(float)
                      + z["tau_up"][m117].astype(float)).mean(axis=0)
        a116 = 0.5 * (d["tau_low"][m116].astype(float)
                      + d["tau_up"][m116].astype(float)).mean(axis=0)
        rel = np.abs(a117 - a116) / np.maximum(np.abs(a116), 1e-12)
        out["record_mean_rel_max"] = float(rel.max())
        out["record_mean_rel_median"] = float(np.median(rel))
        out["record_mean_n117"] = int(m117.sum())
        out["record_mean_n116"] = int(m116.sum())
    return out


def _alias_audit() -> dict:
    """用 v1.16 序列实测谱峰验证混叠预测（St_obs ≈ 0.4 − St_meas）。"""
    out = {"st_measured": float("nan")}
    p = RESULTS / "v116_cache" / "v116_row.json"
    if p.exists():
        row = json.loads(p.read_text(encoding="utf-8"))
        out["st_measured"] = float(row.get("full", {}).get("st", float("nan")))
    out["st_nyquist_400"] = st_nyquist(every=V116_EVERY)
    out["st_nyquist_100"] = st_nyquist(every=PROBE_EVERY)
    if np.isfinite(out["st_measured"]):
        out["alias_predicted_400"] = alias_st(out["st_measured"],
                                              out["st_nyquist_400"])
    pz = RESULTS / "v116_wallshear.npz"
    if pz.exists():
        d = np.load(pz)
        t = d["t"]
        m = t >= T_TRANS
        lo = d["tau_low"][m].astype(float)
        up = d["tau_up"][m].astype(float)
        anti = (lo - up) / 2.0
        x = 110
        sp = spectrum_peak(t[m], anti[:, x], freq_of_st(0.05),
                           freq_of_st(0.6))
        out["alias_observed_400"] = st_of_freq(sp["f_peak"])
        out["alias_peak_frac_400"] = sp["peak_frac"]
        if "alias_predicted_400" in out:
            out["alias_verdict"] = alias_verdict(
                out["alias_observed_400"], out["alias_predicted_400"])
    return out


def summarize() -> dict:
    if not NPZ.exists():
        raise SystemExit(f"缺 {NPZ.name}，先跑 --run")
    z = np.load(NPZ)
    t = z["t"].astype(float)
    cl = z["cl"].astype(float)
    cd = z["cd"].astype(float)
    tl = z["tau_low"].astype(float)
    tu = z["tau_up"].astype(float)
    xs = z["x_stations"].astype(int)
    m = t >= T_TRANS
    if m.sum() < 100:
        raise SystemExit(f"记录段样本太少：{int(m.sum())}")
    tr = t[m]
    dt = float(np.mean(np.diff(tr)))
    fs = 1.0 / dt
    cl_r, cd_r = cl[m], cd[m]
    walls = decompose_walls(tl[m], tu[m])

    # 1) Cl 谱峰（记录段 40–70T）
    band = (freq_of_st(0.05), freq_of_st(0.6))
    sp_cl = spectrum_peak(tr, cl_r, *band)
    f0 = sp_cl["f_peak"]
    st_peak = st_of_freq(f0)
    out = {
        "protocol": {"re": RE, "nz": NZ, "ny": NY, "d": D, "tau": TAU,
                     "nu": NU, "u_in": U_IN, "t_trans": T_TRANS,
                     "t_rec": T_REC, "probe_every": PROBE_EVERY,
                     "st_lit": ST_LIT, "T_ref": T_REF,
                     "samples_total": int(t.size),
                     "samples_rec": int(m.sum()),
                     "dt_over_T": dt, "fs_per_T": fs,
                     "st_nyquist": st_nyquist(every=PROBE_EVERY),
                     "band_st": [0.05, 0.6]},
    }
    out["crosscheck_v116"] = _crosscheck_v116(z)

    # 2) v1.16 混叠审计
    out["alias_audit"] = _alias_audit()

    # 3) 力与采样一致性
    p117 = CACHE / "v117_row.json"
    row = (json.loads(p117.read_text(encoding="utf-8"))
           if p117.exists() else {})
    st_full = float(row.get("full", {}).get("st", float("nan")))
    m10 = tr >= 60.0
    st10_s = (strouhal(cl_r[m10], D, U_IN, dt=float(PROBE_EVERY))["st"]
              if int(m10.sum()) >= 16 else float("nan"))
    out["force"] = {
        "st_peak_rec": st_peak,
        "f_peak_per_T": f0,
        "peak_frac_cl": sp_cl["peak_frac"],
        "st_full_v117": st_full,
        "st_last10_sampled": st10_s,
        "st_last10_rel_diff_vs_full": abs(st10_s - st_full) / st_full
        if (np.isfinite(st10_s) and np.isfinite(st_full) and st_full != 0)
        else float("nan"),
        "st_agreement": st_agreement(st_peak, st_full),
        "cl_rms_sampled_rec": float(np.sqrt(np.mean(cl_r ** 2))),
        "cl_rms_full_v117": row.get("full", {}).get("cl_rms"),
        "cd_mean_sampled_rec": float(cd_r.mean()),
        "cd_mean_full_v117": row.get("full", {}).get("cd_mean"),
    }

    # 4) 逐站 lock-in / 相干
    li_a, li_s, gam_a, gam_s, coh_ph = [], [], [], [], []
    amp_rel, amp_rel_s = [], []
    l2_a, l2_s = [], []
    coh_first = None
    for j, x in enumerate(xs):
        aj = walls["anti"][:, x]
        sj = walls["sym"][:, x]
        la = lockin_fit(tr, aj, f0)
        ls = lockin_fit(tr, sj, f0)
        l2a = lockin_fit(tr, aj, 2.0 * f0)
        l2s = lockin_fit(tr, sj, 2.0 * f0)
        ca = welch_coherence(cl_r, aj, WELCH_NPERSEG, WELCH_NOVERLAP, fs=fs)
        cs = welch_coherence(cl_r, sj, WELCH_NPERSEG, WELCH_NOVERLAP, fs=fs)
        kb = nearest_bin(ca["freqs"], f0)
        if coh_first is None:
            coh_first = ca
        mean_tau = float(np.mean(0.5 * (tl[m, x] + tu[m, x])))
        li_a.append({"amp": la["amp"], "phase": la["phase"], "r2": la["r2"]})
        li_s.append({"amp": ls["amp"], "phase": ls["phase"], "r2": ls["r2"]})
        amp_rel.append(la["amp"] / mean_tau if mean_tau > 0 else float("nan"))
        amp_rel_s.append(ls["amp"] / mean_tau if mean_tau > 0
                         else float("nan"))
        l2_a.append(float(l2a["r2"]))
        l2_s.append(float(l2s["r2"]))
        gam_a.append(float(ca["gamma2"][kb]))
        gam_s.append(float(cs["gamma2"][kb]))
        coh_ph.append(float(ca["phase"][kb]))
    gam_a = np.asarray(gam_a)
    gam_s = np.asarray(gam_s)
    thr = gamma_threshold(int(coh_first["nseg"]), COH_ALPHA)
    r2_a = np.asarray([d["r2"] for d in li_a], float)
    r2_s = np.asarray([d["r2"] for d in li_s], float)
    cl_li = lockin_fit(tr, cl_r, f0)
    out["stations"] = {
        "x": [int(v) for v in xs],
        "amp_anti": [float(d["amp"]) for d in li_a],
        "amp_sym": [float(d["amp"]) for d in li_s],
        "amp_rel_anti": [float(v) for v in amp_rel],
        "amp_rel_sym": [float(v) for v in amp_rel_s],
        "phase_anti": [float(d["phase"]) for d in li_a],
        "phase_sym": [float(d["phase"]) for d in li_s],
        "r2_anti": [float(v) for v in r2_a],
        "r2_sym": [float(v) for v in r2_s],
        "r2_anti_2f": [float(v) for v in l2_a],
        "r2_sym_2f": [float(v) for v in l2_s],
        "gamma_anti": [float(v) for v in gam_a],
        "gamma_sym": [float(v) for v in gam_s],
        "coh_phase_anti": [float(v) for v in coh_ph],
    }
    cv = coherence_verdict(float(np.nanmedian(gam_a)),
                           float(np.nanmedian(gam_s)), thr)
    n_anti_better = int(np.sum(gam_a > gam_s))
    cv["anti_better_stations"] = n_anti_better
    cv["n_stations"] = int(xs.size)
    cv["lift_parity"] = bool(cv["anti_better_than_sym"]
                             and n_anti_better >= 10)
    out["coherence"] = {
        "nperseg": WELCH_NPERSEG, "noverlap": WELCH_NOVERLAP,
        "nseg": int(coh_first["nseg"]),
        "bin_cycles_per_T": float(coh_first["freqs"][1]),
        "gamma_threshold": thr,
        "gamma_anti_median": cv["gamma_anti_median"],
        "gamma_sym_median": cv["gamma_sym_median"],
        "gamma_anti_max": float(np.nanmax(gam_a)),
        "gamma_anti_min": float(np.nanmin(gam_a)),
        "anti_better_stations": n_anti_better,
        "n_stations": int(xs.size),
        "verdict": cv,
    }
    out["lockin"] = {
        "r2_anti_median": float(np.nanmedian(r2_a)),
        "r2_sym_median": float(np.nanmedian(r2_s)),
        "r2_anti_max": float(np.nanmax(r2_a)),
        "r2_anti_min": float(np.nanmin(r2_a)),
        "r2_anti_2f_median": float(np.nanmedian(l2_a)),
        "r2_sym_2f_median": float(np.nanmedian(l2_s)),
        "cl_amp": float(cl_li["amp"]),
        "cl_r2": float(cl_li["r2"]),
        "cl_phase": float(cl_li["phase"]),
        "verdict": line_verdict(float(np.nanmedian(r2_a))),
    }

    # 5) 空间波：反对称分量 f0 的复振幅（有符号下游波数，带空间 Nyquist 限制）
    ph = np.asarray([d["phase"] for d in li_a], float)
    am = np.asarray([d["amp"] for d in li_a], float)
    wk = fit_wavenumber(xs.astype(float), am, ph)
    k_nyq = wk["k_nyquist"]
    pv = wavenumber_pvalue(xs.astype(float), am, wk["order"],
                           kmin=-k_nyq, kmax=k_nyq)
    omega_step = 2.0 * np.pi * (f0 / T_REF)   # rad / 步
    k_d = wk["k_downstream"]
    c_phase = omega_step / k_d if abs(k_d) > 1e-12 else float("nan")
    # 参照：v1.16 同算例 30T 平均剖面的尾迹中段 u_core（x=130–190 中位数）
    u_core_mid = float("nan")
    p_v116 = RESULTS / "v116_wallshear.json"
    if p_v116.exists():
        try:
            ps = json.loads(p_v116.read_text(encoding="utf-8"))["profile_stations"]
            uc = np.asarray(ps["u_core"], float)
            xp = np.asarray(ps["x"], float)
            sel = (xp >= 130) & (xp <= 190)
            if sel.any():
                u_core_mid = float(np.median(uc[sel]))
        except Exception:
            u_core_mid = float("nan")
    out["spatial"] = {
        "k_downstream_rad_per_lu": k_d,
        "direction": wk["direction"],
        "wavelength_lu": wk["wavelength"],
        "wavelength_over_D": wk["wavelength"] / D,
        "phase_speed": c_phase,
        "phase_speed_over_U": c_phase / U_IN,
        "u_core_mid": u_core_mid,
        "phase_speed_over_ucore_mid": c_phase / u_core_mid
        if (np.isfinite(u_core_mid) and u_core_mid > 0) else float("nan"),
        "k_nyquist": k_nyq,
        "order": wk["order"],
        "order_p": pv["p_value"],
        "null_median": pv["null_median"],
        "null_p95": pv["null_p95"],
        "nperm": pv["nperm"],
        "verdict": travelling_verdict(wk["order"], pv["p_value"]),
    }

    # 6) 综合判定
    out["verdict"] = {
        "coherence": cv["label"],
        "lift_parity": cv["lift_parity"],
        "line": out["lockin"]["verdict"],
        "travelling": out["spatial"]["verdict"],
        "frequency": out["force"]["st_agreement"]["label"],
        "alias": out["alias_audit"].get("alias_verdict", "insufficient"),
    }
    SUMMARY.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    make_figure(out, tr, cl_r, walls, xs, sp_cl, li_a, gam_a, gam_s, thr, wk)
    try:
        shown = SUMMARY.relative_to(ROOT)
    except ValueError:
        shown = SUMMARY
    print(f"summary -> {shown}", flush=True)
    print(f"St_peak={st_peak:.4f} f0={f0:.4f}/T | gamma_anti_med="
          f"{cv['gamma_anti_median']:.3f} gamma_sym_med="
          f"{cv['gamma_sym_median']:.3f} thr={thr:.3f} -> {cv['label']}",
          flush=True)
    print(f"lockin R2_anti_med={out['lockin']['r2_anti_median']:.3f} "
          f"({out['lockin']['verdict']}) | lambda="
          f"{out['spatial']['wavelength_over_D']:.2f}D c/U="
          f"{out['spatial']['phase_speed_over_U']:.2f} "
          f"order={out['spatial']['order']:.2f} p={out['spatial']['order_p']:.3f}",
          flush=True)
    return out


def make_figure(out, tr, cl_r, walls, xs, sp_cl, li_a, gam_a, gam_s, thr,
                wk) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.4),
                             constrained_layout=True)
    st_lit = out["protocol"]["st_lit"]
    f0 = out["force"]["f_peak_per_T"]

    # A: 归一化谱（Cl 与 τ_anti 两个站）
    a = axes[0]
    fr = sp_cl["freqs"] * st_lit
    band = (fr >= 0.04) & (fr <= 0.6)
    p = sp_cl["power"][band]
    a.semilogy(fr[band], p / max(p.max(), 1e-300), color="#2c3e50", lw=1.2,
               label="Cl")
    for x, col in ((110, "#c0392b"), (270, "#e67e22")):
        sp = spectrum_peak(tr, walls["anti"][:, x],
                           freq_of_st(0.05), freq_of_st(0.6))
        b = (sp["freqs"] * st_lit >= 0.04) & (sp["freqs"] * st_lit <= 0.6)
        pp = sp["power"][b]
        a.semilogy(sp["freqs"][b] * st_lit, pp / max(pp.max(), 1e-300),
                   color=col, lw=1.0, label=f"tau_anti x={x}")
    a.axvline(f0 * st_lit, color="#7f7f7f", ls=":", lw=0.9)
    a.set_title("spectra @ probe_every=100 (St_nyq=0.8)", fontsize=8.5)
    a.set_xlabel("St = f D / U", fontsize=7.5)
    a.set_ylabel("normalised PSD", fontsize=7.5)
    a.legend(fontsize=6.2)
    a.grid(alpha=0.25, lw=0.5)

    # B: 锁相振幅与相位
    b = axes[1]
    amp_rel = np.asarray(out["stations"]["amp_rel_anti"], float)
    ph = np.unwrap(np.asarray([d["phase"] for d in li_a], float))
    l1 = b.plot(xs, amp_rel, "o-", ms=3.4, color="#c0392b",
                label="A/mean tau")
    b.set_xlabel("x / lu", fontsize=7.5)
    b.set_ylabel("A / mean(tau)", fontsize=7.5, color="#c0392b")
    b.tick_params(axis="y", labelcolor="#c0392b", labelsize=7)
    b2 = b.twinx()
    b2.plot(xs, ph, "s--", ms=3.0, color="#2980b9", label="phase")
    b2.set_ylabel("phase / rad", fontsize=7.5, color="#2980b9")
    b2.tick_params(axis="y", labelcolor="#2980b9", labelsize=7)
    b.axvline(80, color="#7f7f7f", lw=0.8, ls=":")
    b.set_title(f"lock-in A(x), phi(x): lambda="
                f"{out['spatial']['wavelength_over_D']:.2f}D "
                f"c/U={out['spatial']['phase_speed_over_U']:.2f}",
                fontsize=8.5)
    b.grid(alpha=0.25, lw=0.5)

    # C: 相干 γ²
    c = axes[2]
    c.plot(xs, gam_a, "o-", ms=3.4, color="#c0392b",
           label="gamma2(Cl, tau_anti)")
    c.plot(xs, gam_s, "s--", ms=3.0, color="#2980b9",
           label="gamma2(Cl, tau_sym)")
    c.axhline(thr, color="#7f7f7f", ls=":", lw=0.9)
    c.axhline(0.5, color="#27ae60", ls="--", lw=0.8)
    c.set_ylim(-0.02, 1.02)
    c.set_xlabel("x / lu", fontsize=7.5)
    c.set_ylabel("gamma^2 at f0", fontsize=7.5)
    c.set_title(f"lift-shear coherence at f0 (nseg="
                f"{out['coherence']['nseg']}, thr={thr:.2f})", fontsize=8.5)
    c.legend(fontsize=6.2, loc="center left")
    c.grid(alpha=0.25, lw=0.5)

    fig.suptitle("v1.17 wall-shear spectrum and lift coherence "
                 "(Re=250, no_slip, Lz=6D)", fontsize=9)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES / "v117_tau_spectrum.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    try:
        shown = out_png.relative_to(ROOT)
    except ValueError:
        shown = out_png
    print(f"figure -> {shown}", flush=True)


def smoke() -> None:
    """纯函数自检 + 混叠审计算术。"""
    assert abs(st_nyquist(every=400) - 0.2) < 1e-12
    assert abs(st_nyquist(every=100) - 0.8) < 1e-12
    assert abs(alias_st(0.249, 0.2) - 0.151) < 1e-12
    # 纯正弦：lock-in 精确恢复
    t = np.arange(0.0, 30.0, 0.1213)
    y = 0.4 + 0.7 * np.cos(2 * np.pi * 1.283 * (t - t[0]) + 0.6)
    li = lockin_fit(t, y, 1.283)
    assert abs(li["amp"] - 0.7) < 1e-9 and abs(li["phase"] - 0.6) < 1e-9
    assert abs(li["r2"] - 1.0) < 1e-9
    # 相干
    rng = np.random.default_rng(7)
    n = 248
    tt = np.arange(n) * 0.1213
    x = np.cos(2 * np.pi * 1.283 * tt + 0.0) + 0.5 * rng.standard_normal(n)
    yy = (np.cos(2 * np.pi * 1.283 * tt + 0.7)
          + 0.5 * rng.standard_normal(n))
    coh = welch_coherence(x, yy, 32, 16, fs=1 / 0.1213)
    kb = nearest_bin(coh["freqs"], 1.283)
    assert coh["gamma2"][kb] > 0.2
    print("smoke ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
    elif args.run:
        run_noslip_dense()
        summarize()
    else:
        summarize()
