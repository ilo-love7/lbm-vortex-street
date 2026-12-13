"""v1.14 阻塞解耦：壁面条件里到底有多少是"壁面"、多少只是"堵了通道"。

为什么做
--------
v1.12 只换了一个旋钮（自由滑移 → 无滑移），读数变化很大：Cl_rms +6.3%、
Cd +8.7%、St +10.0%，判为 `wall_condition_dominant`。但无滑移壁必然长出
边界层，把**有效阻塞比**从 β=0.2025 抬到 β_eff≈0.267，而阻塞本身就会抬高
St 与 Cd。v1.12 只能用 v1.3 在 **Re=100、2D、β∈[0.05,0.2]** 上拟合的斜率
去剥离——那既是外推（β 出了拟合区间，且该拟合的二次项极强，线性斜率随区间
漂移），又是跨 Re 借数。结论因此是"夹住"而不是"测出"。

本算例不再借斜率：在同一 Re=250、同一 Lz=6D 下，把**自由滑移档的 β 直接
拉到无滑移档的有效阻塞**，用两个自由滑移实测点连成直线，读出"纯阻塞会给
出多少"，差值才是壁面模型自身的贡献。

设计（三档 + 一个探针补档）
--------------------------
- **A** 自由滑移、ny=80、β=16/79=0.20253：沿用 v1.12/v1.11 的 40–70T 三窗
  读数（同协议、同 seed，不重跑）。
- **C** 自由滑移、ny=61、β=16/60=0.26667：新跑 40T+30T。ny 由 β 目标反解，
  目标取 **B 的质量守恒口径** β_eff = β + (1 − u_in/u_core)，见下。
- **B** 无滑移、ny=80：沿用 v1.12 读数，u_core/u_in = 1.0688（前站剖面峰值）。
- **A'** 自由滑移、ny=80 只跑 40T+10T 但带剖面探针：只为拿 u_core 与剖面。
  与 A 同几何同 seed，40–50T 窗应与 A **逐位相同**（脚本里硬核对，超 1e-9
  相对差直接报错，不静默）。

为什么需要 A'
~~~~~~~~~~~~~
`u_core` 在前站（x=30–60，圆柱上游）测到的加速里，既有壁面位移厚度、也有
圆柱绕流的势流上游影响。**同高度**（ny=80）下比较 A' 与 B 的 u_core，势流那
一半被对消，剩下的差值才是"壁面边界层独有的位移"：

    Δδ*/H·2 = (1 − u_in/u_c_noslip) − (1 − u_in/u_c_free)

这条差值是本算例唯一"新测出来"的阻塞增量，也用来核对 v1.12 那个 β_eff 到底
有没有被势流部分污染（若污染，则 C 的 β 定得偏高，结论要按括号读）。

口径说明（与 v1.12 的两处对齐修正）
-----------------------------------
1. v1.12 的 `beta_geom` 写的是 `d/ny` = 0.2000，但它自己在 note 里写"有效高度
   79 lu"。统一到 **H_eff = ny−1**（自由滑移对称面在 y=0/79、无滑移壁面在
   y=0.5/79.5），β_geom = 16/79 = 0.20253。差 0.25pp，比结论小一个量级，但
   它会把 β_eff 目标和匹配到的 ny 整体挪一格，所以必须挑明。
2. 因此 B 的 β_eff 也按 H=79 重算：0.20253 + (1 − 1/1.0688) = 0.26689
   （v1.12 报的 0.26436 用的是 β=0.2000）。

判据（预登记，不按结果改）
--------------------------
对每个量 k ∈ {cl_rms, cd_mean, st}：
- `explained = (pred_B − A) / (B − A)`：纯阻塞能解释的比例。
- ≥1.00 → `blockage_overshoots`（阻塞单独就超出实测增量）
- [0.66, 1.00) → `blockage_dominant`
- (0.33, 0.66) → `mixed`
- ≤0.33 → `wall_model_dominant`
- pred 落在外推区（β 目标在 [β_A, β_C] 之外）时标 `extrapolated: true`，比值
  只作括号，不单独定标签。
`Cl_rms` 与 `St` 参与总标签，`Cd` 只列读数（壁面摩擦对 Cd 是物理必然，不该
混进"三维结论是否稳健"的判断）。

用法：
    python scripts/22_v114_blockmatch.py                 # 跑 C、A' 后汇总
    python scripts/22_v114_blockmatch.py --cases free62  # 只跑 C
    python scripts/22_v114_blockmatch.py --cases free80p # 只跑 A'
    python scripts/22_v114_blockmatch.py --resummarize   # 只重汇总+出图
    python scripts/22_v114_blockmatch.py --smoke         # 纯函数自检
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v17 = _load_module("v17_window", "scripts/15_v17_window.py")
v111 = _load_module("v111_boxrecheck", "scripts/20_v111_boxrecheck.py")
v112 = _load_module("v112_wall", "scripts/21_v112_wall.py")

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "v114_cache"

RE = 250.0
D = v17.GEO["d"]                      # 16.0
NZ = 96                               # Lz = 6D，与主批一致
NY_A = 80                             # A / A' / B 的高度
T_TRANS = 40.0
T_REC_A = 30.0                        # A、C 的记录段（3 个 10T 窗）
T_REC_AP = 10.0                       # A' 只为探针，1 个窗
T_REC_L = 50.0                        # v1.15 遍历性复核：40T+50T（40–90T 五窗）
FIRST_REC_INDEX = int(T_TRANS // v17.WINDOW_T)   # = 4
N_WIN = 3
FIT_KEYS = ("cl_rms", "cd_mean", "st")
LABEL_KEYS = ("cl_rms", "st")
CROSSCHECK_ATOL = 1e-9

# v1.12 实测：无滑移档前站剖面峰值 u_core/u_in（x∈[30,60)，40–70T 均值）
U_CORE_NOSLIP = 1.0687890321284872
BETA_NOSLIP_FLUX_FALLBACK = 0.26689   # = 16/79 + (1 − 1/U_CORE_NOSLIP)

ARMS = {
    "free62": {"ny": None, "top_bottom": "free_slip", "t_rec": T_REC_A,
               "label": "自由滑移 β 拉高"},
    "free80p": {"ny": NY_A, "top_bottom": "free_slip", "t_rec": T_REC_AP,
                "label": "自由滑移 ny=80 探针档"},
    # v1.15：v1.14 的两个非遍历档拉到 90T（A 的 6D 90T 缓存本来就有 5 窗）
    "free62l": {"ny": None, "top_bottom": "free_slip", "t_rec": T_REC_L,
                "label": "自由滑移 β 拉高 90T"},
    "noslip90": {"ny": NY_A, "top_bottom": "no_slip", "t_rec": T_REC_L,
                 "label": "无滑移 90T"},
}


# ---------------------------------------------------------------- 纯函数：β 与匹配
def h_eff(ny: int, top_bottom: str = "free_slip") -> float:
    """有效通道高度（格子单位）。

    自由滑移：对称面在 y=0 与 y=ny−1 ⇒ H = ny−1。
    无滑移：壁面在半格 y=0.5 / ny−0.5 ⇒ H = ny−1（与自由滑移同值，但贴壁面
    距离差 0.5 lu，这是 v1.12 已注明的非零残差）。
    周期：不存在壁面，返回 ny（只用于防御，不参与本算例）。
    """
    if ny < 3:
        raise ValueError(f"ny={ny} 太小")
    return float(ny - 1) if top_bottom != "periodic" else float(ny)


def beta_geom(ny: int, d: float = D, top_bottom: str = "free_slip") -> float:
    return float(d) / h_eff(ny, top_bottom)


def flux_beta(beta: float, u_core_over_uin: float) -> float:
    """质量守恒口径的有效阻塞：β_eff = β + (1 − u_in/u_core)。

    等价于 v1.12 的 β + 2δ*/H（δ* = H/2·(1−u_in/u_core)），写成这个形式是为了
    让"同 H 下两档相减"时势流部分自动对消。
    """
    r = float(u_core_over_uin)
    if not np.isfinite(r) or r <= 0:
        return float("nan")
    return float(beta) + 1.0 - 1.0 / r


def height_for_beta(beta_target: float, d: float = D,
                    top_bottom: str = "free_slip",
                    ny_lo: int = 20, ny_hi: int = 600) -> dict:
    """反解使 β_geom 最接近目标的整数 ny；残差相同时取**较小 ny**（更省算）。"""
    if not np.isfinite(beta_target) or beta_target <= 0:
        raise ValueError(f"beta_target={beta_target} 不合法")
    best = None
    for ny in range(int(ny_lo), int(ny_hi) + 1):
        b = beta_geom(ny, d, top_bottom)
        resid = abs(b - beta_target)
        if best is None or resid < best["resid"] - 1e-15:
            best = {"ny": int(ny), "beta_eff": b, "resid": resid}
    best["h_eff"] = h_eff(best["ny"], top_bottom)
    best["resid_pct"] = 100.0 * best["resid"] / float(beta_target)
    return best


def wall_blockage_shift(r_noslip: float, r_free: float) -> dict:
    """同 H 下"无滑移 − 自由滑移"的阻塞增量（已扣除势流上游影响）。

    返回 Δβ（= 2Δδ*/H）与 Δδ*；势流那一半在相减时对消，这是本算例的核心读数。
    """
    def _d(r):
        return 1.0 - 1.0 / float(r)
    no, fr = _d(r_noslip), _d(r_free)
    return {"delta_beta": float(no - fr),
            "delta_star": float(0.5 * h_eff(NY_A) * (no - fr)),
            "d_noslip": float(no), "d_free": float(fr)}


def selfconsistent_beta(beta_free1: float, r_free1: float,
                        beta_free2: float, r_free2: float,
                        target_eff: float, d: float = D) -> dict:
    """自洽口径：反解使**自由滑移档自己的 β_eff(flux) 等于目标**的 β 与 ny。

    前两种口径是两个极端：
    - `flux`：假定自由滑移 δ*≡0，直接令 β_geom = β_eff(B)。会把自由滑移档自身
      的势流核心加速（≈0.9 lu 位移厚度）零成本吞掉 ⇒ β 定得**偏高**。
    - `wallonly`：只补偿同高度实测的壁面增量 Δβ ⇒ β 定得**偏低**（它假定自由
      滑移档的 β_eff 就等于 β_geom）。
    自洽口径用两个自由滑移点的 β_eff(β) 直线内插后反解，落点必然在两者之间。
    """
    r1, r2 = float(r_free1), float(r_free2)
    e1, e2 = flux_beta(beta_free1, r1), flux_beta(beta_free2, r2)
    if not (np.isfinite(e1) and np.isfinite(e2)) or abs(e2 - e1) < 1e-15:
        raise ValueError("两自由滑移点的 β_eff 不可用，无法定线")
    beta = float(beta_free1) + (float(target_eff) - e1) * \
        (float(beta_free2) - float(beta_free1)) / (e2 - e1)
    ny = float(d) / beta + 1.0
    return {"beta": beta, "ny": ny, "ny_int": int(round(ny)),
            "beta_eff_free1": e1, "beta_eff_free2": e2,
            "inside": bool(min(e1, e2) <= float(target_eff) <= max(e1, e2))}


# ---------------------------------------------------------------- 纯函数：敏感性
def pick_windows(row: dict, how: str, n: int = N_WIN,
                 first: int = FIRST_REC_INDEX) -> list[dict]:
    """从记录窗里按 `how` 取一组：`mean3`（全用）/ `last`（末窗）/ `first`（首窗）。

    v1.14 的 C 档在 40–70T 内 Cl_rms 单调降 22%（0.808→0.626），不是遍历态；
    A 档只抖 ±3%、B 档缓升 8%。所以"取哪几个窗"本身就是个自由度，必须显式扫。
    """
    ws = [w for w in row.get("windows", []) if w.get("index", -1) >= first][:n]
    if how == "mean3":
        return ws
    if how == "last":
        return ws[-1:]
    if how == "first":
        return ws[:1]
    if how == "late2":
        return ws[-2:]
    raise ValueError(f"未知取窗方式 {how}")


def window_mean(row: dict, key: str, how: str = "mean3") -> tuple:
    """该量在所选窗上的均值与标准误。

    SE 一律用**全 3 窗的窗间散度**除以实际取用窗数开方：单窗就是 1 个抽样，
    它的标准误等于窗间分布的标准差本身（而不是 nan）——否则单窗分支会被静默
    判成"没有噪声"。
    """
    allv = np.array([w.get(key, np.nan) for w in pick_windows(row, "mean3")],
                    dtype=float)
    allv = allv[np.isfinite(allv)]
    sd = float(allv.std(ddof=1)) if allv.size > 1 else float("nan")
    sel = np.array([w.get(key, np.nan) for w in pick_windows(row, how)],
                   dtype=float)
    sel = sel[np.isfinite(sel)]
    if sel.size == 0:
        return float("nan"), float("nan")
    se = float(sd / np.sqrt(sel.size)) if np.isfinite(sd) else float("nan")
    return float(sel.mean()), se


def settle_verdict(a: dict, b90: dict, c90: dict, key: str = "cl_rms") -> dict:
    """三档合判"90T 够不够"（v1.15 预登记）：两臂都得慢下来才算等够了。

    单臂 settled 而另一臂还在摆动，不能用"已定常"去描述端点差——那等于
    把一个仍在动的量与一个停住的量相减，差值本身没有物理含义。
    """
    ra = settle_ratio(a, key)
    rb = settle_ratio(b90, key)
    rc = settle_ratio(c90, key)
    labels = {"A": ra["label"], "B90": rb["label"], "C90": rc["label"]}
    hard = {"not_settling", "insufficient", "flat_start"}
    if any(l in hard for l in labels.values()):
        verdict = "not_steady_at_90T"
    elif all(l == "settled" for l in labels.values()):
        verdict = "steady_at_90T"
    else:
        verdict = "partially_slowing"
    # 末段幅度 / 首段幅度（不带符号，方向由 same_sign 表达；>100% = 比首段更剧烈）
    bounce = {nm: float(100.0 * (abs(r["late_delta"]) / abs(r["first_delta"])))
              if np.isfinite(r["first_delta"]) and r["first_delta"] != 0
              else float("nan")
              for nm, r in (("A", ra), ("B90", rb), ("C90", rc))}
    return {"key": key, "labels": labels, "verdict": verdict,
            "late_over_first_pct": bounce,
            "oscillating": [nm for nm, r in (("A", ra), ("B90", rb), ("C90", rc))
                            if not r.get("same_sign", True)]}


def settle_ratio(row: dict, key: str, first: int = FIRST_REC_INDEX) -> dict:
    """预登记判据（v1.15）：末两窗差值 / 首两窗差值。

    "慢下来"的定义必须在看数之前定死，否则任何趋势都能叫收敛。这里按
    登记口径：比值 ≤ 1/3 且同号 ⇒ `settled`；同号但比值在 (1/3, 1] ⇒
    `slowing`；比值 > 1 或符号相反 ⇒ `not_settling`（末段比首段还剧烈，
    说明是振荡而不是衰减）。少窗时返回 `insufficient`，不许静默当 settled。
    """
    ws = [w for w in row.get("windows", []) if w.get("index", -1) >= first]
    ys = [w.get(key) for w in ws]
    ys = [float(y) for y in ys if y is not None and np.isfinite(y)]
    if len(ys) < 4:
        return {"label": "insufficient", "n": len(ys),
                "first_delta": float("nan"), "late_delta": float("nan"),
                "ratio": float("nan")}
    d_first = ys[1] - ys[0]
    d_late = ys[-1] - ys[-2]
    if d_first == 0.0:
        return {"label": "flat_start", "n": len(ys),
                "first_delta": 0.0, "late_delta": d_late, "ratio": float("nan")}
    ratio = abs(d_late) / abs(d_first)
    same = (d_first > 0) == (d_late > 0)
    if same and ratio <= 1.0 / 3.0:
        lab = "settled"
    elif same and ratio <= 1.0:
        lab = "slowing"
    else:
        lab = "not_settling"
    return {"label": lab, "n": len(ys), "first_delta": float(d_first),
            "late_delta": float(d_late), "ratio": float(ratio),
            "same_sign": bool(same)}


def window_trend(row: dict, key: str, first: int = FIRST_REC_INDEX) -> dict:
    """记录窗上的线性趋势（每 10T 的相对变化率）——用来判"是不是遍历态"。

    v1.14 的 C 档 20T 内 Cl −22%、B 档 +8%，都是单调漂移；只报均值会把趋势
    藏起来。这里给出斜率、首末窗比与拟合残差，供判"该等多久"。
    """
    ws = [w for w in row.get("windows", []) if w.get("index", -1) >= first]
    xs = np.array([0.5 * (w["t_start"] + w["t_end"]) for w in ws], dtype=float)
    ys = np.array([w.get(key, np.nan) for w in ws], dtype=float)
    m = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[m], ys[m]
    if xs.size < 2:
        return {"n": int(xs.size), "pct_per_10T": float("nan"),
                "first": float(ys[0]) if xs.size else float("nan"),
                "last": float(ys[-1]) if xs.size else float("nan"),
                "first_last_pct": float("nan"), "span_T": 0.0}
    slope, intercept = np.polyfit(xs, ys, 1)
    mean = float(ys.mean())
    per10 = 1000.0 * slope / mean if mean != 0 else float("nan")
    return {"n": int(xs.size), "pct_per_10T": float(per10),
            "first": float(ys[0]), "last": float(ys[-1]),
            "first_last_pct": float(100.0 * (ys[-1] / ys[0] - 1.0)),
            "span_T": float(xs[-1] - xs[0])}


def sensitivity_grid(a: dict, b: dict, c: dict, beta_a: float, beta_c: float,
                     betas: dict, keys=FIT_KEYS,
                     hows=("mean3", "last", "first")) -> dict:
    """3 个 β 口径 × 3 种取窗 = 9 组，逐量给出解释比与残差标签。

    目的不是挑一组好看的数，而是标出"哪些判读在所有 9 组里都不变"。
    """
    out = {}
    for k in keys:
        grid = {}
        for cname, beta_b in betas.items():
            for how in hows:
                ya, sa_ = window_mean(a, k, how)
                yc, sc_ = window_mean(c, k, how)
                yb, sb_ = window_mean(b, k, how)
                se_a = sa_ if np.isfinite(sa_) else 0.0
                se_c = sc_ if np.isfinite(sc_) else 0.0
                se_b = sb_ if np.isfinite(sb_) else 0.0
                p = predict_at(beta_a, ya, beta_c, yc, beta_b, se_a, se_c)
                comb = float(np.sqrt(se_b ** 2 + p["se"] ** 2))
                r = residual_verdict(yb, p["pred"], comb)
                s = explain_share(p["pred"], ya, yb)
                grid[f"{cname}|{how}"] = {"pred": p["pred"], "B": yb, "A": ya,
                                          "share": s["share"], "label": s["label"],
                                          "over_se": r["over_se"],
                                          "resid_label": r["label"]}
        labels = {v["resid_label"] for v in grid.values()}
        spreads = [v["over_se"] for v in grid.values()
                   if np.isfinite(v["over_se"])]
        counts = {}
        for v in grid.values():
            counts[v["resid_label"]] = counts.get(v["resid_label"], 0) + 1
        out[k] = {"grid": grid,
                  "resid_labels": sorted(labels),
                  "counts": counts,
                  # ≥7/9 组同标签才算"换口径/换窗仍成立"
                  "stable": max(counts.values()) >= 7 if counts else False,
                  "same_sign": len({bool(v["B"] > v["pred"])
                                    for v in grid.values()}) == 1,
                  "over_se_min": float(min(spreads)) if spreads else float("nan"),
                  "over_se_max": float(max(spreads)) if spreads else float("nan")}
    return out


# ---------------------------------------------------------------- 纯函数：直线预测
def line_at(x1: float, y1: float, x2: float, y2: float, x: float) -> float:
    if abs(x2 - x1) < 1e-15:
        raise ValueError("两点 x 相同，无法定直线")
    return float(y1 + (y2 - y1) * (x - x1) / (x2 - x1))


def line_slope(x1: float, y1: float, x2: float, y2: float) -> float:
    if abs(x2 - x1) < 1e-15:
        raise ValueError("两点 x 相同，无法定斜率")
    return float((y2 - y1) / (x2 - x1))


def predict_at(x1, y1, x2, y2, x, se1=0.0, se2=0.0) -> dict:
    """β 直线在 x 处的预测值与合并标准误（权重按区间位置线性传播）。

    `extrapolated` 只标事实（x 落在 [x1,x2] 外），不改标签——外推读数只作括号。
    """
    w = (float(x) - float(x1)) / (float(x2) - float(x1))
    pred = line_at(x1, y1, x2, y2, x)
    var = ((1.0 - w) * float(se1)) ** 2 + (w * float(se2)) ** 2
    return {"pred": pred, "slope": line_slope(x1, y1, x2, y2),
            "se": float(np.sqrt(var)),
            "extrapolated": bool(w < 0.0 or w > 1.0)}


def explain_share(pred_b: float, y_a: float, y_b: float) -> dict:
    """`explained = (pred − A)/(B − A)`：纯阻塞能解释实测增量的多少。"""
    tot = float(y_b) - float(y_a)
    if abs(tot) < 1e-15:
        return {"share": float("nan"), "total": tot,
                "label": "degenerate", "why": "A≈B，增量近零，比值无意义"}
    share = (float(pred_b) - float(y_a)) / tot
    label = ("blockage_overshoots" if share >= 1.0 else
             "blockage_dominant" if share >= 0.66 else
             "mixed" if share > 0.33 else "wall_model_dominant")
    return {"share": float(share), "total": tot, "label": label, "why": ""}


def residual_verdict(obs: float, pred: float, se: float,
                     mult: float = 2.0) -> dict:
    """实测 B 与预测 pred 的差是否超出噪声：≥mult 判"壁面另有贡献"。"""
    gap = abs(float(obs) - float(pred))
    if not np.isfinite(se) or se <= 0:
        return {"gap": gap, "over_se": float("nan"), "label": "no_noise"}
    ratio = gap / float(se)
    return {"gap": gap, "over_se": float(ratio),
            "label": ("wall_extra" if ratio >= mult else
                      "within_noise" if ratio < 1.0 else "marginal")}


# ---------------------------------------------------------------- 缓存
def cache_path(arm: str) -> Path:
    ny = ARMS[arm]["ny"] if ARMS[arm]["ny"] else "auto"
    return CACHE / f"v114_3d_re250_nz{NZ}_ny{ny}_t{int(T_TRANS + ARMS[arm]['t_rec'])}_{arm}.json"


def _candidates(arm: str) -> list[Path]:
    """该档所有可能的缓存路径：cache_path() 只覆盖当前 ny，ny 未定时补 glob。"""
    out = [cache_path(arm)]
    out += sorted(CACHE.glob(f"v114_3d_re250_nz{NZ}_ny*_t*_{arm}.json"))
    return out


def _load_arm(arm: str) -> dict | None:
    for p in _candidates(arm):
        r = _load(p)
        if r is not None:
            return r
    return None


def _load(p: Path) -> dict | None:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save(p: Path, payload: dict) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1,
                              default=v17._q), encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------- 跑一档
def run_arm(arm: str, ny: int) -> dict:
    cfg = ARMS[arm]
    ARMS[arm]["ny"] = int(ny)          # 让 cache_path() 用实际高度命名
    v111.wait_for_commit(need_mb=1100.0)
    print(f"[{arm}] 开跑 {cfg['label']}：nz={NZ}, ny={ny}, "
          f"{T_TRANS}T+{cfg['t_rec']}T (β={beta_geom(ny):.5f}) ...", flush=True)
    rec = {"t": [], "pre": [], "post": [], "u_core": []}

    def probe(t_over_T, sim):
        rho, ux, uy, uz = v17.readonly_retry(sim.macros, label="probe")
        pre = v112.band_profile(ux, *v112.X_PRE)
        rec["t"].append(float(t_over_T))
        rec["pre"].append(pre)
        rec["post"].append(v112.band_profile(ux, *v112.X_POST))
        rec["u_core"].append(float(pre.max()))
        return None

    row = v17.run_3d_windowed(RE, nz=NZ, ny=ny, t_trans=T_TRANS,
                              t_rec=cfg["t_rec"], tag=f"v114_{arm}",
                              case_extra={"top_bottom": cfg["top_bottom"]},
                              probe=probe)
    row["arm"] = arm
    row["top_bottom"] = cfg["top_bottom"]
    row["lz_over_d"] = NZ / D

    t = np.asarray(rec["t"], float)
    pre = np.asarray(rec["pre"], float)
    post = np.asarray(rec["post"], float)
    uc = np.asarray(rec["u_core"], float)
    m = t >= T_TRANS
    if not m.any():
        m = np.ones_like(t, dtype=bool)
    pre_m = pre[m].mean(axis=0)
    u_core = float(uc[m].mean())
    bl_pre = v112.boundary_layer(pre_m, u_core, y_half=ny // 2)
    beta = beta_geom(ny)
    r = u_core / 0.1
    row["wall"] = {
        "x_pre": list(v112.X_PRE), "x_post": list(v112.X_POST),
        "n_samples": int(m.sum()), "u_core_over_uin": r,
        "profile_pre": [float(v) for v in pre_m],
        "profile_post": [float(v) for v in post[m].mean(axis=0)],
        "bl_pre": bl_pre,
        "ny": int(ny), "h_eff": h_eff(ny),
        "beta_geom": beta,
        "beta_eff_flux": flux_beta(beta, r),
        "beta_eff_profile": beta + v112.blockage_boost(bl_pre["delta_star"],
                                                      h_eff(ny)),
        "note": "自由滑移：壁面无边界层；u_core 取前站剖面峰值（不是中心线值）",
    }
    _save(cache_path(arm), row)
    print(f"[{arm}] done steps={row['steps']} windows={len(row['windows'])} "
          f"wall={row['wall_min']:.1f} min  u_core/u_in={r:.4f} "
          f"β={beta:.5f}", flush=True)
    return row


# ---------------------------------------------------------------- 复用两档
def load_free_a() -> dict | None:
    """A：自由滑移 ny=80 的 40–70T 三窗（v1.12 自由档或 v1.11 nz=96 缓存）。"""
    return v112.load_free_arm()


def load_noslip_b() -> dict | None:
    return v112._load(v112.cache_path("noslip"))


def crosscheck_probe_arm(ap: dict, a: dict) -> dict:
    """A' 与 A 同几何同 seed：40–50T 那一个窗必须逐位相同（相对差 ≤1e-9）。"""
    wa = [w for w in a.get("windows", []) if w.get("index") == FIRST_REC_INDEX]
    wp = [w for w in ap.get("windows", []) if w.get("index") == FIRST_REC_INDEX]
    if not wa or not wp:
        return {"ok": None, "why": "缺 40–50T 记录窗"}
    det, ok = {}, True
    for k in ("cl_rms", "cd_mean", "st"):
        av, bv = wa[0].get(k), wp[0].get(k)
        if av is None or bv is None or not (np.isfinite(av) and np.isfinite(bv)):
            continue
        rel = abs(av - bv) / max(abs(av), 1e-12)
        det[k] = rel
        ok = ok and rel <= CROSSCHECK_ATOL
    return {"ok": ok, "detail": det,
            "why": "" if ok else "同协议复算不一致：A' 的 u_core 不能当 A 的探针"}


# ---------------------------------------------------------------- 汇总
def summarize() -> dict:
    a, b = load_free_a(), load_noslip_b()
    c = _load_arm("free62")
    ap = _load_arm("free80p")
    missing = [k for k, v in (("A_free80", a), ("B_noslip80", b),
                              ("C_free62", c), ("A'_free80p", ap)) if v is None]
    if missing:
        print(f"缺档：{missing}（先 --cases 再汇总）", flush=True)
        return {"label": "incomplete", "missing": missing}

    ny_c = int(c.get("wall", {}).get("ny") or 61)
    beta_a, beta_c = beta_geom(NY_A), beta_geom(ny_c)
    r_no = float(b.get("wall", {}).get("u_core_over_uin", U_CORE_NOSLIP))
    r_free = float(ap.get("wall", {}).get("u_core_over_uin"))
    beta_b_flux = flux_beta(beta_a, r_no)
    shift = wall_blockage_shift(r_no, r_free)
    beta_b_wallonly = beta_a + shift["delta_beta"]
    r_free_c = float(c.get("wall", {}).get("u_core_over_uin"))
    sc_match = selfconsistent_beta(beta_a, r_free, beta_c, r_free_c, beta_b_flux)

    c90 = _load_arm("free62l")
    b90 = _load_arm("noslip90")
    late = None
    if c90 is not None and b90 is not None:
        ny_c90 = int(c90.get("wall", {}).get("ny") or ny_c)
        beta_c90 = beta_geom(ny_c90)
        late = {
            "beta_c90": beta_c90, "ny_c90": ny_c90,
            "trend": {arm: {k: window_trend(row, k) for k in FIT_KEYS}
                      for arm, row in (("A", a), ("B90", b90), ("C90", c90))},
            # 预登记判据：末两窗比首两窗。振荡（符号相反）不算"未定常"，
            # 是另一种状态——两者都得报，不能只报一个标签。
            "settle": {arm: {k: settle_ratio(row, k) for k in FIT_KEYS}
                       for arm, row in (("A", a), ("B90", b90), ("C90", c90))},
            "settle_verdict": settle_verdict(a, b90, c90),
            # 90T 档取末 2 窗（80–90T）与全 5 窗两种，看趋势是否还在动结论
            "grid": sensitivity_grid(a, b90, c90, beta_a, beta_c90,
                                     {"flux": beta_b_flux,
                                      "wallonly": beta_b_wallonly,
                                      "selfconsistent": sc_match["beta"]},
                                     hows=("late2", "mean3")),
        }

    sa = v112.arm_stats(a)
    sb = v112.arm_stats(b)
    sc = v112.arm_stats(c)
    chk = crosscheck_probe_arm(ap, a)
    sens = sensitivity_grid(a, b, c, beta_a, beta_c,
                            {"flux": beta_b_flux, "wallonly": beta_b_wallonly,
                             "selfconsistent": sc_match["beta"]})

    per = {}
    for k in FIT_KEYS:
        ya, sa_ = sa[k]["mean"], sa[k]["sd"]
        yc, sc_ = sc[k]["mean"], sc[k]["sd"]
        yb, sb_ = sb[k]["mean"], sb[k]["sd"]
        se_a = sa_ / np.sqrt(max(sa[k]["n"], 1)) if np.isfinite(sa_) else float("nan")
        se_c = sc_ / np.sqrt(max(sc[k]["n"], 1)) if np.isfinite(sc_) else float("nan")
        se_b = sb_ / np.sqrt(max(sb[k]["n"], 1)) if np.isfinite(sb_) else float("nan")
        p_flux = predict_at(beta_a, ya, beta_c, yc, beta_b_flux, se_a, se_c)
        p_wall = predict_at(beta_a, ya, beta_c, yc, beta_b_wallonly, se_a, se_c)
        p_sc = predict_at(beta_a, ya, beta_c, yc, sc_match["beta"], se_a, se_c)
        comb = float(np.sqrt((se_b if np.isfinite(se_b) else 0.0) ** 2
                             + p_flux["se"] ** 2))
        r_flux = residual_verdict(yb, p_flux["pred"], comb)
        r_wall = residual_verdict(yb, p_wall["pred"], comb)
        r_sc = residual_verdict(yb, p_sc["pred"], comb)
        per[k] = {
            "A_free80": ya, "C_free_nc": yc, "B_noslip": yb,
            "pred_flux": p_flux["pred"], "pred_wallonly": p_wall["pred"],
            "pred_selfconsistent": p_sc["pred"],
            "slope_per_beta": p_flux["slope"],
            "se_a": se_a, "se_c": se_c, "se_b": se_b,
            "se_comb": comb,
            "share_flux": explain_share(p_flux["pred"], ya, yb),
            "share_wallonly": explain_share(p_wall["pred"], ya, yb),
            "share_selfconsistent": explain_share(p_sc["pred"], ya, yb),
            "resid_flux": r_flux, "resid_wallonly": r_wall,
            "resid_selfconsistent": r_sc,
            # 口径稳健性：三列的显著性判读是否一致（不一致就说明该量"看口径"）
            "convention_labels": [r_flux["label"], r_wall["label"], r_sc["label"]],
            "convention_stable": len({r_flux["label"], r_wall["label"],
                                      r_sc["label"]}) == 1,
            "extrapolated": p_flux["extrapolated"] or p_wall["extrapolated"],
        }

    labels = [per[k]["share_flux"]["label"] for k in LABEL_KEYS]
    if any(l == "degenerate" for l in labels):
        overall = "incomplete"
    elif all(l == "blockage_overshoots" for l in labels):
        overall = "blockage_overshoots"
    elif all(l in ("blockage_overshoots", "blockage_dominant") for l in labels):
        overall = "blockage_dominant"
    elif any(l == "wall_model_dominant" for l in labels):
        overall = "wall_model_dominant"
    else:
        overall = "mixed"

    summary = {
        "re": RE, "nz": NZ, "lz_over_d": NZ / D,
        "t_span": [T_TRANS, T_TRANS + T_REC_A],
        "beta": {"a_free80": beta_a, "c_free": beta_c, "ny_c": ny_c,
                 "b_noslip_flux": beta_b_flux,
                 "b_noslip_wallonly": beta_b_wallonly,
                 "target_flux": BETA_NOSLIP_FLUX_FALLBACK,
                 "selfconsistent": sc_match},
        "probe": {"u_core_noslip": r_no, "u_core_free80": r_free,
                  "u_core_free_c": r_free_c,
                  "wall_shift": shift, "crosscheck": chk},
        "stability": {k: {"convention_labels": v["convention_labels"],
                          "stable": v["convention_stable"]}
                      for k, v in per.items()},
        "sensitivity": sens,
        "late": late,
        "arms": {"A": {"stats": sa, "wall": a.get("wall", {})},
                 "B": {"stats": sb, "wall": b.get("wall", {})},
                 "C": {"stats": sc, "wall": c.get("wall", {})},
                 "A_probe": {"wall": ap.get("wall", {})}},
        "per_key": per, "label": overall,
        "definition": "explained=(pred−A)/(B−A)，pred 取自自由滑移 A→C 的 β 直线；"
                      "三列口径：flux（自由滑移 δ*≡0）/ wall-only（扣掉 A' 势流部分）"
                      "/ self-consistent（令自由滑移自身 β_eff(β) 等于目标后反解 β）；"
                      "三列同时报，不挑一个当真值，`stability` 记录读数是否随口径翻转",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "v114_blockmatch.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1,
                              default=v17._q), encoding="utf-8")
    print_table(summary)
    print(f"summary -> {out.relative_to(ROOT)}", flush=True)
    make_figure(summary)
    if summary.get("late"):
        c90_ = _load_arm("free62l")
        b90_ = _load_arm("noslip90")
        if c90_ is not None and b90_ is not None:
            make_trend_figure(a, b90_, c90_)
    return summary


def print_table(s: dict) -> None:
    b = s["beta"]
    print(f"\n== v1.14 阻塞解耦 Re={s['re']:.0f} Lz={s['lz_over_d']:.0f}D "
          f"{s['t_span'][0]:.0f}-{s['t_span'][1]:.0f}T ==", flush=True)
    print(f"β: A(free ny=80)={b['a_free80']:.5f}  C(free ny={b['ny_c']})="
          f"{b['c_free']:.5f}  B(noslip) flux={b['b_noslip_flux']:.5f} "
          f"wall-only={b['b_noslip_wallonly']:.5f}", flush=True)
    sh = s["probe"]["wall_shift"]
    scm = b.get("selfconsistent") or {}
    print(f"u_core/u_in: noslip={s['probe']['u_core_noslip']:.4f} "
          f"free80={s['probe']['u_core_free80']:.4f} "
          f"free_c={s['probe']['u_core_free_c']:.4f} ⇒ 纯壁面 Δβ="
          f"{sh['delta_beta']:.5f} (Δδ*={sh['delta_star']:.2f} lu)", flush=True)
    if scm:
        print(f"自洽口径：目标 β_eff={b['b_noslip_flux']:.5f} → β={scm['beta']:.5f} "
              f"(ny≈{scm['ny']:.1f})，区间内={scm['inside']}", flush=True)
    print(f"{'量':<10}{'A':>9}{'C':>9}{'B':>9}"
          f"{'pred(f)':>9}{'pred(w)':>9}{'pred(sc)':>9}{'解释比':>8}{'残差/SE':>9}  判读",
          flush=True)
    for k, v in s["per_key"].items():
        print(f"{k:<10}{v['A_free80']:>9.5f}{v['C_free_nc']:>9.5f}"
              f"{v['B_noslip']:>9.5f}{v['pred_flux']:>9.5f}"
              f"{v['pred_wallonly']:>9.5f}{v['pred_selfconsistent']:>9.5f}"
              f"{v['share_flux']['share']:>8.3f}"
              f"{v['resid_flux']['over_se']:>9.2f}  "
              f"{v['share_flux']['label']}"
              f"{'' if v['convention_stable'] else ' (口径翻转)'}", flush=True)
    print(f"总判读：{s['label']}", flush=True)
    late = s.get("late")
    if late:
        print(f"\n== v1.15 90T 遍历性复核（C90 β={late['beta_c90']:.5f}）==",
              flush=True)
        sv = late.get("settle_verdict") or {}
        if sv:
            print(f"  预登记判据（末两窗/首两窗）：verdict={sv['verdict']} "
                  f"labels={sv['labels']}", flush=True)
            print(f"  末窗反弹/首段变化：{ {k: round(v, 1) for k, v in sv['late_over_first_pct'].items()} } "
                  f"振荡档={sv['oscillating']}", flush=True)
        for arm, ks in late["trend"].items():
            seg = "  ".join(f"{k} {v['pct_per_10T']:+.2f}%/10T"
                            f"(首末 {v['first_last_pct']:+.1f}%)"
                            for k, v in ks.items())
            print(f"  {arm:<4} {seg}", flush=True)
        for k, v in late["grid"].items():
            counts = v["counts"]
            print(f"  {k:<10} stable={v['stable']} counts={counts} "
                  f"over_se {v['over_se_min']:.2f}-{v['over_se_max']:.2f}",
                  flush=True)


def make_trend_figure(a: dict, b90: dict, c90: dict) -> None:
    """遍历性面板（v1.15）：三档五窗轨迹 + 末两窗/首两窗判据。

    这一轮的结论全在"末窗回升"上，只看均值看不出来，所以必须画轨迹。
    末窗用空心点标记，并把 settle 标签写进图内——避免读者以为图在暗示收敛。
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    arms = (("A  free ny=80", a, "#2980b9"), ("B90 noslip", b90, "#c0392b"),
            ("C90 free ny=61", c90, "#8e44ad"))
    keys = (("cl_rms", "Cl_rms"), ("cd_mean", "Cd"), ("st", "St"))
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3), constrained_layout=True)
    for ax, (key, title) in zip(axes, keys):
        for lab, row, col in arms:
            ws = [w for w in row.get("windows", []) if w.get("index", -1) >= FIRST_REC_INDEX]
            xs = [0.5 * (w["t_start"] + w["t_end"]) for w in ws]
            ys = [w.get(key) for w in ws]
            ax.plot(xs, ys, "o-", ms=3.4, lw=1.2, color=col, label=lab)
            ax.plot([xs[-1]], [ys[-1]], "o", ms=6.5, mfc="none", mec=col, mew=1.4)
            sr = settle_ratio(row, key)
            ax.annotate(f"{sr['label'].replace('_', ' ')}",
                        xy=(xs[-1], ys[-1]), xytext=(3, 4),
                        textcoords="offset points", fontsize=6, color=col)
        ax.set_title(f"{title}  late2/first2", fontsize=8.5)
        ax.set_xlabel("t / T", fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        ax.margins(x=0.13)
        if key == "cl_rms":
            ax.legend(fontsize=6.5, loc="best")
    fig.suptitle("v1.15 window-length recheck: 40-90T, hollow=last window, "
                 "label=late2/first2 ratio (all not_settling)", fontsize=9)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "v115_settle.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"trend figure -> {out}", flush=True)


def make_figure(s: dict) -> None:
    """β → 读数 的三点图：A、C 连直线，B 垂直落到直线上即为"纯阻塞"预测。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    keys = [("cl_rms", "Cl_rms"), ("st", "St"), ("cd_mean", "Cd")]
    b = s["beta"]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    for ax, (k, name) in zip(axes, keys):
        v = s["per_key"][k]
        xs = [b["a_free80"], b["c_free"]]
        ys = [v["A_free80"], v["C_free_nc"]]
        ax.plot(xs, ys, "o-", color="#1f77b4", label="free-slip (measured)")
        ax.plot([b["b_noslip_flux"]], [v["B_noslip"]], "s", color="#d62728",
                label="no-slip (measured)")
        # 三个 β 口径的预测点（v1.14 核心：同一个"匹配阻塞"有三个答案）
        scm = b.get("selfconsistent") or {}
        marks = [(b["b_noslip_flux"], v["pred_flux"], "^", "flux (ny=61)"),
                 (scm.get("beta"), v["pred_selfconsistent"], "v",
                  f"self-consistent (ny={scm.get('ny', float('nan')):.1f})"),
                 (b["b_noslip_wallonly"], v["pred_wallonly"], "D",
                  "wall-only (ny=66.6)")]
        for x, y, mk, lab in marks:
            if x is None or y is None:
                continue
            ax.plot([x], [y], mk, mfc="none", color="#2ca02c", ms=5,
                    label="blockage prediction" if mk == "^" else None)
        ax.annotate("", xy=(marks[1][0], marks[1][1]), xytext=(marks[2][0], marks[2][1]),
                    arrowprops=dict(arrowstyle="<->", color="#2ca02c", lw=0.9))
        ax.vlines(b["b_noslip_flux"], v["pred_flux"], v["B_noslip"],
                  color="#7f7f7f", ls=":", lw=1.0)
        ax.set_xlabel("beta_eff")
        ax.set_ylabel(name)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6.5, loc="best")
    fig.suptitle(f"v1.14 blockage decoupling (Re={s['re']:.0f}, "
                 f"Lz={s['lz_over_d']:.0f}D)", fontsize=9)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "v114_blockmatch.png", dpi=150)
    print(f"figure -> figures/v114_blockmatch.png", flush=True)


# ---------------------------------------------------------------- 自检与入口
def smoke() -> None:
    r = height_for_beta(beta_geom(NY_A))
    assert r["ny"] == NY_A and r["resid"] < 1e-12, r
    assert abs(flux_beta(0.2, 1.0) - 0.2) < 1e-15
    tgt = flux_beta(beta_geom(NY_A), U_CORE_NOSLIP)
    got = height_for_beta(tgt)
    assert got["ny"] in (61, 62), got
    assert got["resid_pct"] < 1.0, got
    assert abs(line_at(0, 0, 1, 2, 0.5) - 1.0) < 1e-15
    sh = wall_blockage_shift(1.0688, 1.02)
    assert 0.0 < sh["delta_beta"] < 0.1, sh
    # 自洽反解：目标落在自由滑移 β_eff 区间内时必须解在两端 β 之间
    sc = selfconsistent_beta(beta_geom(80), 1.0234, beta_geom(61), 1.0135, tgt)
    assert beta_geom(80) < sc["beta"] < beta_geom(61), sc
    assert sc["inside"] is True, sc
    print(f"smoke ok: target β={tgt:.5f} → ny={got['ny']} "
          f"(β={got['beta_eff']:.5f}, {got['resid_pct']:.3f}%)；"
          f"自洽 ny≈{sc['ny']:.1f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cases", default="",
                    help="free62 / free80p / free62l / noslip90，逗号分隔")
    ap.add_argument("--resummarize", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return
    if args.resummarize:
        summarize()
        return

    # C 的 ny 由 B 的质量守恒口径目标反解（先读 v1.12 缓存，缺则用回退常数）
    b = load_noslip_b()
    r_no = float(b.get("wall", {}).get("u_core_over_uin", U_CORE_NOSLIP)) \
        if b else U_CORE_NOSLIP
    tgt = flux_beta(beta_geom(NY_A), r_no)
    chosen = height_for_beta(tgt)
    ARMS["free62"]["ny"] = chosen["ny"]
    ARMS["free62l"]["ny"] = chosen["ny"]        # v1.15 同 ny 拉到 90T
    print(f"目标 β_eff(flux)={tgt:.5f} → ny={chosen['ny']} "
          f"(β={chosen['beta_eff']:.5f}, 残差 {chosen['resid_pct']:.3f}%)", flush=True)

    todo = ([x.strip() for x in args.cases.split(",") if x.strip()]
            if args.cases else ["free62", "free80p"])
    for arm in todo:
        if arm not in ARMS:
            raise SystemExit(f"未知档 {arm}；可选 {list(ARMS)}")
        p = cache_path(arm)
        if _load_arm(arm) is not None:
            print(f"[skip] {p.name} 已存在", flush=True)
            continue
        run_arm(arm, int(ARMS[arm]["ny"]))
    summarize()


if __name__ == "__main__":
    main()
