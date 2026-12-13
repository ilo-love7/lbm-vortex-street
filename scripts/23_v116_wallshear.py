"""v1.16 壁面剪切独立核对：第一个不经过力系数、也不经过 u_core 的壁面读数。

为什么做
--------
v1.11–v1.15 的所有壁面结论，走的都是**同一条间接链**：

    力系数（Cl/Cd/St） → u_core（前站剖面峰值） → δ*/β_eff → 阻塞剥离

这条链上每一环都依赖上一环的口径，所以 v1.14 一旦发现"匹配 β_eff 有三个答案"，
后面全部判读就一起变软。要跳出这条链，只能换一个**物理上独立**的观测量。

壁面剪切应力 τ_w 就是那个量：它对**壁面格点的法向梯度**积分，不经过 u_core、
不经过 β、也不经过任何力系数。它直接回答"壁面到底给流体多少摩擦"。

设计（只跑一档）
----------------
- **no_slip**：新跑 40T+30T 重采（v1.12 的缓存只存了 x 区间平均剖面，信息量
  不足以做沿程核对）。probe 每 UZ_EVERY 步采两样东西：
  1. `τ_w(x)`：全长 nx=320 的**沿程**壁面剪切（下半壁 + 上半壁）；
  2. 16 个 x 站的**完整 ux 剖面**（用于 θ(x)、δ*(x)、U(x)）。
- **free_slip**：不跑。自由滑移壁的切向应力**解析为零**（对称条件不产生切向
  动量交换），所以对照臂的 τ_w ≡ 0 不需要数值验证。

两条独立通道的互证
------------------
本算例的价值在于让 τ_w 和剖面矩**互相检验**，而不是用同一个量自证：

- 通道 A：τ_w(x) 来自**壁面第一、二层的速度差**（近壁梯度）；
- 通道 B：dθ/dx 来自**整个剖面的二阶矩**（边界层动量亏损）。

定常二维边界层动量积分要求二者满足

    dθ/dx + (θ + δ*)/U · dU/dx = Cf/2,        Cf = τ_w / (0.5 ρ U²)

若残差在十几到几十个百分点内，说明两套读数自洽、τ_w 可信；若残差远大于 1，
说明段平均或采样不足——**这也是结论**，并且能直接指出"哪种核对方式不能用"。

明确否掉的一种错核对
--------------------
不能用 `F_fric(总壁面摩擦) = ΔF_cyl(Cd 增量)`。壁面摩擦主要被**驱动压力梯度**
平衡，不是转成圆柱阻力；二者量级差近一个数量级（见汇总）。这条要写在报告里，
否则以后一定会有人（包括我）再试一次。

口径
----
- 壁面位置：`solver3d` 的 no_slip 是 **on-node**（`solid[0,:]=solid[-1,:]=True`），
  所以 y=0 是固体格点、y=1 是第一个流体格点，**Δy = 1 lu**。
- 剪切用二阶单侧差分（壁面 u=0）：`τ = ν(4u₁ − u₂)/2`；一阶 `ν·u₁` 同时报，
  两者差 1.5 倍左右，判读只用二阶、一阶当上界。
- ν 由 τ=0.5192 反算：`ν = (τ − 0.5)/3 = 0.0064`（与 v1.12 同一算例）。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v17 = _load("v17", "scripts/15_v17_window.py")
v112 = _load("v112", "scripts/21_v112_wall.py")   # band_profile / boundary_layer

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "v116_cache"
NPZ = RESULTS / "v116_wallshear.npz"
SUMMARY = RESULTS / "v116_wallshear.json"

RE = 250.0
NZ, NY, D = 96, 80, 16.0
TAU = 0.5192
NU = (TAU - 0.5) / 3.0                 # 0.0064
T_TRANS, T_REC = 40.0, 30.0
# 站点止于 270：出口 sponge 从 nx-32=288 起，再往右的剖面被海绵层改写。
X_STATIONS = tuple(range(10, 281, 20))          # 10,30,…,270 共 14 站
X_CYL_LO, X_CYL_HI = 70.0, 90.0                 # 圆柱（cx=80, r=8）附近的段不做动量积分
X_PRE, X_POST = (30, 60), (150, 200)


# ---------------------------------------------------------------- 纯函数
def shear_from_profile(prof, nu: float = NU, order: int = 2) -> float:
    """由法向剖面算壁面剪切应力 τ_w = μ du/dy|_{y=0}（格子单位，ρ=1）。

    `prof[0]` 是壁面值（on-node 无滑移 ⇒ 恒为 0），`prof[1]`、`prof[2]` 是第一、
    第二流体层。二阶单侧差分 f'(0) ≈ (−3f₀+4f₁−f₂)/(2h)，h=Δy=1。
    """
    p = np.asarray(prof, dtype=float).ravel()
    if p.size < 3:
        raise ValueError(f"剖面至少 3 点，得到 {p.size}")
    u1, u2 = float(p[1]), float(p[2])
    if order == 1:
        return nu * u1
    if order == 2:
        return nu * (4.0 * u1 - u2) / 2.0
    raise ValueError(f"未知阶数 {order}")


def shear_field(uxy, nu: float = NU, order: int = 2):
    """(ny,nx) 展向平均 ux → 下半壁/上半壁的沿程 τ_w(x)。

    上半壁第一流体层是 y=ny−2、第二层 y=ny−3（向内递减，故差分方向相反）。
    返回 `(tau_low, tau_up)`，两者都取"壁面对流体的 x 向应力"符号（应 >= 0）。
    """
    a = np.asarray(uxy, dtype=float)
    if a.ndim != 2:
        raise ValueError(f"需要 (ny,nx)，得到 {a.shape}")
    if a.shape[0] < 5:
        raise ValueError(f"ny={a.shape[0]} 太小")
    if order == 1:
        low = nu * a[1, :]
        up = nu * a[-2, :]
    else:
        low = nu * (4.0 * a[1, :] - a[2, :]) / 2.0
        up = nu * (4.0 * a[-2, :] - a[-3, :]) / 2.0
    return low, up


def skin_friction(tau, u_core, rho: float = 1.0):
    """Cf = τ_w / (0.5 ρ U²)；U 取当地剖面峰值（边界层外缘）。"""
    t = np.asarray(tau, dtype=float)
    u = np.asarray(u_core, dtype=float)
    den = 0.5 * rho * u ** 2
    out = np.full_like(t, np.nan)
    ok = np.isfinite(t) & np.isfinite(u) & (u > 0)
    out[ok] = t[ok] / den[ok]
    return out


def momentum_residual(x, theta, dstar, u_core, tau_w, rho: float = 1.0) -> dict:
    """逐段检验二维定常边界层动量积分：dθ/dx + (θ+δ*)/U dU/dx = Cf/2。

    段 i 用相邻两站 [i, i+1]：`dθ/dx` 与 `dU/dx` 取中心差分；`Cf` 取两端平均
    （τ_w 与 U 都取局部值，不能拿全长平均值代替，否则会人为造出大残差）。
    """
    x = np.asarray(x, dtype=float)
    th = np.asarray(theta, dtype=float)
    ds = np.asarray(dstar, dtype=float)
    uc = np.asarray(u_core, dtype=float)
    tw = np.asarray(tau_w, dtype=float)
    if not (x.size == th.size == ds.size == uc.size == tw.size):
        raise ValueError("五组输入长度必须一致")
    if x.size < 3:
        raise ValueError(f"至少 3 站，得到 {x.size}")
    rows = []
    for i in range(x.size - 1):
        dx = x[i + 1] - x[i]
        if dx <= 0:
            raise ValueError(f"x 站未单调：{x[i]}→{x[i+1]}")
        dth = (th[i + 1] - th[i]) / dx
        duc = (uc[i + 1] - uc[i]) / dx
        u_mid = 0.5 * (uc[i] + uc[i + 1])
        th_mid = 0.5 * (th[i] + th[i + 1])
        ds_mid = 0.5 * (ds[i] + ds[i + 1])
        cf = 0.5 * (tw[i] + tw[i + 1]) / (0.5 * rho * u_mid ** 2)
        lhs = dth
        rhs = cf / 2.0 - (th_mid + ds_mid) / u_mid * duc
        scale = max(abs(lhs), abs(rhs), 1e-12)
        rows.append({"x_mid": 0.5 * (x[i] + x[i + 1]), "dtheta_dx": float(lhs),
                     "cf_half": float(cf / 2.0), "pressure_term": float(
                         -(th_mid + ds_mid) / u_mid * duc),
                     "rhs": float(rhs), "resid": float(lhs - rhs),
                     "rel": float(abs(lhs - rhs) / scale)})
    rels = np.array([r["rel"] for r in rows], dtype=float)
    rels = rels[np.isfinite(rels)]
    return {"segments": rows,
            "rel_median": float(np.median(rels)) if rels.size else float("nan"),
            "rel_max": float(rels.max()) if rels.size else float("nan")}


def drop_cylinder_segments(mom: dict, lo: float = X_CYL_LO,
                           hi: float = X_CYL_HI) -> dict:
    """剔除圆柱附近的段再做残差统计。

    边界层动量积分要求"壁面平行流 + 无体积力"；圆柱在 x≈80 处给流体加体积力、
    并让势流急剧加速，那一段的残差没有物理含义。**先剔除再统计**，否则一个坏段
    就能把中位数以外的最大残差顶到离谱，让人误判整条通道。
    """
    segs = [s for s in mom.get("segments", []) if not (lo <= s["x_mid"] <= hi)]
    rels = np.array([s["rel"] for s in segs], dtype=float)
    rels = rels[np.isfinite(rels)]
    return {"segments": segs,
            "dropped": len(mom.get("segments", [])) - len(segs),
            "rel_median": float(np.median(rels)) if rels.size else float("nan"),
            "rel_max": float(rels.max()) if rels.size else float("nan")}


def shear_verdict(mom: dict, tol: float = 0.20) -> dict:
    """判定：残差中位数 < tol ⇒ 两条通道自洽；否则说明段平均不足以支撑核对。"""
    m = mom.get("rel_median", float("nan"))
    if not np.isfinite(m):
        label = "insufficient"
    elif m < tol:
        label = "two_channels_consistent"
    elif m < 4 * tol:
        label = "marginal"
    else:
        label = "inconsistent_do_not_use"
    return {"label": label, "rel_median": m, "tol": tol,
            "note": "τ_w 来自近壁梯度、dθ/dx 来自剖面矩，两通道独立"}


def total_friction(tau_avg, x_grid) -> dict:
    """两壁总摩擦 F = 2∫τ_w dx（单位展向）；对照圆柱力 F_cyl = Cd·0.5ρU²D。"""
    t = np.asarray(tau_avg, dtype=float)
    x = np.asarray(x_grid, dtype=float)
    one_wall = float(np.trapezoid(t, x))
    return {"one_wall": one_wall, "total": 2.0 * one_wall,
            "span_lu": float(x[-1] - x[0])}


# ---------------------------------------------------------------- 采样与运行
def run_noslip() -> dict:
    v111 = _load("v111", "scripts/20_v111_boxrecheck.py")
    v111.wait_for_commit(need_mb=1200.0)
    print(f"[noslip] 开跑 壁面剪切沿程采样：nz={NZ}, ny={NY}, "
          f"{T_TRANS}T+{T_REC}T ...", flush=True)
    rec = {"t": [], "tau_low": [], "tau_up": [], "prof": [], "tau_low1": []}

    def probe(t_over_T, sim):
        rho, ux, uy, uz = v17.readonly_retry(sim.macros, label="probe")
        uxy = np.asarray(ux, dtype=float).mean(axis=0)      # (ny,nx)
        low, up = shear_field(uxy)
        low1, _ = shear_field(uxy, order=1)
        rec["t"].append(float(t_over_T))
        rec["tau_low"].append(low.astype(np.float32))
        rec["tau_up"].append(up.astype(np.float32))
        rec["tau_low1"].append(low1.astype(np.float32))
        rec["prof"].append(np.asarray(uxy[:, X_STATIONS], dtype=np.float32))
        return None

    row = v17.run_3d_windowed(RE, nz=NZ, ny=NY, t_trans=T_TRANS, t_rec=T_REC,
                              tag="v116_noslip",
                              case_extra={"top_bottom": "no_slip"},
                              probe=probe)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        NPZ,
        t=np.asarray(rec["t"], float),
        tau_low=np.asarray(rec["tau_low"], np.float32),
        tau_up=np.asarray(rec["tau_up"], np.float32),
        tau_low1=np.asarray(rec["tau_low1"], np.float32),
        prof=np.asarray(rec["prof"], np.float32),
        x_stations=np.asarray(X_STATIONS, int),
        cols=np.arange(NY, dtype=int),
    )
    (CACHE / "v116_row.json").write_text(
        json.dumps({k: v for k, v in row.items() if k != "windows"},
                   ensure_ascii=False), encoding="utf-8")
    print(f"[noslip] done steps={row['steps']} wall={row['wall_min']:.1f} min "
          f"samples={len(rec['t'])}", flush=True)
    return row


# ---------------------------------------------------------------- 汇总
def summarize() -> dict:
    if not NPZ.exists():
        raise SystemExit(f"缺 {NPZ.name}，先跑 --run")
    z = np.load(NPZ)
    t = z["t"]
    m = t >= T_TRANS
    if not m.any():
        m = np.ones_like(t, dtype=bool)
    tau_low = z["tau_low"][m].astype(float).mean(axis=0)
    tau_up = z["tau_up"][m].astype(float).mean(axis=0)
    tau_low1 = z["tau_low1"][m].astype(float).mean(axis=0)
    prof = z["prof"][m].astype(float).mean(axis=0)          # (ny, n_station)
    xs = z["x_stations"].astype(int)
    nx = tau_low.size
    x_grid = np.arange(nx, dtype=float)

    tau_avg = 0.5 * (tau_low + tau_up)
    asym = float(np.nanmax(np.abs(tau_low - tau_up)))
    cf = skin_friction(tau_avg, np.full_like(tau_avg, np.nan))

    # 16 站的剖面量与局地 U
    theta, dstar, u_core, shape = [], [], [], []
    for j in range(prof.shape[1]):
        p = prof[:, j]
        u = float(np.max(p))
        bl = v112.boundary_layer(p, u, y_half=NY // 2)
        theta.append(bl["theta"])
        dstar.append(bl["delta_star"])
        u_core.append(u)
        shape.append(bl["shape_H"])
    tau_st = np.array([float(np.mean(tau_avg[max(0, s - 5):s + 6]))
                       for s in xs], dtype=float)
    mom_all = momentum_residual(xs.astype(float), theta, dstar, u_core, tau_st)
    mom = drop_cylinder_segments(mom_all)
    tot = total_friction(tau_avg, x_grid)

    # 与 v1.12 的 Cd 增量对照（不相等，只用来展示量级差）
    try:
        v12 = json.loads((RESULTS / "v112_wall.json").read_text(encoding="utf-8"))
        cd_no = float(v12["arms"]["noslip"]["stats"]["cd_mean"]["mean"])
        cd_fr = float(v12["arms"]["free"]["stats"]["cd_mean"]["mean"])
        d_cd = cd_no - cd_fr
    except Exception:
        cd_no = cd_fr = d_cd = float("nan")
    q = 0.5 * 1.0 * 0.1 ** 2 * D          # 参考动压 × D（Cd 的定义分母）
    f_cyl = d_cd * q if np.isfinite(d_cd) else float("nan")

    out = {
        "protocol": {"re": RE, "nz": NZ, "ny": NY, "d": D, "nu": NU, "tau": TAU,
                     "t_trans": T_TRANS, "t_rec": T_REC,
                     "window": "40-70T 时间平均", "samples": int(m.sum()),
                     "x_stations": list(X_STATIONS),
                     "shear": "二阶单侧差分 τ=ν(4u1−u2)/2；壁面 on-node，Δy=1"},
        "tau_pre": {"mean": float(tau_avg[X_PRE[0]:X_PRE[1]].mean()),
                    "order2_pre_station": float(np.mean(tau_st[(xs >= X_PRE[0]) & (xs < X_PRE[1])]))
                    if np.any((xs >= X_PRE[0]) & (xs < X_PRE[1])) else float("nan")},
        "tau_post": {"mean": float(tau_avg[X_POST[0]:X_POST[1]].mean())},
        "order1_vs_order2_ratio": float(np.nanmean(tau_low1) / np.nanmean(tau_avg))
        if np.nanmean(tau_avg) != 0 else float("nan"),
        "asym_low_vs_up": asym,
        "profile_stations": {"x": [int(v) for v in xs],
                             "theta": [float(v) for v in theta],
                             "delta_star": [float(v) for v in dstar],
                             "u_core": [float(v) for v in u_core],
                             "shape_H": [float(v) for v in shape],
                             "tau": [float(v) for v in tau_st]},
        "momentum": mom,
        "momentum_all_segments": mom_all,
        "verdict": shear_verdict(mom),
        "friction": tot,
        "cd_link": {"cd_no_slip": cd_no, "cd_free": cd_fr, "delta_cd": d_cd,
                    "delta_f_cyl": float(f_cyl),
                    "ratio_fric_over_cyl": float(tot["total"] / f_cyl)
                    if np.isfinite(f_cyl) and f_cyl != 0 else float("nan")},
    }
    SUMMARY.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    make_figure(x_grid, tau_avg, tau_low, tau_up, xs, theta, dstar, mom)
    print(f"summary -> {SUMMARY.relative_to(ROOT)}", flush=True)
    v = out["verdict"]
    print(f"判定：{v['label']}（动量积分残差中位数 {v['rel_median']:.1%}）",
          flush=True)
    print(f"总摩擦 F={tot['total']:.4f} vs Cd 增量对应的力 "
          f"{out['cd_link']['delta_f_cyl']:.4f}（比 "
          f"{out['cd_link']['ratio_fric_over_cyl']:.1f}×）", flush=True)
    return out


def make_figure(x_grid, tau_avg, tau_low, tau_up, xs, theta, dstar, mom) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3), constrained_layout=True)
    a = axes[0]
    a.plot(x_grid, tau_low, lw=1.0, color="#c0392b", label="lower wall")
    a.plot(x_grid, tau_up, lw=1.0, ls="--", color="#e67e22", label="upper wall")
    a.plot(x_grid, tau_avg, lw=1.6, color="#2c3e50", label="mean")
    a.axvline(80, color="#7f7f7f", lw=0.8, ls=":")
    a.set_title("tau_w(x)  (cylinder at x=80)", fontsize=8.5)
    a.set_xlabel("x / lu", fontsize=7.5)
    a.set_ylabel("tau_w", fontsize=7.5)
    a.legend(fontsize=6.5)
    a.grid(alpha=0.25, lw=0.5)

    b = axes[1]
    b.plot(xs, theta, "o-", ms=3.4, color="#2980b9", label="theta")
    b.plot(xs, dstar, "s-", ms=3.2, color="#8e44ad", label="delta*")
    b.set_title("boundary-layer integrals at 16 stations", fontsize=8.5)
    b.set_xlabel("x / lu", fontsize=7.5)
    b.legend(fontsize=6.5)
    b.grid(alpha=0.25, lw=0.5)

    c = axes[2]
    seg = mom["segments"]
    xm = [s["x_mid"] for s in seg]
    c.plot(xm, [s["dtheta_dx"] for s in seg], "o-", ms=3.2, color="#2980b9",
           label="dtheta/dx")
    c.plot(xm, [s["rhs"] for s in seg], "s-", ms=3.2, color="#c0392b",
           label="Cf/2 - pressure")
    c.axhline(0, color="#7f7f7f", lw=0.6)
    c.set_title(f"momentum integral, median resid {mom['rel_median']:.0%}",
                fontsize=8.5)
    c.set_xlabel("x / lu", fontsize=7.5)
    c.legend(fontsize=6.5)
    c.grid(alpha=0.25, lw=0.5)
    fig.suptitle("v1.16 wall shear: two independent channels", fontsize=9)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "v116_wallshear.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"figure -> {out.relative_to(ROOT)}", flush=True)


def smoke() -> None:
    """纯函数自检：抛物线剖面给精确壁面梯度；动量积分在解析解上闭合。"""
    # 1) u = a y² ⇒ du/dy(0)=0；换成 u = a y 才线性。
    #    取 u(y) = c1*y + c2*y²：壁面梯度恰为 c1，二阶单侧差分应精确。
    c1, c2 = 0.05, -0.002
    prof = np.array([c1 * y + c2 * y * y for y in range(6)])
    got = shear_from_profile(prof, nu=1.0, order=2)
    assert abs(got - c1) < 1e-12, (got, c1)
    got1 = shear_from_profile(prof, nu=1.0, order=1)
    assert abs(got1 - prof[1]) < 1e-12
    # 2) shear_field 对上下壁给同值（对称剖面）
    ny, nx = 80, 20
    uxy = np.zeros((ny, nx))
    for y in range(ny):
        yy = min(y, ny - 1 - y)
        uxy[y, :] = c1 * yy + c2 * yy * yy
    low, up = shear_field(uxy, nu=1.0)
    assert np.allclose(low, up, atol=1e-12)
    assert abs(low.mean() - c1) < 1e-12
    # 3) 动量积分在构造解上闭合：取 θ=θ0+dθ·x、δ*、U 常数、τ=2·Cf/2·q
    xs = np.linspace(0, 100, 6)
    th = 1.0 + 0.001 * xs
    ds = np.full_like(xs, 2.0)
    uc = np.full_like(xs, 0.1)
    dthdx = 0.001
    tw = np.full_like(xs, 2.0 * dthdx * 0.5 * 1.0 * 0.1 ** 2)   # dθ/dx = Cf/2
    mom = momentum_residual(xs, th, ds, uc, tw)
    assert mom["rel_median"] < 1e-9, mom["rel_median"]
    # 4) 人为把 τ 翻倍 ⇒ 残差应显著
    mom2 = momentum_residual(xs, th, ds, uc, tw * 2)
    assert mom2["rel_median"] > 0.1, mom2["rel_median"]
    print("smoke ok")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--resummarize", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
    elif args.run:
        run_noslip()
        summarize()
    else:
        summarize()
