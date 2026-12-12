"""v1.12 上下壁条件消融：自由滑移 vs 无滑移（Re=250, Lz=6D, 40T+30T 三窗）。

为什么做
--------
v1.6–v1.11 全部三维结论都建立在**自由滑移**上下壁上：壁面允许切向滑移，
壁面附近仍保留完整的展向自由度。真实风洞壁面无滑移，会形成边界层、抬升
有效阻塞比、并吃掉贴壁的展向运动。若 Cl_rms / St 对壁面条件敏感，那么
"三维效应把 Cl_rms 压掉 15.9%" 这类结论只对理想化边界成立。

设计（只换一个旋钮）
--------------------
- **自由滑移档**直接复用 v1.11 的 nz=96 缓存：同协议 40T 瞬态 + 10T 窗，
  本算例只记录到 70T，前 3 个记录窗（40–50/50–60/60–70T）应与其逐位相同，
  脚本里做硬核对（差 >1e-9 相对就报错，不静默）。
- **无滑移档**同几何 ny=80、top_bottom=no_slip：壁面两行置固体 + 半格反弹，
  壁面在 y=0.5 / 79.5，有效高度 79 lu；自由滑移的对称面在 y=0 / 79，同为 79 lu
  ⇒ 两档阻塞比一致，不需要额外的"补高"算例。贴壁圆柱距离仍差 0.5 lu（0.6%），
  这一点在结论里注明，不当成零。
- 记录 40T+30T（3 个 10T 窗）；每 2.5T 采一次 y 向速度剖面（前站 x=30–60、
  后站 x=150–200，对 z 与 x 取均值），用位移厚度 δ* 与动量厚度 θ 量化边界层
  对阻塞比的抬升 β_eff = β + 2δ*/H。

判据
----
逐量比较两档：gap 对两档合并标准误之比 ≥2 判"壁面条件主导"，<1 判"可忽略"，
中间判"边缘"。同时给 3D 自检：无滑移档的 uz_rel 必须远高于机器零（v1.9 的
trip=0 档为 1e-16），否则"三维"无从谈起。

用法：
    python scripts/21_v112_wall.py                # 跑无滑移档 + 汇总
    python scripts/21_v112_wall.py --cases noslip # 只跑无滑移档
    python scripts/21_v112_wall.py --cases free   # 自由滑移档缺失时补跑
    python scripts/21_v112_wall.py --resummarize  # 只重汇总+出图
    python scripts/21_v112_wall.py --smoke        # 0.5T 自检 + 判据自检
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

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "v112_cache"

RE = 250.0
D = v17.GEO["d"]                        # 16.0
NZ = 96                                 # Lz = 6D，与 v1.6/v1.7/v1.11 主批一致
NY = v17.NY20                           # 80
T_TRANS, T_REC = 40.0, 30.0             # 3 个 10T 窗
FIRST_REC_INDEX = int(T_TRANS // v17.WINDOW_T)   # = 4
N_LATE = 3
X_PRE = (30, 60)                        # 圆柱前（cx_c=80）的剖面站
X_POST = (150, 200)                     # 远尾流站
WALL_KEYS = ("cl_rms", "cd_mean", "st", "uz_rel_mean")
CROSSCHECK_ATOL = 1e-9
EPS_3D = 1e-3                           # uz_rel 高于此值才算真三维（机器零 ~1e-16）

ARMS = {
    "free": {"top_bottom": "free_slip", "label": "自由滑移"},
    "noslip": {"top_bottom": "no_slip", "label": "无滑移"},
}


def cache_path(arm: str) -> Path:
    return CACHE / f"v112_3d_re250_nz{NZ}_t{int(T_TRANS + T_REC)}_{arm}.json"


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


# ---------------------------------------------------------------- 纯函数：剖面
def band_profile(ux, xs0: int, xs1: int) -> np.ndarray:
    """(nz,ny,nx) 速度场 → (ny,) 剖面：对 z 与 x∈[xs0,xs1) 取均值。

    只做均值，不留临时的 (nz,nx) 中间量以外的东西；调用方负责释放全场。
    """
    arr = np.asarray(ux)
    if arr.ndim != 3:
        raise ValueError(f"需要 (nz,ny,nx)，得到 {arr.shape}")
    if not (0 <= xs0 < xs1 <= arr.shape[2]):
        raise ValueError(f"x 站 {xs0}:{xs1} 超出 nx={arr.shape[2]}")
    return np.asarray(arr[:, :, xs0:xs1].mean(axis=(0, 2)), dtype=float)


def boundary_layer(prof, u_core: float, y_half: int | None = None) -> dict:
    """下半壁边界层积分量（格子单位）：δ99、δ*、θ、形状因子。

    只积分到 ``y_half``（默认半高），否则上壁那层会被一起加进来——上下壁
    各有一层，合起来算会把 δ* 直接翻倍成假数。
    """
    p = np.asarray(prof, dtype=float)
    n = p.size if y_half is None else int(y_half)
    if n < 2 or n > p.size:
        raise ValueError(f"y_half={n} 不合法（剖面长度 {p.size}）")
    p = p[:n]
    nan = {"delta99": float("nan"), "delta_star": float("nan"),
           "theta": float("nan"), "shape_H": float("nan")}
    if not np.isfinite(p).all() or not np.isfinite(u_core) or u_core <= 0:
        return nan
    u = np.clip(p / u_core, 0.0, 1.0)
    above = np.nonzero(u >= 0.99)[0]
    d99 = float(above[0]) if above.size else float(n - 1)
    w = 1.0 - u
    dstar = float(w.sum())
    th = float((u * w).sum())
    return {"delta99": d99, "delta_star": dstar, "theta": th,
            "shape_H": float(dstar / th) if th > 0 else float("nan")}


def delta_star_from_core(u_core_over_uin: float, height: float) -> float:
    """由核心加速比反推单侧位移厚度（质量守恒口径）。

    v1.12 实测：前站剖面的**最大值在 y≈7**（近壁加速绕过上游滞止区），中心线
    反而低 11%；此时 `∫(1−u/u_core)dy` 会把"中心线减速"一并算作壁面位移，给出
    δ*=4.9 lu，而由 u_core/u_in=1.069 反推只有 2.3 lu。两个口径都报，不用一个
    冒充另一个：前者是"相对峰值的剖面亏缺"，后者是"质量守恒允许的位移"。
    """
    if not np.isfinite(u_core_over_uin) or u_core_over_uin <= 0:
        return float("nan")
    return 0.5 * float(height) * (1.0 - 1.0 / float(u_core_over_uin))


def blockage_boost(delta_star: float, height: float) -> float:
    """位移厚度把几何阻塞比抬多少：上下壁各吐一层，β_eff = β + 2δ*/H。"""
    if not np.isfinite(delta_star) or height <= 0:
        return float("nan")
    return 2.0 * float(delta_star) / float(height)


# ---------------------------------------------------------------- 纯函数：判据
def matched_windows(row: dict, n: int = N_LATE,
                    first: int = FIRST_REC_INDEX) -> list[dict]:
    """取两档**同一时段的记录窗**（40–70T）。跨档比读数必须对齐时间，
    否则"末 3 窗"在 100T 档和 70T 档指的是两个不同时段。"""
    ws = [w for w in row.get("windows", []) if w.get("index", -1) >= first]
    return ws[:n]


def arm_stats(row: dict, keys=WALL_KEYS) -> dict:
    ws = matched_windows(row)
    out = {}
    for k in keys:
        v = np.array([w.get(k, float("nan")) for w in ws], dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            out[k] = {"mean": float("nan"), "sd": float("nan"), "n": 0}
        elif v.size == 1:
            out[k] = {"mean": float(v[0]), "sd": float("nan"), "n": 1}
        else:
            out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                      "n": int(v.size)}
    return out


def wall_verdict(free: dict, no: dict, noise_mult: float = 2.0) -> dict:
    """逐量比较壁面条件；只看 cl_rms 与 st 定总标签（Cd 受壁面摩擦影响属物理
    必然，不参与"三维结论是否稳健"的判断，但照样列出读数）。"""
    per = {}
    for k in WALL_KEYS:
        a, b = free.get(k, {}), no.get(k, {})
        am, bm = a.get("mean", float("nan")), b.get("mean", float("nan"))
        if not (np.isfinite(am) and np.isfinite(bm)):
            per[k] = {"label": "nan", "gap_rel": float("nan"),
                      "over_noise": float("nan")}
            continue
        gap = abs(bm - am)
        sa, sb = a.get("sd", float("nan")), b.get("sd", float("nan"))
        na, nb = max(a.get("n", 0), 1), max(b.get("n", 0), 1)
        if np.isfinite(sa) and np.isfinite(sb):
            se = float(np.sqrt(sa ** 2 / na + sb ** 2 / nb))
        else:
            se = float("nan")
        ratio = gap / se if (se and np.isfinite(se) and se > 0) else float("inf")
        rel = gap / abs(am) if am != 0 else float("inf")
        label = ("condition_dominant" if ratio >= noise_mult else
                 "negligible" if ratio < 1.0 else "marginal")
        per[k] = {"free": am, "no_slip": bm, "gap": gap, "gap_rel": rel,
                  "se": se, "over_noise": ratio, "label": label}
    key_labels = [per[k]["label"] for k in ("cl_rms", "st") if k in per]
    if not key_labels or any(l == "nan" for l in key_labels):
        overall = "incomplete"
    elif all(l == "negligible" for l in key_labels):
        overall = "wall_condition_negligible"
    elif any(l == "condition_dominant" for l in key_labels):
        overall = "wall_condition_dominant"
    else:
        overall = "wall_condition_marginal"
    return {"per_key": per, "label": overall,
            "definition": "gap/合并标准误；≥2 显著、<1 忽略"}


def still_three_dimensional(row: dict, floor: float = EPS_3D) -> dict:
    """无滑移壁是否仍保留展向运动；同时给出相对自由滑移档的强弱比。"""
    ws = matched_windows(row)
    vals = [w.get("uz_rel_mean", float("nan")) for w in ws]
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return {"ok": False, "uz_rel_max": float("nan"), "why": "无有效窗"}
    mx = float(max(vals))
    return {"ok": mx > floor, "uz_rel_max": mx,
            "why": "" if mx > floor else f"uz_rel≤{floor:g}，与机器零同级"}


# ---------------------------------------------------------------- 跑一档
def run_arm(arm: str) -> dict:
    cfg = ARMS[arm]
    v111.wait_for_commit(need_mb=1200.0)
    print(f"[{arm}] 开跑 {cfg['label']}：nz={NZ}, ny={NY}, "
          f"{T_TRANS}T+{T_REC}T ...", flush=True)
    rec = {"t": [], "pre": [], "post": [], "u_core": []}

    def probe(t_over_T, sim):
        rho, ux, uy, uz = v17.readonly_retry(sim.macros, label="probe")
        pre = band_profile(ux, *X_PRE)
        rec["t"].append(float(t_over_T))
        rec["pre"].append(pre)
        rec["post"].append(band_profile(ux, *X_POST))
        rec["u_core"].append(float(pre.max()))
        return None

    row = v17.run_3d_windowed(RE, nz=NZ, ny=NY, t_trans=T_TRANS, t_rec=T_REC,
                              tag=f"v112_{arm}",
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
    pre_m, post_m = pre[m].mean(axis=0), post[m].mean(axis=0)
    u_core = float(uc[m].mean())
    bl_pre = boundary_layer(pre_m, u_core, y_half=NY // 2)
    bl_post = boundary_layer(post_m, u_core, y_half=NY // 2)
    beta = D / NY
    ratio = u_core / 0.1
    ds_flux = delta_star_from_core(ratio, NY)
    row["wall"] = {
        "x_pre": list(X_PRE), "x_post": list(X_POST),
        "n_samples": int(m.sum()),
        "u_core_over_uin": u_core / 0.1,
        "profile_pre": [float(v) for v in pre_m],
        "profile_post": [float(v) for v in post_m],
        "bl_pre": bl_pre, "bl_post": bl_post,
        "beta_geom": beta,
        "delta_star_flux": ds_flux,
        # 两个口径都留：剖面积分（相对峰值）与质量守恒反推。判读只能用括号，
        # 不能挑一个当"真值"——它们差 2 倍，正说明前站剖面被圆柱上游影响污染。
        "beta_eff_profile": beta + blockage_boost(bl_pre["delta_star"], NY),
        "beta_eff_flux": beta + blockage_boost(ds_flux, NY),
        "h_eff": float(NY),
        "note": "壁面在 y=0.5/79.5（半格），自由滑移对称面在 y=0/79；H 同为 79 lu，"
                "但贴壁圆柱距离差 0.5 lu（0.6%），非零",
    }
    _save(cache_path(arm), row)
    print(f"[{arm}] done steps={row['steps']} windows={len(row['windows'])} "
          f"wall={row['wall_min']:.1f} min  u_core/u_in={u_core / 0.1:.3f} "
          f"d*={bl_pre['delta_star']:.2f} lu", flush=True)
    return row


def load_free_arm() -> dict | None:
    """自由滑移档：优先用本次缓存，其次复用 v1.11 的 nz=96 长跑缓存（同协议）。"""
    row = _load(cache_path("free"))
    if row is not None:
        return row
    ref = _load(v111.cache_path(NZ))
    if ref is None:
        return None
    ref = dict(ref)
    ref["arm"] = "free"
    ref["top_bottom"] = "free_slip"
    ref["lz_over_d"] = NZ / D
    ref["reused_from"] = str(v111.cache_path(NZ).relative_to(ROOT))
    ref["wall"] = {"beta_geom": D / NY, "beta_eff": D / NY,
                   "note": "自由滑移：壁面无边界层，δ*≡0（对称面在 y=0/79）"}
    return ref


def first_window_crosscheck(free: dict, ref: dict | None) -> dict:
    """同协议复算的前几个记录窗必须与历史缓存逐位一致（相对差 ≤1e-9）。"""
    if ref is None:
        return {"ok": None, "why": "无对照缓存"}
    out = {}
    ok = True
    for w, o in zip(matched_windows(free), matched_windows(ref)):
        for k in ("cl_rms", "cd_mean", "st"):
            a, b = w.get(k), o.get(k)
            if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
                continue
            rel = abs(a - b) / max(abs(b), 1e-12)
            out[f"w{w['index']}_{k}"] = rel
            if rel > CROSSCHECK_ATOL:
                ok = False
    return {"ok": ok, "max_rel": max(out.values()) if out else None,
            "detail": out,
            "why": "" if ok else "同协议复算与历史缓存不一致，读数不可跨档比"}


def check_window_bounds(row: dict, first: int = FIRST_REC_INDEX,
                        n: int = N_LATE) -> dict:
    """复用缓存时的协议核对：记录窗必须正好落在 40–50/50–60/60–70T。

    复用档与现场档**不能**做"逐位复算"核对（没有第二个实现可比），能核对的
    只有窗边界——若窗位置不一致，两档比读数就是跨时段比，直接失效。
    """
    want = [(float(first + i) * v17.WINDOW_T, float(first + i + 1) * v17.WINDOW_T)
            for i in range(n)]
    got = [(w.get("t_start"), w.get("t_end")) for w in matched_windows(row, n, first)]
    # 步数取整让 40.0 落成 39.99954：容差取 1e-2 T（≈8 步），只抓错位、不抓取整。
    tol = 1e-2
    ok = len(got) == n and all(abs(a - b) <= tol and abs(c - d) <= tol
                               for (a, c), (b, d) in zip(got, want))
    return {"ok": ok, "expected": want, "got": got,
            "why": "" if ok else "窗边界与 40–70T 协议不符，读数不可比"}


# ---------------------------------------------------------------- 汇总
def summarize() -> dict:
    free = load_free_arm()
    no = _load(cache_path("noslip"))
    if free is None or no is None:
        missing = [k for k, v in (("free", free), ("noslip", no)) if v is None]
        print(f"缺档：{missing}（先跑 --cases 再汇总）", flush=True)
        return {"label": "incomplete", "missing": missing}

    if free.get("reused_from"):
        chk = check_window_bounds(free)
        chk["source"] = "reused"
        chk["path"] = free["reused_from"]
    else:
        chk = first_window_crosscheck(free, _load(v111.cache_path(NZ)))
        chk["source"] = "fresh"
    fs, ns = arm_stats(free), arm_stats(no)
    verdict = wall_verdict(fs, ns)
    d3_free, d3_no = still_three_dimensional(free), still_three_dimensional(no)
    wf, wn = free.get("wall", {}), no.get("wall", {})
    summary = {
        "re": RE, "nz": NZ, "ny": NY, "lz_over_d": NZ / D,
        "t_span": [T_TRANS, T_TRANS + T_REC],
        "arms": {"free": {"stats": fs, "wall": wf, "three_d": d3_free},
                 "noslip": {"stats": ns, "wall": wn, "three_d": d3_no}},
        "verdict": verdict, "crosscheck": chk,
        "blockage": {
            "beta_geom": wn.get("beta_geom", D / NY),
            "delta_star_profile": wn.get("bl_pre", {}).get("delta_star"),
            # 派生量在汇总时**重算**，不依赖缓存字段——旧缓存没有这两个键，
            # 靠缓存会拿到 None（v1.12 首轮 --resummarize 就这么崩过一次）。
            "delta_star_flux": delta_star_from_core(
                wn.get("u_core_over_uin", float("nan")), NY),
            "beta_eff_profile": wn.get(
                "beta_eff_profile",
                (D / NY) + blockage_boost(
                    wn.get("bl_pre", {}).get("delta_star", float("nan")), NY)),
            "beta_eff_flux": (D / NY) + blockage_boost(
                delta_star_from_core(
                    wn.get("u_core_over_uin", float("nan")), NY), NY),
            "u_core_over_uin": wn.get("u_core_over_uin"),
            "note": "两口径差 2 倍：前站剖面最大值在 y≈7（上游滞止区让中心线掉 11%），"
                    "剖面积分的 δ* 含这部分；质量守恒反推的 δ* 才是可比的阻塞增量。",
        },
        "label": verdict["label"],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "v112_wall.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1,
                              default=v17._q), encoding="utf-8")
    print_table(summary)
    print(f"summary -> {out.relative_to(ROOT)}", flush=True)
    make_figure(summary, no)
    return summary


def print_table(s: dict) -> None:
    print(f"\n== v1.12 壁面条件消融 Re={s['re']:.0f} Lz={s['lz_over_d']:.0f}D "
          f"{s['t_span'][0]:.0f}-{s['t_span'][1]:.0f}T ==", flush=True)
    print(f"{'量':<14}{'自由滑移':>12}{'无滑移':>12}{'Δ%':>9}{'Δ/SE':>8}  判读")
    for k, v in s["verdict"]["per_key"].items():
        if "free" not in v:
            continue
        print(f"{k:<14}{v['free']:>12.5f}{v['no_slip']:>12.5f}"
              f"{100 * v['gap_rel']:>8.2f}%{v['over_noise']:>8.2f}  {v['label']}",
              flush=True)
    b = s["blockage"]
    print(f"\nδ*(剖面积分)={b['delta_star_profile']:.2f} lu / δ*(质量守恒)="
          f"{b['delta_star_flux']:.2f} lu  β_geom={b['beta_geom']:.4f} → "
          f"β_eff={b['beta_eff_profile']:.4f}（剖面口径）/"
          f"{b['beta_eff_flux']:.4f}（通量口径）  u_core/u_in={b['u_core_over_uin']:.3f}",
          flush=True)
    print(f"三维自检：free uz_rel={s['arms']['free']['three_d']['uz_rel_max']:.3e} "
          f"noslip uz_rel={s['arms']['noslip']['three_d']['uz_rel_max']:.3e}",
          flush=True)
    print(f"判据 = {s['label']}（{s['verdict']['definition']}）", flush=True)
    ck = s["crosscheck"]
    if ck.get("ok") is not None:
        print(f"同协议硬核对：ok={ck['ok']} max_rel={ck.get('max_rel')}", flush=True)


def make_figure(s: dict, no: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = no.get("wall", {})
    prof_pre = w.get("profile_pre")
    if not prof_pre:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    ax = axes[0]
    y = np.arange(len(prof_pre))
    ax.plot(prof_pre, y, "-", color="#c0392b", lw=1.6,
            label=f"no-slip, x/D={X_PRE[0] / D:.0f}-{X_PRE[1] / D:.0f}")
    ax.plot(w.get("profile_post", []), y, "-", color="#2980b9", lw=1.2,
            label=f"no-slip, x/D={X_POST[0] / D:.0f}-{X_POST[1] / D:.0f}")
    ax.axvline(0.1, color="k", ls=":", lw=1.0, label="u_in")
    ax.set_xlabel("ux (lu)")
    ax.set_ylabel("y (lu)")
    ax.set_title("wall-normal profile (free-slip: plug, no BL)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    colors = {"free": "#2980b9", "noslip": "#c0392b"}
    # 窗序列画无滑移档，自由滑移只给均值参照线（它来自 v1.11 的 90T 长跑，
    # 窗数不同，逐窗叠画会让人误以为两档采样密度一致）。
    ws = matched_windows(no)
    t = [(x["t_start"] + x["t_end"]) / 2 for x in ws]
    ax.plot(t, [x["cl_rms"] for x in ws], "o-", color=colors["noslip"], ms=4,
            lw=1.4, label="no-slip")
    f_cl = s["arms"]["free"]["stats"]["cl_rms"]["mean"]
    ax.axhline(f_cl, color=colors["free"], ls="--", lw=1.2, label="free-slip mean")
    ax.set_xlabel("t / T")
    ax.set_ylabel("Cl_rms")
    ax.set_title("Cl_rms windows (Re=250)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "v112_wall.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {out.relative_to(ROOT)}", flush=True)


def smoke() -> None:
    import time as _t

    print("smoke: Re=250 nz=64 ny=80 0.5T（不用于物理读数）...", flush=True)
    t0 = _t.perf_counter()
    rec = {"t": [], "pre": []}

    def probe(t_over_T, sim):
        rho, ux, uy, uz = sim.macros()
        rec["t"].append(float(t_over_T))
        rec["pre"].append(band_profile(ux, *X_PRE))

    row = v17.run_3d_windowed(RE, nz=64, ny=NY, t_trans=0.2, t_rec=0.3,
                              tag="v112_smoke",
                              case_extra={"top_bottom": "no_slip"}, probe=probe)
    prof = np.asarray(rec["pre"], float).mean(axis=0)
    bl = boundary_layer(prof, float(prof.max()), y_half=NY // 2)
    print(f"  steps={row['steps']} windows={len(row['windows'])} "
          f"finite={row['finite']} uz_rel={row['windows'][-1]['uz_rel_mean']:.3e} "
          f"d*={bl['delta_star']:.2f} {_t.perf_counter() - t0:.1f}s", flush=True)

    # 判据自检
    def fake(mean, sd):
        return {"cl_rms": {"mean": mean, "sd": sd, "n": 3},
                "st": {"mean": 0.22, "sd": 0.002, "n": 3},
                "cd_mean": {"mean": 1.6, "sd": 0.02, "n": 3},
                "uz_rel_mean": {"mean": 0.05, "sd": 0.01, "n": 3}}
    print("  verdict(clear):", wall_verdict(fake(0.56, 0.005), fake(0.40, 0.005))["label"],
          flush=True)
    print("  verdict(noisy):", wall_verdict(fake(0.56, 0.03), fake(0.55, 0.03))["label"],
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cases", default="", help="free / noslip，逗号分隔")
    ap.add_argument("--resummarize", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return

    if not args.resummarize:
        todo = ([x.strip() for x in args.cases.split(",") if x.strip()]
                if args.cases else ["noslip"])
        for arm in todo:
            if arm not in ARMS:
                raise SystemExit(f"未知档 {arm}（可选 {list(ARMS)}）")
            if arm == "free" and load_free_arm() is not None:
                print("[free] 已有缓存（或可复用 v1.11），跳过", flush=True)
                continue
            if arm == "noslip" and _load(cache_path("noslip")) is not None:
                print("[noslip] 已有缓存，跳过", flush=True)
                continue
            run_arm(arm)
    summarize()


if __name__ == "__main__":
    main()
