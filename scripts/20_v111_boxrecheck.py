"""20 v1.11 盒长复核：把"单窗对比"换成"窗集合"，先量噪声再判差异。

**要回答的问题**：v1.10 判据 `mixed_or_unresolved` 建立在**每档一个 10T 窗**
上——4D 0.5425 / 6D 0.5610 / 8D 0.4494。8D 低 20–25% 被写成"盒长非单调"，
但 6D 自己在 v1.7 的五个窗里 Cl_rms 就从 0.4664 走到 0.6250（±30%）。
单窗读数能不能支撑 20% 的跨盒长差异，v1.10 没查。

本脚本做两件事：

1. **窗集合**：6D(nz=96) 与 8D(nz=128) 各跑 40T 瞬态 + 50T 记录，
   切 9 个 10T 窗，得到每档自己的均值/标准差/极差。
2. **噪声感知判据**（先登记阈值，再看结果）：
   - `gap = |mean_8D − mean_6D| / mean_6D`
   - `noise = max(CV_8D, CV_6D)`，CV = 窗间标准差 / 窗均值
   - `gap ≤ noise` ⇒ `single_window_unresolved`（差异小于窗间噪声）
   - `gap ≥ 2·noise` 且 8D 更低 ⇒ `box_effect_holds`
   - 其余 ⇒ `weak_or_inconclusive`

**硬核对（不通过就 raise，不静默出数）**：两档的第 1 个记录窗（40–50T）
必须与 v1.10 的对应单窗读数逐位一致（同协议、同种子、同窗边界）。
这是"窗化采样器无副作用"的实证，也是 v1.10 数值可复现的凭证。

用法：
    python scripts/20_v111_boxrecheck.py                # 跑缺档（8D→6D 顺序）+ 汇总
    python scripts/20_v111_boxrecheck.py --cases 128    # 只跑 8D（先跑关键档）
    python scripts/20_v111_boxrecheck.py --resummarize  # 只重汇总+出图
    python scripts/20_v111_boxrecheck.py --smoke        # 0.6T 自检 + 判据合成自检

**内存**：nz=128 要两个 475 MiB 场数组（约 1.1 GB 提交额度）。若机器提交额度
不够（本机 15.8 GB + 固定 8 GB 页面文件，被其它进程挤到 0.7 GB），设
``LBM_MMAP_DIR=<临时目录>`` 改用文件映射后端：场数组不占提交额度，实测
6.8 步/秒（匿名内存约 9.4 步/秒，慢 1.3×），数值逐位相同（单测核对）。
``wait_for_commit`` 会在开跑前按后端核对额度，不足就等/raise，不硬跑。

协议：nx=320, ny=80, D=16, β=20%, Re=250, u_in=0.1, sponge=32, dz=1 lu,
t_trans=40T, t_rec=50T, 窗宽 10T（与 v1.6/v1.7/v1.10 逐项一致）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

_SPEC = importlib.util.spec_from_file_location(
    "v17_window", ROOT / "scripts" / "15_v17_window.py")
v17 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(v17)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "v111_cache"

RE = 250.0
D = v17.GEO["d"]                       # 16.0
NZ_4D, NZ_6D, NZ_8D = 64, 96, 128
NZ_LABEL = {64: "4D", 96: "6D", 128: "8D"}
T_TRANS, T_REC = 40.0, 50.0            # 9 个 10T 窗
FIRST_REC_INDEX = int(T_TRANS // v17.WINDOW_T)   # = 4，第一个记录窗
N_LATE = 3                             # 末 3 窗（70–100T 口径的短版）

# v1.10 单窗读数（作为硬核对基准与"单点是否代表集合"的参照）
V110_REF = {
    64: {"cl_rms": 0.5425130805446855, "cd_mean": 1.5857749073069989,
         "st": 0.22322503647751507},
    96: {"cl_rms": 0.5609841561478397, "cd_mean": 1.5931172429273646,
         "st": 0.22504753830718502},
    128: {"cl_rms": 0.4494331835105078, "cd_mean": 1.5586494364233605,
          "st": 0.2220393758287141},
}
V110_4D_CL = 0.5425130805446855        # v1.10 的 4D 单窗（v1.13 起有窗集合）
CROSSCHECK_ATOL = 1e-9                 # 相对差；同协议应到 1e-12 量级


def cache_path(nz: int) -> Path:
    return CACHE / f"v111_3d_re250_nz{nz}_t{int(T_TRANS + T_REC)}.json"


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


# ---------------------------------------------------------------- 纯函数
def avail_commit_mb() -> float:
    """系统可用提交额度（MB）。nz=128 需要两个 475 MiB 场数组 + 诊断缓冲。

    v1.11 首跑在 `np.empty_like(f)` 与出口的 1.48 MiB 临时量上各崩过一次：
    机器 15.8 GB 物理 + 固定 8 GB 页面文件，提交额度被其它进程挤到 <500 MB。
    这不是代码问题，但长跑前必须先等到额度够，否则 2 h 白跑。
    """
    import ctypes

    class _MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    m = _MS()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return float(m.ullAvailPageFile) / 2 ** 20


def wait_for_commit(need_mb: float, timeout_s: float = 1800.0,
                    poll_s: float = 30.0) -> float:
    """等到可用提交额度 ≥ need_mb；超时则 raise（不带着风险硬跑）。"""
    import time as _t
    t0 = _t.perf_counter()
    while True:
        got = avail_commit_mb()
        if got >= need_mb:
            if t0:
                print(f"  commit ok: {got:.0f} MB >= {need_mb:.0f} MB", flush=True)
            return got
        if _t.perf_counter() - t0 > timeout_s:
            raise MemoryError(
                f"可用提交额度只有 {got:.0f} MB（需要 {need_mb:.0f} MB），"
                f"等待 {timeout_s:.0f}s 仍未恢复；请关闭占用内存的程序后重跑")
        print(f"  commit {got:.0f} MB < {need_mb:.0f} MB，等 {poll_s:.0f}s ...",
              flush=True)
        _t.sleep(poll_s)


def record_windows(row: dict) -> list[dict]:
    """取第一个记录窗及其后的窗（t_start ≥ 40T）。"""
    return [w for w in row["windows"] if int(w["index"]) >= FIRST_REC_INDEX]


def ensemble_stats(windows: list[dict], key: str) -> dict:
    """窗集合的均值/标准差/极差；缺值跳过，全缺返回 n=0（不造数）。"""
    vals = np.array([w.get(key) for w in windows], dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None,
                "cv_pct": None, "range_pct": None}
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1)) if vals.size > 1 else float("nan")
    return {"n": int(vals.size), "mean": mean, "sd": sd,
            "min": float(vals.min()), "max": float(vals.max()),
            "cv_pct": (100.0 * sd / abs(mean)
                       if vals.size > 1 and abs(mean) > 0 else None),
            "range_pct": (100.0 * (vals.max() - vals.min()) / abs(mean)
                          if abs(mean) > 0 else None)}


def first_window_crosscheck(row: dict, ref: dict) -> dict:
    """第 1 个记录窗必须与 v1.10 单窗读数一致（同协议、同种子、同边界）。"""
    w = record_windows(row)[0]
    out = {}
    for k in ("cl_rms", "cd_mean", "st"):
        a, b = float(w[k]), float(ref[k])
        rel = abs(a - b) / abs(b) if abs(b) > 0 else abs(a - b)
        out[k] = {"v111_first_window": a, "v110_single": b,
                  "rel_diff": rel, "identical": bool(rel <= CROSSCHECK_ATOL)}
    out["ok"] = bool(all(v["identical"] for v in out.values()
                         if isinstance(v, dict)))
    return out


def noise_aware_verdict(arm8: dict, arm6: dict) -> dict:
    """噪声感知判据：先量窗间噪声，再判跨盒长差异。

    `gap` 与 `noise` 同量纲（百分比）。阈值预登记在此，不因结果调整。
    """
    e8 = ensemble_stats(record_windows(arm8), "cl_rms")
    e6 = ensemble_stats(record_windows(arm6), "cl_rms")
    if not e8["n"] or not e6["n"] or e8["cv_pct"] is None \
            or e6["cv_pct"] is None:
        return {"label": "incomplete", "e8": e8, "e6": e6,
                "thresholds": {"noise": "max(CV_8D, CV_6D)",
                               "rule": "gap<=noise -> unresolved; "
                                       "gap>=2*noise -> holds"}}
    gap = 100.0 * abs(e8["mean"] / e6["mean"] - 1.0)
    noise = max(e8["cv_pct"], e6["cv_pct"])
    if gap <= noise:
        label = "single_window_unresolved"
    elif gap >= 2.0 * noise and e8["mean"] < e6["mean"]:
        label = "box_effect_holds"
    else:
        label = "weak_or_inconclusive"
    # v1.10 的单点是否落在本档集合的 [min, max] 内
    inside = {
        "8D": bool(e8["min"] <= V110_REF[NZ_8D]["cl_rms"] <= e8["max"]),
        "6D": bool(e6["min"] <= V110_REF[NZ_6D]["cl_rms"] <= e6["max"]),
    }
    return {"label": label, "e8": e8, "e6": e6, "gap_pct": float(gap),
            "noise_pct": float(noise), "gap_over_noise": float(gap / noise),
            "single_point_inside_ensemble": inside,
            "v110_4d_single": V110_4D_CL,
            "thresholds": {"noise": "max(CV_8D, CV_6D)",
                           "unresolved": "gap <= noise",
                           "holds": "gap >= 2*noise and mean_8D < mean_6D"}}


def pair_gap(ea: dict, eb: dict) -> dict:
    """两档窗集合的配对差（v1.13）：绝对差、相对差、合并标准误、t、噪声比。

    `label` 沿用 v1.11 预登记口径（gap/CV：>2 separated、≤1 unresolved、其间
    marginal），**不因结果改阈值**；`t` 只作独立复核，不参与判据。
    `gap_pct` 以 b 为分母；`gap_pct_a` 以 a 为分母（v1.11 的 verdict 用的是
    后者，两个口径差 0.3pp 量级，都留可避免对读时误以为改了口径）。
    """
    if not ea.get("n") or not eb.get("n"):
        return {"ok": False, "why": "缺档"}
    gap = abs(ea["mean"] - eb["mean"])
    se = float("nan")
    if np.isfinite(ea.get("sd", float("nan"))) and np.isfinite(eb.get("sd", float("nan"))):
        se = float(np.sqrt(ea["sd"] ** 2 / ea["n"] + eb["sd"] ** 2 / eb["n"]))
    noise = max(v for v in (ea.get("cv_pct"), eb.get("cv_pct"),
                            float("-inf")) if v is not None)
    if not np.isfinite(noise) or noise <= 0:
        return {"ok": False, "why": "无噪声标尺"}
    rel = 100.0 * gap / abs(eb["mean"])
    rel_a = 100.0 * gap / abs(ea["mean"])
    ratio = rel / noise
    return {"ok": True, "mean_a": ea["mean"], "mean_b": eb["mean"], "gap": gap,
            "gap_pct": rel, "gap_pct_a": rel_a, "se": se,
            "t": (gap / se if np.isfinite(se) and se > 0 else float("nan")),
            "noise_pct": noise, "gap_over_noise": ratio,
            "label": ("unresolved" if ratio <= 1.0 else
                      "separated" if ratio >= 2.0 else "marginal")}


def pairwise_pairs(ens: dict) -> dict:
    """三档两两配对（只有同时存在才给）。4D↔8D 是 v1.10 的"纯盒长对"。"""
    order = [("4D", "6D"), ("4D", "8D"), ("6D", "8D")]
    out = {}
    for a, b in order:
        if a in ens and b in ens and "cl_rms" in ens[a] and "cl_rms" in ens[b]:
            out[f"{a}<->{b}"] = pair_gap(ens[a]["cl_rms"], ens[b]["cl_rms"])
    return out


def pairs_overall_label(pairs: dict) -> str:
    """三档配对的联合标签（v1.13）：只有当**全部**配对都 unresolved 才说"盒长
    在 4D–8D 之间读不出来"。任一 separated 就说明盒长有可判效应，不能一口否掉。
    """
    labels = [p["label"] for p in pairs.values() if p.get("ok")]
    if not labels:
        return "incomplete"
    if all(l == "unresolved" for l in labels):
        return "all_pairs_unresolved"
    if any(l == "separated" for l in labels):
        return "separated_exists"
    return "marginal_exists"


def late_stats(row: dict, n_late: int = N_LATE) -> dict:
    """末 N 窗的力/谱读数（与 v1.9 的 late 口径对齐，但窗更短）。"""
    ws = record_windows(row)[-n_late:]
    keys = ("cl_rms", "cd_mean", "st", "uz_rel_mean", "band_A_frac",
            "lambda_centroid_over_d", "Lc_over_d")
    out = {}
    for k in keys:
        vals = np.array([w.get(k) for w in ws], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(vals.mean()) if vals.size else None
    out["n_windows"] = len(ws)
    out["t_span"] = [ws[0]["t_start"], ws[-1]["t_end"]] if ws else None
    return out


def summarize() -> dict:
    arms = {}
    for nz in (NZ_8D, NZ_6D, NZ_4D):
        r = _load(cache_path(nz))
        if r is None:
            print(f"[skip] missing {cache_path(nz).name}", flush=True)
            continue
        assert abs(float(r["re"]) - RE) < 1e-9, f"nz={nz} Re 不一致"
        assert int(r["nz"]) == nz, f"nz={nz} 缓存 nz 字段不一致"
        assert int(r["ny"]) == v17.NY20, f"nz={nz} ny 不一致"
        assert len(record_windows(r)) >= 2, f"nz={nz} 记录窗不足 2 个"
        arms[nz] = r

    checks = {NZ_LABEL[nz]: first_window_crosscheck(r, V110_REF[nz])
              for nz, r in arms.items()}
    bad = [k for k, v in checks.items() if not v["ok"]]
    if bad:
        raise AssertionError(
            f"首窗复核未通过: {bad} -> {json.dumps({k: checks[k] for k in bad}, ensure_ascii=False)}")

    if NZ_8D in arms and NZ_6D in arms:
        verdict = noise_aware_verdict(arms[NZ_8D], arms[NZ_6D])
    else:
        verdict = {"label": "incomplete",
                   "have": [NZ_LABEL[nz] for nz in arms]}

    summary = {
        "protocol": {"re": RE, "geo": v17.GEO, "ny": v17.NY20,
                     "nz_list": [NZ_4D, NZ_6D, NZ_8D],
                     "t_trans": T_TRANS, "t_rec": T_REC,
                     "window_t": v17.WINDOW_T,
                     "first_rec_index": FIRST_REC_INDEX,
                     "note": "各档 90T/9 窗；v1.10 单窗作为首窗硬核对"},
        "ensembles": {NZ_LABEL[nz]: {
            k: ensemble_stats(record_windows(r), k)
            for k in ("cl_rms", "cd_mean", "st", "uz_rel_mean",
                      "band_A_frac", "lambda_centroid_over_d", "Lc_over_d")}
            for nz, r in arms.items()},
        "windows": {NZ_LABEL[nz]: record_windows(r) for nz, r in arms.items()},
        "late": {NZ_LABEL[nz]: late_stats(r) for nz, r in arms.items()},
        "crosscheck": checks,
        "verdict": verdict,
        "wall_min": {NZ_LABEL[nz]: r.get("wall_min") for nz, r in arms.items()},
    }
    # v1.13：三档两两配对（4D↔8D 是 v1.10 的"纯盒长对"）
    summary["pairs"] = pairwise_pairs(summary["ensembles"])
    summary["pairs_label"] = pairs_overall_label(summary["pairs"])
    out = RESULTS / "v111_boxrecheck.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1,
                              default=v17._q), encoding="utf-8")
    print(f"summary -> {out.relative_to(ROOT)}", flush=True)
    for nz in (NZ_4D, NZ_6D, NZ_8D):
        if nz not in arms:
            continue
        e = summary["ensembles"][NZ_LABEL[nz]]["cl_rms"]
        print(f"  [{NZ_LABEL[nz]}] Cl_rms 窗集合: n={e['n']} mean={e['mean']:.4f} "
              f"sd={e['sd']:.4f} CV={e['cv_pct']:.1f}% "
              f"range=[{e['min']:.4f},{e['max']:.4f}] ({e['range_pct']:.1f}%)",
              flush=True)
    print("verdict:", json.dumps({k: verdict[k] for k in verdict
                                  if k not in ("e8", "e6")},
                                 ensure_ascii=False), flush=True)
    for name, pr in summary["pairs"].items():
        if not pr.get("ok"):
            print(f"  pair {name}: {pr.get('why')}", flush=True)
            continue
        print(f"  pair {name}: {pr['mean_a']:.4f} vs {pr['mean_b']:.4f} "
              f"gap={pr['gap_pct']:.2f}% noise={pr['noise_pct']:.2f}% "
              f"ratio={pr['gap_over_noise']:.2f} t={pr['t']:.2f} -> {pr['label']}",
              flush=True)
    make_figure(summary)
    return summary


def make_figure(summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import lbm.plots  # noqa: F401  中文字体副作用

    arms = summary["windows"]
    if len(arms) < 2:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0))
    specs = [("cl_rms", "Cl_rms", 0, 0), ("cd_mean", "Cd", 0, 1),
             ("uz_rel_mean", "uz_rel (window mean)", 1, 0),
             ("band_A_frac", "Mode A band frac", 1, 1)]
    colors = {"8D": "#c0392b", "6D": "#2980b9", "4D": "#16a085"}
    nz_of = {v: k for k, v in NZ_LABEL.items()}
    for key, title, i, j in specs:
        a = axes[i, j]
        for lab, ws in arms.items():
            t = [(w["t_start"] + w["t_end"]) / 2 for w in ws]
            v = [w.get(key) for w in ws]
            a.plot(t, v, "o-", ms=4, lw=1.4, color=colors.get(lab),
                   label=f"Lz={lab} (nz={nz_of.get(lab, '?')})")
        # v1.10 单窗参照（40–50T）：哪档有单窗数据就画哪档
        ref = {lab: V110_REF[nz_of[lab]]["cl_rms"] for lab in arms
               if lab in nz_of and nz_of[lab] in V110_REF}
        if key == "cl_rms":
            for lab, y in ref.items():
                a.axhline(y, color=colors.get(lab), ls=":", lw=1.0, alpha=0.7)
        a.set_xlabel("t / T", fontsize=9)
        a.set_title(title, fontsize=10)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle("v1.11 window ensemble at Re=250 (40T transient + 50T record, 9x10T windows)",
                 fontsize=10)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "v111_boxrecheck.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {out.relative_to(ROOT)}", flush=True)


def need_commit_mb(nz: int) -> float:
    """跑该档需要的提交额度（MB）。

    匿名内存：两个 (nz,80,320,19) 场数组 ≈ nz×0.95 MB×... 直接按实测给余量。
    文件映射（LBM_MMAP_DIR）：场数组不占提交额度，只剩初始化的小数组。
    """
    import os
    if os.environ.get("LBM_MMAP_DIR", ""):
        return 400.0
    return 1500.0 if nz >= 128 else (1100.0 if nz >= 96 else 900.0)


def run_arm(nz: int) -> dict:
    wait_for_commit(need_mb=need_commit_mb(nz))
    print(f"[{NZ_LABEL[nz]}] 开跑 nz={nz}, {T_TRANS}T+{T_REC}T "
          f"(mmap={bool(os.environ.get('LBM_MMAP_DIR'))}) ...", flush=True)
    row = v17.run_3d_windowed(RE, nz=nz, ny=v17.NY20, t_trans=T_TRANS,
                              t_rec=T_REC, tag=f"v111_{NZ_LABEL[nz].lower()}")
    row["lz_over_d"] = nz / D
    _save(cache_path(nz), row)
    print(f"[{NZ_LABEL[nz]}] done steps={row['steps']} "
          f"windows={len(row['windows'])} wall={row['wall_min']:.1f} min",
          flush=True)
    return row


def smoke() -> None:
    import time as _t
    print("smoke: Re=250 nz=64 ny=80, 0.6T (不用于物理读数) ...", flush=True)
    t0 = _t.perf_counter()
    row = v17.run_3d_windowed(RE, nz=64, ny=v17.NY20, t_trans=0.2, t_rec=0.4,
                              tag="v111_smoke")
    print(f"  steps={row['steps']} windows={len(row['windows'])} "
          f"finite={row['finite']} {_t.perf_counter()-t0:.1f}s", flush=True)
    # 判据自检：合成两档，噪声带内/带外各一例
    def fake(cl_mean, cl_sd):
        ws = [{"index": 4 + i, "t_start": 40 + 10 * i, "t_end": 50 + 10 * i,
               "cl_rms": cl_mean + (cl_sd if i % 2 else -cl_sd),
               "cd_mean": 1.58, "st": 0.225} for i in range(6)]
        return {"windows": ws}
    a8, a6 = fake(0.45, 0.01), fake(0.56, 0.01)
    v = noise_aware_verdict(a8, a6)
    print("  verdict(clear gap):", v["label"], f"gap/noise={v['gap_over_noise']:.2f}",
          flush=True)
    b8 = fake(0.53, 0.04)
    v2 = noise_aware_verdict(b8, a6)
    print("  verdict(noisy):", v2["label"], f"gap/noise={v2['gap_over_noise']:.2f}",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cases", default="", help="只跑这些 nz，如 128 / 64")
    ap.add_argument("--resummarize", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return

    if not args.resummarize:
        todo = ([int(x) for x in args.cases.split(",") if x.strip()]
                if args.cases else [NZ_8D, NZ_6D, NZ_4D])
        for nz in todo:
            assert nz in NZ_LABEL, f"不支持 nz={nz}"
            if _load(cache_path(nz)) is not None:
                print(f"[{NZ_LABEL[nz]}] 已有缓存，跳过", flush=True)
                continue
            run_arm(nz)
    summarize()


if __name__ == "__main__":
    main()
