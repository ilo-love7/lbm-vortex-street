"""v1.14 阻塞解耦的纯函数与判据测试。

守三件事：
1. β 与高度是**互为反函数**（否则"匹配阻塞"只是嘴上说）；
2. 质量守恒口径在 r=1 时退化为几何 β，且同 H 相减能对消势流项；
3. 解释比的四档标签在边界上不互相吞掉，外推只标事实、不改标签。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def v114():
    spec = importlib.util.spec_from_file_location(
        "v114_blockmatch", ROOT / "scripts" / "22_v114_blockmatch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- β 与高度
def test_h_eff_free_slip_and_noslip_agree(v114):
    assert v114.h_eff(80) == 79.0
    assert v114.h_eff(80, "no_slip") == 79.0
    assert v114.h_eff(80, "periodic") == 80.0
    with pytest.raises(ValueError):
        v114.h_eff(2)


def test_beta_geom_uses_effective_height(v114):
    # 16/79 而不是 16/80：v1.12 写 d/ny=0.2，本算例统一到 79 lu
    assert v114.beta_geom(80) == pytest.approx(16.0 / 79.0)
    assert v114.beta_geom(80) == pytest.approx(0.2025316, abs=1e-6)


def test_height_for_beta_roundtrips(v114):
    for ny in (61, 62, 80, 120):
        b = v114.beta_geom(ny)
        got = v114.height_for_beta(b)
        assert got["ny"] == ny, (ny, got)
        assert got["resid_pct"] < 1e-9


def test_height_for_beta_monotone_and_residual(v114):
    # β 越大高度越小（单调、无跳变），且残差随 β 连续
    lo = v114.height_for_beta(0.30)
    hi = v114.height_for_beta(0.15)
    assert lo["ny"] < hi["ny"]
    for tgt in (0.2025316, 0.26689, 0.30):
        got = v114.height_for_beta(tgt)
        assert got["resid_pct"] < 50.0 * (1.0 / got["ny"])
    with pytest.raises(ValueError):
        v114.height_for_beta(float("nan"))


def test_height_for_beta_tie_prefers_smaller_ny(v114):
    # 目标正好落在两档中点时取较小 ny（更省算），且行为可预测
    b61, b62 = v114.beta_geom(61), v114.beta_geom(62)
    mid = 0.5 * (b61 + b62)
    got = v114.height_for_beta(mid)
    assert got["ny"] in (61, 62)
    assert got["resid"] <= 0.5 * abs(b61 - b62) + 1e-12


# ---------------------------------------------------------------- 通量口径
def test_flux_beta_degenerates_to_geom(v114):
    assert v114.flux_beta(0.2, 1.0) == pytest.approx(0.2)
    # r>1 时给出正增量：0.2025 + (1 − 1/1.0688) ≈ 0.26689
    v = v114.flux_beta(v114.beta_geom(80), 1.0687890321284872)
    assert v == pytest.approx(0.26689, abs=1e-4)


def test_flux_beta_handles_bad_input(v114):
    assert np.isnan(v114.flux_beta(0.2, float("nan")))
    assert np.isnan(v114.flux_beta(0.2, 0.0))


def test_wall_blockage_shift_cancels_potential_part(v114):
    # 同 H 下两档相减：若两档 r 相同（势流部分一样），Δβ 必须为 0
    sh = v114.wall_blockage_shift(1.05, 1.05)
    assert sh["delta_beta"] == pytest.approx(0.0)
    assert sh["delta_star"] == pytest.approx(0.0)
    # 有壁面边界层时 r 更大 ⇒ Δβ>0，且 Δδ* = H/2·Δβ
    sh2 = v114.wall_blockage_shift(1.0688, 1.02)
    assert sh2["delta_beta"] > 0
    assert sh2["delta_star"] == pytest.approx(79.0 / 2.0 * sh2["delta_beta"])
    # r_free 更大（自由档反而更堵）时给负值——符号如实，不 clip
    assert v114.wall_blockage_shift(1.02, 1.0688)["delta_beta"] < 0


# ---------------------------------------------------------------- 直线预测
def test_line_at_and_slope(v114):
    assert v114.line_at(0.0, 0.0, 1.0, 2.0, 0.5) == pytest.approx(1.0)
    assert v114.line_slope(0.2, 1.0, 0.3, 1.5) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        v114.line_at(0.2, 1.0, 0.2, 2.0, 0.3)


def test_predict_at_se_and_extrapolation_flag(v114):
    r = v114.predict_at(0.2, 1.0, 0.26, 1.06, 0.23, se1=0.001, se2=0.002)
    w = (0.23 - 0.2) / 0.06
    assert r["pred"] == pytest.approx(1.0 + 0.06 * w)
    assert r["se"] == pytest.approx(np.hypot((1 - w) * 0.001, w * 0.002))
    assert r["extrapolated"] is False
    # 超出 [x1,x2] 只标事实
    out = v114.predict_at(0.2, 1.0, 0.26, 1.06, 0.28, 0.001, 0.002)
    assert out["extrapolated"] is True
    assert out["pred"] > 1.06


def test_explain_share_four_labels(v114):
    assert v114.explain_share(1.10, 1.00, 1.05)["label"] == "blockage_overshoots"
    assert v114.explain_share(1.04, 1.00, 1.05)["label"] == "blockage_dominant"
    assert v114.explain_share(1.025, 1.00, 1.05)["label"] == "mixed"
    assert v114.explain_share(1.01, 1.00, 1.05)["label"] == "wall_model_dominant"
    # 负增量（B 反而更低）时比值仍按定义算，标签如实
    assert v114.explain_share(0.98, 1.00, 0.99)["label"] == "blockage_overshoots"


def test_explain_share_degenerate(v114):
    r = v114.explain_share(1.0, 1.0, 1.0)
    assert r["label"] == "degenerate"
    assert np.isnan(r["share"])


def test_residual_verdict_three_levels(v114):
    assert v114.residual_verdict(1.10, 1.00, 0.02)["label"] == "wall_extra"
    assert v114.residual_verdict(1.01, 1.00, 0.02)["label"] == "within_noise"
    assert v114.residual_verdict(1.03, 1.00, 0.02)["label"] == "marginal"
    # 噪声为 0/NaN 时不假装能判
    assert v114.residual_verdict(1.1, 1.0, float("nan"))["label"] == "no_noise"


# ---------------------------------------------------------------- 协议守则
def test_cache_paths_do_not_collide(v114):
    v114.ARMS["free62"]["ny"] = 61
    v114.ARMS["free80p"]["ny"] = 80
    p62, p80 = v114.cache_path("free62"), v114.cache_path("free80p")
    assert p62 != p80
    assert "ny61" in p62.name and "t70" in p62.name
    assert "ny80" in p80.name and "t50" in p80.name


def test_load_arm_falls_back_to_glob(v114, tmp_path, monkeypatch):
    # ny 尚未反解（None）时，cache_path 会给 "auto"，此时必须靠 glob 找到实体文件
    d = tmp_path / "cache"
    d.mkdir()
    f = d / f"v114_3d_re250_nz{v114.NZ}_ny61_t70_free62.json"
    f.write_text('{"arm": "free62", "wall": {"ny": 61}}', encoding="utf-8")
    monkeypatch.setattr(v114, "CACHE", d)
    v114.ARMS["free62"]["ny"] = None
    r = v114._load_arm("free62")
    assert r is not None and r["wall"]["ny"] == 61


def test_selfconsistent_beta_lands_between_endpoints(v114):
    """自洽口径（v1.14 后补）：反解必须落在两自由滑移档之间，且能反推回目标。

    这是三口径里唯一"两边都自洽"的那一列——flux 口径把自由滑移的势流位移
    白送（β 偏高）、wall-only 口径把它全扣（β 偏低），自洽口径解在两者中间。
    """
    b1, b2 = v114.beta_geom(80), v114.beta_geom(61)
    sc = v114.selfconsistent_beta(b1, 1.0234, b2, 1.0135, 0.26689)
    assert b1 < sc["beta"] < b2, sc
    assert sc["inside"] is True
    # 把解出的 β 代回直线，β_eff 应重现目标
    e = v114.line_at(b1, sc["beta_eff_free1"], b2, sc["beta_eff_free2"], sc["beta"])
    assert abs(e - 0.26689) < 1e-12, (e, sc)
    # ny = d/β + 1
    assert abs(sc["ny"] - (16.0 / sc["beta"] + 1.0)) < 1e-12


def test_selfconsistent_beta_flags_outside_and_rejects_degenerate(v114):
    """目标跑出自由滑移可达区间要标 inside=False（不许静默外推成正解）。"""
    b1, b2 = v114.beta_geom(80), v114.beta_geom(61)
    far = v114.selfconsistent_beta(b1, 1.0234, b2, 1.0135, 0.90)
    assert far["inside"] is False and far["beta"] > b2
    import pytest
    with pytest.raises(ValueError):
        v114.selfconsistent_beta(b1, 1.0, b1, 1.0, 0.25)   # 两点 β_eff 完全相同


def test_pick_windows_three_ways(v114):
    """取窗三法（v1.14 敏感性）：mean3 全用、last 末窗、first 首窗，且只取记录段。"""
    row = {"windows": [{"index": i, "cl_rms": float(i)} for i in range(7)]}
    assert [w["index"] for w in v114.pick_windows(row, "mean3")] == [4, 5, 6]
    assert [w["index"] for w in v114.pick_windows(row, "last")] == [6]
    assert [w["index"] for w in v114.pick_windows(row, "first")] == [4]
    import pytest
    with pytest.raises(ValueError):
        v114.pick_windows(row, "middle")


def test_window_mean_single_window_se_is_window_spread(v114):
    """单窗的 SE 必须是窗间散度本身，不能是 nan——否则单窗分支被静默当"无噪声"。"""
    row = {"windows": [{"index": 4, "k": 1.0}, {"index": 5, "k": 2.0},
                       {"index": 6, "k": 3.0}]}
    m3, se3 = v114.window_mean(row, "k", "mean3")
    assert abs(m3 - 2.0) < 1e-12 and abs(se3 - 1.0 / 3 ** 0.5) < 1e-12
    m1, se1 = v114.window_mean(row, "k", "last")
    assert abs(m1 - 3.0) < 1e-12 and abs(se1 - 1.0) < 1e-12      # sd=1，n=1
    assert se1 > se3                                              # 单窗比均值更不确定


def test_sensitivity_grid_covers_nine_combos(v114):
    """3 个 β 口径 × 3 种取窗 = 9 组，且缺窗时不许抛异常（返回 nan 判 no_noise）。"""
    def row(vals):
        return {"windows": [{"index": i, "cl_rms": v} for i, v in enumerate(vals)]}
    a, b, c = (row([9, 9, 9, 9, 1.0, 1.1, 0.9]),
               row([9, 9, 9, 9, 1.2, 1.25, 1.3]),
               row([9, 9, 9, 9, 1.5, 1.35, 1.3]))
    g = v114.sensitivity_grid(a, b, c, 0.20, 0.27,
                              {"flux": 0.27, "wallonly": 0.24,
                               "selfconsistent": 0.25}, keys=("cl_rms",))
    assert len(g["cl_rms"]["grid"]) == 9
    assert set(g["cl_rms"]["grid"]) >= {"flux|mean3", "selfconsistent|last"}
    # 三点共线构造：A=1.0@0.20，C=1.5@0.27 ⇒ 斜率 7.14/β，预测必大于 A
    assert g["cl_rms"]["grid"]["flux|mean3"]["pred"] > 1.0


def test_window_trend_reports_drift(v114):
    """趋势量（v1.15）：单调下降序列必须报负 %/10T，且首末比与手算一致。"""
    row = {"windows": [{"index": 3, "k": 9.9}] +
           [{"index": 4 + i, "t_start": 40.0 + 10 * i, "t_end": 50.0 + 10 * i,
             "k": v} for i, v in enumerate([0.80, 0.70, 0.60])]}
    tr = v114.window_trend(row, "k")
    assert tr["n"] == 3
    assert tr["pct_per_10T"] < 0
    assert abs(tr["first"] - 0.80) < 1e-12 and abs(tr["last"] - 0.60) < 1e-12
    assert abs(tr["first_last_pct"] - (-25.0)) < 1e-9
    # 完美线性时斜率精确：−0.10/10T ÷ 均值 0.70 → −14.29 %/10T
    assert abs(tr["pct_per_10T"] - (-14.2857142857)) < 1e-6


def test_window_trend_degenerate(v114):
    """单窗/空窗不许抛异常，返回 nan（由调用方按"不可判趋势"处理）。"""
    one = {"windows": [{"index": 4, "t_start": 40.0, "t_end": 50.0, "k": 1.0}]}
    tr = v114.window_trend(one, "k")
    assert tr["n"] == 1 and tr["pct_per_10T"] != tr["pct_per_10T"]
    empty = {"windows": []}
    assert v114.window_trend(empty, "k")["n"] == 0


def test_pick_windows_late2(v114):
    row = {"windows": [{"index": i} for i in range(7)]}
    assert [w["index"] for w in v114.pick_windows(row, "late2")] == [5, 6]


def test_settle_ratio_three_labels(v114):
    """预登记判据（v1.15）：末两窗 / 首两窗，≤1/3 同号才算 settled。"""
    def row(vals):
        return {"windows": [{"index": 4 + i, "k": v} for i, v in enumerate(vals)]}
    # 1.00 → 1.30（首段 +0.30），末段 1.38 → 1.40（+0.02）⇒ 比值 0.067 → settled
    r = v114.settle_ratio(row([1.00, 1.30, 1.36, 1.38, 1.40]), "k")
    assert r["label"] == "settled" and r["ratio"] < 1 / 3 and r["same_sign"]
    # 首段 +0.30，末段 +0.20 ⇒ 0.67 → slowing
    r = v114.settle_ratio(row([1.00, 1.30, 1.50, 1.60, 1.80]), "k")
    assert r["label"] == "slowing" and 1 / 3 < r["ratio"] <= 1.0
    # 末段比首段还剧烈 ⇒ not_settling
    r = v114.settle_ratio(row([1.00, 1.10, 1.20, 1.30, 1.60]), "k")
    assert r["label"] == "not_settling" and r["ratio"] > 1.0


def test_settle_ratio_sign_flip_is_not_settling(v114):
    """符号相反 = 振荡，不是"未定常"，但也绝不能判 settled（v1.15 的 C90 就是这种）。"""
    row = {"windows": [{"index": 4 + i, "k": v}
                       for i, v in enumerate([0.8075, 0.6677, 0.6263, 0.5872, 0.6887])]}
    r = v114.settle_ratio(row, "k")
    assert r["label"] == "not_settling" and r["same_sign"] is False
    assert r["first_delta"] < 0 < r["late_delta"]


def test_settle_ratio_degenerate_needs_four_windows(v114):
    """<4 窗判 insufficient、首段差为 0 判 flat_start——都不许静默成 settled。"""
    three = {"windows": [{"index": 4 + i, "k": v} for i, v in enumerate([1.0, 1.1, 1.2])]}
    assert v114.settle_ratio(three, "k")["label"] == "insufficient"
    flat = {"windows": [{"index": 4 + i, "k": v}
                        for i, v in enumerate([1.0, 1.0, 1.1, 1.2])]}
    assert v114.settle_ratio(flat, "k")["label"] == "flat_start"


def test_settle_verdict_requires_both_arms(v114):
    """两臂都得慢下来才算等够了：单臂 settled 不能用来描述"端点差已定常"。"""
    def row(vals):
        return {"windows": [{"index": 4 + i, "k": v} for i, v in enumerate(vals)]}
    settled = row([1.00, 1.30, 1.36, 1.38, 1.40])
    wild = row([1.00, 0.60, 0.55, 0.50, 0.70])
    v = v114.settle_verdict(settled, settled, settled, key="k")
    assert v["verdict"] == "steady_at_90T" and not v["oscillating"]
    v = v114.settle_verdict(settled, wild, settled, key="k")
    assert v["verdict"] == "not_steady_at_90T"
    assert v["oscillating"] == ["B90"]
    # slowing 不算 hard，但也不是 settled ⇒ partially_slowing
    slow = row([1.00, 1.30, 1.50, 1.60, 1.80])
    v = v114.settle_verdict(slow, slow, slow, key="k")
    assert v["verdict"] == "partially_slowing"
    # key 写错时不许把"读不到数"当成 settled
    assert v114.settle_verdict(settled, settled, settled, key="nope")["verdict"] \
        == "not_steady_at_90T"
