"""v1.12 上下壁条件消融的纯函数与守则测试。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def v112():
    spec = importlib.util.spec_from_file_location(
        "v112_wall", ROOT / "scripts" / "21_v112_wall.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 剖面
def test_band_profile_averages_z_and_x(v112):
    ux = np.zeros((4, 6, 20))
    ux[:, :, 5:10] = 2.0
    ux[:, :, 15:20] = 4.0
    p = v112.band_profile(ux, 5, 10)
    assert p.shape == (6,)
    assert np.allclose(p, 2.0)
    # 全宽：5 列 2 + 5 列 4 + 10 列 0 ⇒ 均值 1.5
    assert np.allclose(v112.band_profile(ux, 0, 20), 1.5)


def test_band_profile_rejects_bad_range(v112):
    ux = np.zeros((2, 3, 8))
    with pytest.raises(ValueError):
        v112.band_profile(ux, 4, 4)
    with pytest.raises(ValueError):
        v112.band_profile(ux, 0, 9)
    with pytest.raises(ValueError):
        v112.band_profile(np.zeros((3, 8)), 0, 4)


def test_boundary_layer_plug_has_zero_thickness(v112):
    prof = np.full(41, 0.1)
    bl = v112.boundary_layer(prof, 0.1, y_half=40)
    assert bl["delta99"] == 0.0
    assert bl["delta_star"] == pytest.approx(0.0)
    assert bl["theta"] == pytest.approx(0.0)
    assert np.isnan(bl["shape_H"])


def test_boundary_layer_linear_ramp_exact(v112):
    """u=U·y/n 的δ*=(n+1)/2、θ=(n−1)/2−(n−1)(2n−1)/(6n)，逐项解析核对。"""
    n, u_core = 40, 0.1
    prof = np.zeros(80)
    prof[:n] = u_core * np.arange(n) / n
    bl = v112.boundary_layer(prof, u_core, y_half=n)
    assert bl["delta_star"] == pytest.approx((n + 1) / 2)
    th = (n - 1) / 2 - (n - 1) * (2 * n - 1) / (6 * n)
    assert bl["theta"] == pytest.approx(th)
    assert bl["delta99"] == pytest.approx(n - 1)   # 未到 0.99，取末行


def test_boundary_layer_half_slice_avoids_double_counting(v112):
    """上下壁各一层：只积分下半才能得单层 δ*（全剖面会把两层相加）。"""
    n, u_core = 40, 0.1
    prof = np.zeros(80)
    prof[:n] = u_core * np.arange(n) / n
    prof[-n:] = u_core * np.arange(n)[::-1] / n
    half = v112.boundary_layer(prof, u_core, y_half=n)
    full = v112.boundary_layer(prof, u_core, y_half=80)
    assert full["delta_star"] > 1.9 * half["delta_star"]
    assert half["delta_star"] == pytest.approx((n + 1) / 2)


def test_boundary_layer_nan_and_bad_half(v112):
    prof = np.full(40, np.nan)
    assert np.isnan(v112.boundary_layer(prof, 0.1, y_half=20)["delta_star"])
    with pytest.raises(ValueError):
        v112.boundary_layer(np.zeros(40), 0.1, y_half=41)
    with pytest.raises(ValueError):
        v112.boundary_layer(np.zeros(40), 0.1, y_half=1)


def test_blockage_boost_is_two_layers(v112):
    assert v112.blockage_boost(1.5, 80.0) == pytest.approx(2 * 1.5 / 80.0)
    assert np.isnan(v112.blockage_boost(float("nan"), 80.0))
    assert np.isnan(v112.blockage_boost(1.0, 0.0))


# ---------------------------------------------------------------- 窗集合
def _windows(cl, st=None, start=4):
    ws = []
    for i, v in enumerate(cl):
        ws.append({"index": start + i, "t_start": 40.0 + 10 * i,
                   "t_end": 50.0 + 10 * i, "cl_rms": v,
                   "cd_mean": 1.6, "st": (st[i] if st else 0.225),
                   "uz_rel_mean": 0.05})
    return ws


def test_matched_windows_takes_only_record_period(v112):
    row = {"windows": _windows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], start=2)}
    ws = v112.matched_windows(row, n=3, first=4)
    assert [w["index"] for w in ws] == [4, 5, 6]
    assert [w["cl_rms"] for w in ws] == [0.3, 0.4, 0.5]


def test_arm_stats_ddof_and_missing(v112):
    row = {"windows": _windows([0.40, 0.50, 0.60])}
    st = v112.arm_stats(row, keys=("cl_rms", "nope"))
    assert st["cl_rms"]["mean"] == pytest.approx(0.5)
    assert st["cl_rms"]["sd"] == pytest.approx(0.1)   # ddof=1
    assert st["cl_rms"]["n"] == 3
    assert st["nope"]["n"] == 0 and np.isnan(st["nope"]["mean"])


# ---------------------------------------------------------------- 判据
def _stats(cl_mean, cl_sd, st_mean=0.22, st_sd=0.002, n=3):
    return {"cl_rms": {"mean": cl_mean, "sd": cl_sd, "n": n},
            "st": {"mean": st_mean, "sd": st_sd, "n": n},
            "cd_mean": {"mean": 1.6, "sd": 0.02, "n": n},
            "uz_rel_mean": {"mean": 0.05, "sd": 0.01, "n": n}}


def test_wall_verdict_dominant_when_gap_beats_noise(v112):
    v = v112.wall_verdict(_stats(0.56, 0.005), _stats(0.40, 0.005))
    assert v["label"] == "wall_condition_dominant"
    assert v["per_key"]["cl_rms"]["label"] == "condition_dominant"
    assert v["per_key"]["cl_rms"]["gap_rel"] == pytest.approx(0.16 / 0.56)


def test_wall_verdict_negligible_when_gap_inside_noise(v112):
    v = v112.wall_verdict(_stats(0.56, 0.04), _stats(0.555, 0.04))
    assert v["label"] == "wall_condition_negligible"


def test_wall_verdict_marginal_between(v112):
    # gap ≈ 1.4×SE ⇒ 夹在 [1,2) 之间
    a, b = _stats(0.56, 0.02), _stats(0.535, 0.02)
    v = v112.wall_verdict(a, b)
    assert 1.0 <= v["per_key"]["cl_rms"]["over_noise"] < 2.0
    assert v["per_key"]["cl_rms"]["label"] == "marginal"


def test_wall_verdict_incomplete_on_missing_arm(v112):
    v = v112.wall_verdict(_stats(float("nan"), 0.01), _stats(0.4, 0.01))
    assert v["label"] == "incomplete"


def test_still_three_dimensional_rejects_machine_zero(v112):
    """v1.9 教训：1e-16 量级的 uz_rel 是无种子的机器零，不能当"仍三维"。"""
    assert v112.still_three_dimensional(
        {"windows": _windows([0.4], start=4)})["ok"] is True
    row = {"windows": [{"index": 4, "cl_rms": 0.4, "uz_rel_mean": 1.07e-16}]}
    out = v112.still_three_dimensional(row)
    assert out["ok"] is False and out["why"]


# ---------------------------------------------------------------- 硬核对
def test_first_window_crosscheck_flags_mismatch(v112):
    a = {"windows": _windows([0.4494, 0.45, 0.46])}
    same = v112.first_window_crosscheck(a, a)
    assert same["ok"] is True and same["max_rel"] == pytest.approx(0.0)
    b = {"windows": _windows([0.5000, 0.45, 0.46])}
    bad = v112.first_window_crosscheck(a, b)
    assert bad["ok"] is False
    assert bad["max_rel"] > v112.CROSSCHECK_ATOL


def test_reference_constants(v112):
    """设计常量改动必须同步文档：壁面消融只换 top_bottom 一个旋钮。"""
    assert v112.NZ == 96 and v112.NY == 80
    assert (v112.T_TRANS, v112.T_REC) == (40.0, 30.0)
    assert v112.FIRST_REC_INDEX == 4
    assert v112.ARMS["noslip"]["top_bottom"] == "no_slip"
    assert v112.ARMS["free"]["top_bottom"] == "free_slip"
    assert v112.X_PRE[1] < v112.v17.GEO["cx_c"] < v112.X_POST[0]


def test_check_window_bounds_flags_shifted_protocol(v112):
    """复用缓存时唯一能核对的是窗边界：错位就等于跨时段比读数。"""
    ok = v112.check_window_bounds({"windows": _windows([0.4, 0.5, 0.6])})
    assert ok["ok"] is True
    shifted = {"windows": [{"index": 4, "t_start": 30.0, "t_end": 40.0},
                           {"index": 5, "t_start": 40.0, "t_end": 50.0},
                           {"index": 6, "t_start": 50.0, "t_end": 60.0}]}
    bad = v112.check_window_bounds(shifted)
    assert bad["ok"] is False and bad["why"]


def test_delta_star_from_core_mass_conservation(v112):
    """由核心加速比反推位移厚度：u_core/u_in=1.069 ⇒ 2δ*/H=0.0576。"""
    ds = v112.delta_star_from_core(1.0687890321, 80.0)
    assert ds == pytest.approx(0.5 * 80.0 * (1 - 1 / 1.0687890321))
    assert v112.delta_star_from_core(1.0, 80.0) == pytest.approx(0.0)
    assert np.isnan(v112.delta_star_from_core(float("nan"), 80.0))
    assert np.isnan(v112.delta_star_from_core(0.0, 80.0))


def test_window_bounds_tolerance_accepts_step_rounding(v112):
    """步数取整让 40.0 落成 39.9995——容差必须放过它，但仍抓错位。"""
    row = {"windows": [{"index": 4, "t_start": 39.99954, "t_end": 49.99943},
                       {"index": 5, "t_start": 49.99943, "t_end": 59.99932},
                       {"index": 6, "t_start": 59.99932, "t_end": 69.99921}]}
    assert v112.check_window_bounds(row)["ok"] is True
    bad = {"windows": [{"index": 4, "t_start": 30.0, "t_end": 40.0},
                       {"index": 5, "t_start": 40.0, "t_end": 50.0},
                       {"index": 6, "t_start": 50.0, "t_end": 60.0}]}
    assert v112.check_window_bounds(bad)["ok"] is False
