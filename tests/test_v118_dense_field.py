"""v1.18 全轴 1-lu 剪切场反演：纯函数单测。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def v118():
    spec = importlib.util.spec_from_file_location(
        "v118", ROOT / "scripts" / "25_v118_dense_field.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase_line_fit_recovers_k_across_wraps(v118):
    x = np.arange(90.0, 286.0)
    k0 = 0.11
    ph = 0.4 - k0 * (x - 90.0)
    wrapped = np.angle(np.exp(1j * ph))
    fit = v118.phase_line_fit(x, wrapped, 120, 170)
    assert abs(fit["k"] - k0) < 1e-9
    assert fit["residual_std"] < 1e-9
    assert fit["n"] == 51
    # 误差情形
    with pytest.raises(ValueError):
        v118.phase_line_fit(x, wrapped[:-1], 90, 100)
    with pytest.raises(ValueError):
        v118.phase_line_fit(x, wrapped, 200, 100)
    with pytest.raises(ValueError):
        v118.phase_line_fit(x[:5], wrapped[:5], 0, 10)


def test_sliding_windows_count_and_best_selection(v118):
    x = np.arange(90.0, 286.0)
    k0 = 0.11
    # 只在 [130,170] 外有二次弯曲 ⇒ 最优 40 lu 窗应落在这段线性带内
    bump = np.maximum(0.0, np.abs(x - 150.0) - 20.0) ** 2
    ph = -k0 * x + 0.002 * bump
    amp = np.ones_like(x)
    wins = v118.sliding_phase_windows(x, np.angle(np.exp(1j * ph)),
                                      40, 90, 285, step=1)
    assert len(wins) == 156
    assert wins[0]["x0"] == 90 and wins[0]["x1"] == 130
    assert wins[-1]["x0"] == 245 and wins[-1]["x1"] == 285
    best = v118.best_phase_window(x, np.angle(np.exp(1j * ph)), amp,
                                  width=40, lo=90, hi=285)
    assert 129 <= best["x0"] <= 131
    assert best["residual_std"] < 1e-9
    assert best["amp_variation"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        v118.sliding_phase_windows(x, ph, 0, 90, 285)
    with pytest.raises(ValueError):
        v118.sliding_phase_windows(x, ph, 500, 90, 285)
    with pytest.raises(ValueError):
        v118.best_phase_window(x, ph, amp[:-1], 40, 90, 285)


def test_best_phase_window_amp_variation(v118):
    x = np.arange(0.0, 61.0)
    ph = -0.1 * x
    amp = np.ones_like(x)
    amp[10:21] = 3.0
    # 全线性相位：所有窗残差同为 0，只核对返回窗内的 amp 统计自洽
    best = v118.best_phase_window(x, ph, amp, width=20, lo=0, hi=60)
    m = (x >= best["x0"]) & (x <= best["x1"])
    assert best["amp_variation"] == pytest.approx(amp[m].max() / amp[m].min())
    assert best["amp_min"] == pytest.approx(amp[m].min())


def test_local_wavenumber_constant(v118):
    x = np.arange(90.0, 286.0)
    k0 = 0.09
    ph = np.angle(np.exp(1j * (-k0 * x + 1.0)))
    loc = v118.local_wavenumber(x, ph, half_width=10, lo=90, hi=285)
    assert len(loc["x"]) == 196 - 20
    assert loc["k_min"] == pytest.approx(k0, abs=1e-9)
    assert loc["k_max"] == pytest.approx(k0, abs=1e-9)
    assert loc["k_max"] - loc["k_min"] < 1e-8
    assert loc["k_min_x"] in loc["x"]
    with pytest.raises(ValueError):
        v118.local_wavenumber(x, ph, half_width=0, lo=90, hi=285)
    with pytest.raises(ValueError):
        v118.local_wavenumber(x[:3], ph[:3], half_width=10, lo=0, hi=2)


def test_bic_formula_and_validation(v118):
    b = v118.bic_from_rss(1.0, 100, 3)
    assert b == pytest.approx(100.0 * np.log(0.01) + 3.0 * np.log(100.0))
    # RSS 减半、参数相同 ⇒ BIC 降 n·ln2
    b2 = v118.bic_from_rss(0.5, 100, 3)
    assert b - b2 == pytest.approx(100.0 * np.log(2.0))
    with pytest.raises(ValueError):
        v118.bic_from_rss(0.0, 100, 3)
    with pytest.raises(ValueError):
        v118.bic_from_rss(1.0, 0, 3)
    with pytest.raises(ValueError):
        v118.bic_from_rss(1.0, 100, 0)


def _synth(x, comps, noise, seed):
    rng = np.random.default_rng(seed)
    C = sum(a * np.exp(-1j * k * x) for a, k in comps)
    C = C + noise * (rng.standard_normal(x.size)
                     + 1j * rng.standard_normal(x.size))
    return np.abs(C), np.angle(C)


def test_compare_models_single_downstream_wins(v118):
    x = np.arange(90.0, 286.0)
    amp, ph = _synth(x, [(1.0, 0.10)], 0.02, seed=4)
    fit = v118.compare_wave_models(x, amp, ph)
    rv = v118.reflection_verdict(fit)
    assert set(fit["models"]) == {"M1", "M2", "M3", "M4"}
    assert rv["winner"] == "M1"
    assert fit["models"]["M1"]["params"]["k"] == pytest.approx(0.10, abs=0.002)
    assert 0.0 < fit["models"]["M1"]["rel_rss"] < 0.01
    assert rv["verdict"] == "no_reflection_evidence"
    with pytest.raises(ValueError):
        v118.compare_wave_models(x, -amp, ph)
    with pytest.raises(ValueError):
        v118.compare_wave_models(x[:2], amp[:2], ph[:2])
    with pytest.raises(ValueError):
        v118.compare_wave_models(x, amp, ph, kgrid=[0.1], k2grid=[0.1])


def test_compare_models_reflection_wins_and_recovers_R(v118):
    x = np.arange(90.0, 286.0)
    # 入射 1.0 e^{-i0.1x} + 反射 0.35 e^{+i0.1x}
    rng = np.random.default_rng(8)
    C = (np.exp(-1j * 0.10 * x) + 0.35 * np.exp(1j * 0.10 * x)
         + 0.008 * (rng.standard_normal(x.size)
                    + 1j * rng.standard_normal(x.size)))
    fit = v118.compare_wave_models(x, np.abs(C), np.angle(C))
    rv = v118.reflection_verdict(fit)
    assert rv["winner"] == "M2"
    assert rv["R_reflection"] == pytest.approx(0.35, abs=0.05)
    assert rv["verdict"] == "reflection_supported"


def test_compare_models_two_downstream_wins(v118):
    x = np.arange(90.0, 286.0)
    rng = np.random.default_rng(12)
    C = (np.exp(-1j * 0.085 * x) + 0.5 * np.exp(-1j * 0.125 * x)
         + 0.008 * (rng.standard_normal(x.size)
                    + 1j * rng.standard_normal(x.size)))
    fit = v118.compare_wave_models(x, np.abs(C), np.angle(C))
    rv = v118.reflection_verdict(fit)
    assert rv["winner"] == "M4"
    ks = sorted([fit["models"]["M4"]["params"]["k1"],
                 fit["models"]["M4"]["params"]["k2"]])
    assert ks[0] == pytest.approx(0.085, abs=0.004)
    assert ks[1] == pytest.approx(0.125, abs=0.004)
    assert rv["verdict"] in {"no_reflection_evidence", "reflection_marginal"}


def test_reflection_verdict_labels(v118):
    def mk(b1, b2, r):
        return {"models": {
            "M1": {"bic": b1, "params": {}},
            "M2": {"bic": b2, "params": {"R": r}},
            "M3": {"bic": b1 + 5, "params": {}},
            "M4": {"bic": b1 + 10, "params": {}}}}

    assert v118.reflection_verdict(mk(100, 85, 0.3))["verdict"] == \
        "reflection_supported"
    assert v118.reflection_verdict(mk(100, 85, 0.1))["verdict"] == \
        "no_reflection_evidence"
    assert v118.reflection_verdict(mk(100, 97, 0.17))["verdict"] == \
        "reflection_marginal"
    assert v118.reflection_verdict(mk(100, 99, 0.5))["verdict"] == \
        "no_reflection_evidence"
    with pytest.raises(ValueError):
        v118.reflection_verdict({"models": {"M1": {"bic": 1}}})


def test_centerline_velocity_and_convection_verdict(v118):
    prof = np.array([[0.0, 0.0, 0.0],
                     [0.05, 0.06, 0.07],
                     [0.09, 0.10, 0.11],     # y_center = 2
                     [0.12, 0.13, 0.14],     # peak 在 y=3
                     [0.0, 0.0, 0.0]])
    cv = v118.centerline_velocity(prof, y_center=2)
    assert np.allclose(cv["u_cl"], [0.09, 0.10, 0.11])
    assert np.allclose(cv["u_max"], [0.12, 0.13, 0.14])
    assert list(cv["y_max"]) == [3, 3, 3]
    c = v118.convection_verdict(0.09, 0.10, 0.13)
    assert c["c_over_u_cl"] == pytest.approx(0.9)
    assert c["c_over_u_max"] == pytest.approx(0.09 / 0.13)
    assert c["label"] == "closer_to_centerline"
    c2 = v118.convection_verdict(0.09, 0.06, 0.10)
    assert c2["label"] == "closer_to_profile_peak"
    with pytest.raises(ValueError):
        v118.centerline_velocity(prof, y_center=9)
    with pytest.raises(ValueError):
        v118.centerline_velocity(np.zeros(5), y_center=2)
    with pytest.raises(ValueError):
        v118.convection_verdict(0.0, 0.1, 0.1)
    with pytest.raises(ValueError):
        v118.convection_verdict(0.1, -0.1, 0.1)


def test_harmonic_verdict(v118):
    h = v118.harmonic_verdict(0.11, 0.22)
    assert h["label"] == "consistent_within_15pct"
    assert h["k2_over_2k1"] == pytest.approx(1.0)
    assert h["c2_over_c1"] == pytest.approx(1.0)
    h2 = v118.harmonic_verdict(0.11, 0.22 * 1.20)
    assert h2["label"] == "harmonic_inconsistent"
    assert h2["c2_over_c1"] == pytest.approx(1.0 / 1.20)
    assert h2["dev_from_2"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        v118.harmonic_verdict(0.0, 0.2)
    with pytest.raises(ValueError):
        v118.harmonic_verdict(0.1, -0.2)


def test_transfer_function_amplitude_and_phase(v118):
    x = np.arange(1.0, 41.0)
    amp = np.full(x.size, 2.0)
    mean = np.full(x.size, 4.0)
    p_tau = 0.5 - 0.12 * x                  # 连续递减
    cl_amp, cl_phase = 0.5, 0.2
    p_wrap = np.angle(np.exp(1j * p_tau))
    tf = v118.transfer_function(amp, p_wrap, mean, cl_amp, cl_phase, x=x)
    # amp_norm = (A/mean)/cl_amp = (2/4)/0.5 = 1.0
    assert np.allclose(tf["amp_norm"], 1.0)
    lag_w = np.angle(np.exp(1j * (p_wrap - cl_phase)))
    assert np.allclose(tf["phase_lag_wrapped"], lag_w)
    # 连续解缠斜率 = -0.12 rad/lu
    slope = np.polyfit(x, tf["phase_lag_unwrapped"], 1)[0]
    assert slope == pytest.approx(-0.12, abs=1e-9)
    with pytest.raises(ValueError):
        v118.transfer_function(amp, p_wrap[:-1], mean, cl_amp, cl_phase)
    with pytest.raises(ValueError):
        v118.transfer_function(amp, p_wrap, mean, 0.0, cl_phase)
    with pytest.raises(ValueError):
        v118.transfer_function(amp, p_wrap, mean, cl_amp, cl_phase, x=x[:-1])
