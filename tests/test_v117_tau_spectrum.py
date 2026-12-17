"""v1.17 τ_w 时空谱与升力谱相干：纯函数单测。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def v117():
    spec = importlib.util.spec_from_file_location(
        "v117", ROOT / "scripts" / "24_v117_tau_spectrum.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_st_nyquist_and_alias_arithmetic(v117):
    # D=16, U=0.1：每 400 步采样 Nyquist 恰为 St=0.2（< 实测 0.249 ⇒ 混叠）
    assert abs(v117.st_nyquist(every=400) - 0.2) < 1e-12
    assert abs(v117.st_nyquist(every=100) - 0.8) < 1e-12
    # 0.249 在 0.4 处折叠：|0.4 − 0.249| = 0.151
    assert abs(v117.alias_st(0.249, 0.2) - 0.151) < 1e-12
    # 带内不变、两端对称、2·st_nyq 周期
    assert abs(v117.alias_st(0.12, 0.2) - 0.12) < 1e-12
    assert abs(v117.alias_st(0.28, 0.2) - 0.12) < 1e-12
    assert abs(v117.alias_st(0.42, 0.2) - 0.02) < 1e-12
    assert abs(v117.alias_st(0.48, 0.2) - 0.08) < 1e-12
    with pytest.raises(ValueError):
        v117.alias_st(0.1, 0.0)
    with pytest.raises(ValueError):
        v117.alias_st(-0.1, 0.2)
    with pytest.raises(ValueError):
        v117.st_nyquist(every=0)
    with pytest.raises(ValueError):
        v117.st_nyquist(u_in=0.0)


def test_st_and_freq_roundtrip(v117):
    # f=1/T_ref ⇔ St = St_lit = 0.194032
    assert abs(v117.st_of_freq(1.0) - v117.ST_LIT) < 1e-15
    f = 1.2834
    assert abs(v117.freq_of_st(v117.st_of_freq(f)) - f) < 1e-12
    assert abs(v117.T_REF - 824.6062505153789) < 1e-6
    with pytest.raises(ValueError):
        v117.freq_of_st(0.2, st_lit=0.0)


def test_decompose_walls_parity_and_mean(v117):
    low = np.array([[3.0, 5.0], [1.0, 2.0]])
    up = np.array([[1.0, 5.0], [3.0, 4.0]])
    w = v117.decompose_walls(low, up)
    assert np.allclose(w["sym"], np.array([[2.0, 5.0], [2.0, 3.0]]))
    assert np.allclose(w["anti"], np.array([[1.0, 0.0], [-1.0, -1.0]]))
    # 交换上下壁：sym 不变、anti 反号
    w2 = v117.decompose_walls(up, low)
    assert np.allclose(w2["sym"], w["sym"])
    assert np.allclose(w2["anti"], -w["anti"])
    with pytest.raises(ValueError):
        v117.decompose_walls(np.zeros((2, 2)), np.zeros((2, 3)))


def test_lockin_fit_exact_sinusoid(v117):
    t = np.arange(0.0, 30.0, 0.1213)
    f, amp, phase0, mean = 1.2834, 0.7, 0.6, 0.4
    y = mean + amp * np.cos(2 * np.pi * f * (t - t[0]) + phase0)
    li = v117.lockin_fit(t, y, f)
    assert abs(li["mean"] - mean) < 1e-9
    assert abs(li["amp"] - amp) < 1e-9
    assert abs(li["phase"] - phase0) < 1e-9
    assert abs(li["r2"] - 1.0) < 1e-9
    # 相位零点在首样本：t[0] 处 y = mean + amp·cos(phase)
    assert abs((li["mean"] + li["amp"] * np.cos(li["phase"]))
               - y[0]) < 1e-9


def test_lockin_fit_r2_drops_with_noise(v117):
    rng = np.random.default_rng(11)
    t = np.arange(0.0, 30.0, 0.1213)
    clean = np.cos(2 * np.pi * 1.2834 * t)
    noisy = clean + 1.5 * rng.standard_normal(t.size)
    r2c = v117.lockin_fit(t, clean, 1.2834)["r2"]
    r2n = v117.lockin_fit(t, noisy, 1.2834)["r2"]
    assert r2c > r2n
    assert 0.2 < r2c <= 1.0 and r2n < 0.5
    # 常数序列：方差 0 ⇒ r2 = nan
    assert not np.isfinite(v117.lockin_fit(t, np.ones_like(t), 1.0)["r2"])


def test_lockin_fit_rejects_bad_input(v117):
    with pytest.raises(ValueError):
        v117.lockin_fit([0, 1, 2, 3], [0, 1, 2, 3], 1.0)
    with pytest.raises(ValueError):
        v117.lockin_fit(np.arange(10.0), np.arange(9.0), 1.0)
    with pytest.raises(ValueError):
        v117.lockin_fit(np.arange(10.0), np.arange(10.0), float("nan"))


def test_spectrum_peak_recovers_known_frequency(v117):
    dt = 0.1213
    n = 248
    t = np.arange(n) * dt
    f = 1.2834
    y = np.sin(2 * np.pi * f * t + 0.3)
    sp = v117.spectrum_peak(t, y, 0.2, 3.0)
    assert abs(sp["f_peak"] - f) / f < 0.02
    assert sp["peak_frac"] > 0.95
    # 白噪声的主瓣占带内功率之比应远低于纯正弦
    rng = np.random.default_rng(5)
    spn = v117.spectrum_peak(t, rng.standard_normal(n), 0.2, 3.0)
    assert spn["peak_frac"] < 0.25
    # 误差情形
    with pytest.raises(ValueError):
        v117.spectrum_peak(t, y, 3.0, 0.2)
    with pytest.raises(ValueError):
        v117.spectrum_peak(t[:4], y[:4], 0.2, 3.0)
    with pytest.raises(ValueError):
        v117.spectrum_peak(t, y, 5.0, 6.0)      # 带内无频点


def test_welch_coherence_linear_and_phase(v117):
    rng = np.random.default_rng(3)
    nperseg = 32
    n = 320
    k = 5                                      # 恰在第 5 个 bin
    idx = np.arange(n)
    tone = np.cos(2 * np.pi * k * idx / nperseg)
    tone2 = np.cos(2 * np.pi * k * idx / nperseg + 0.7)
    x = tone + 0.4 * rng.standard_normal(n)
    y = tone2 + 0.4 * rng.standard_normal(n)
    coh = v117.welch_coherence(x, y, nperseg, 16, fs=1.0)
    assert coh["nseg"] == 1 + (n - nperseg) // 16
    j = int(np.argmin(np.abs(coh["freqs"] - k / nperseg)))
    assert coh["gamma2"][j] > 0.8
    # phase = φ_x − φ_y = −0.7（带噪声，容差 0.15）
    assert abs(float(np.angle(np.exp(1j * (coh["phase"][j] + 0.7))))) < 0.15
    # 独立噪声：该 bin 相干应低（α=0.05 阈值下偶发，重复几个种子取均值）
    vals = []
    for seed in range(6):
        r = np.random.default_rng(100 + seed)
        c = v117.welch_coherence(r.standard_normal(n), r.standard_normal(n),
                                 nperseg, 16, fs=1.0)
        vals.append(float(c["gamma2"][j]))
    assert np.median(vals) < 0.2
    with pytest.raises(ValueError):
        v117.welch_coherence(x, y[:-1], 32, 16)
    with pytest.raises(ValueError):
        v117.welch_coherence(x, y, 32, 32)
    with pytest.raises(ValueError):
        v117.welch_coherence(x[:20], y[:20], 32, 16)


def test_gamma_threshold_values_and_monotonicity(v117):
    assert abs(v117.gamma_threshold(2) - 0.95) < 1e-12
    g14 = v117.gamma_threshold(14)
    assert abs(g14 - (1.0 - 0.05 ** (1.0 / 13.0))) < 1e-12
    assert 0.2 < g14 < 0.21
    assert v117.gamma_threshold(5) > v117.gamma_threshold(20)
    with pytest.raises(ValueError):
        v117.gamma_threshold(1)
    with pytest.raises(ValueError):
        v117.gamma_threshold(14, alpha=0.0)


def test_nearest_bin(v117):
    fr = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert v117.nearest_bin(fr, 0.55) == 2
    assert v117.nearest_bin(fr, 0.76) == 3
    with pytest.raises(ValueError):
        v117.nearest_bin(fr, 1.5)
    with pytest.raises(ValueError):
        v117.nearest_bin(np.array([0.0, 0.5, 0.25]), 0.3)


def test_fit_wavenumber_recovers_travelling_wave(v117):
    x = np.arange(10.0, 271.0, 20.0)
    k0 = 0.10                                  # λ = 62.8 lu ≈ 3.9D
    rng = np.random.default_rng(9)
    amp = 0.5 + rng.random(x.size)
    # 下游行波：y ≈ cos(ωt + φ0 − k0·x) ⇒ 相位沿 +x 递减
    phase = 0.4 - k0 * x
    wk = v117.fit_wavenumber(x, amp, phase)
    assert abs(wk["k_downstream"] - k0) / k0 < 0.01
    assert wk["direction"] == "downstream"
    assert abs(wk["wavelength"] - 2 * np.pi / k0) < 0.5
    assert wk["order"] > 0.999
    assert abs(wk["k_nyquist"] - np.pi / 20.0) < 1e-12
    assert wk["k_grid"].size == 4000
    # 上行波：相位沿 +x 递增 ⇒ 有符号 k_d 为负
    wk_up = v117.fit_wavenumber(x, amp, 0.4 + k0 * x)
    assert wk_up["k_downstream"] < 0 and wk_up["direction"] == "upstream"
    assert abs(abs(wk_up["k_downstream"]) - k0) / k0 < 0.01
    # 跨站相位增量超过 π（k>k_nyq）在 20 lu 站距上不可分辨 ⇒ 必须报错
    with pytest.raises(ValueError):
        v117.fit_wavenumber(x, amp, phase, kmin=0.0, kmax=0.6)
    with pytest.raises(ValueError):
        v117.fit_wavenumber(x, amp, phase, kmin=0.2, kmax=0.3)
    # 真实行波的置换检验 p 应落在最小可分辨下界
    pv = v117.wavenumber_pvalue(x, amp, wk["order"], -0.15, 0.15,
                                nk=400, nperm=99)
    assert pv["p_value"] <= 0.02
    # 随机相位 ⇒ 有序度没那么罕见，p 不显著
    wk2 = v117.fit_wavenumber(x, amp, rng.uniform(0, 2 * np.pi, x.size))
    pv2 = v117.wavenumber_pvalue(x, amp, wk2["order"], -0.15, 0.15,
                                 nk=400, nperm=199)
    assert pv2["p_value"] > 0.05
    assert pv2["null_median"] > 0.3
    with pytest.raises(ValueError):
        v117.fit_wavenumber(x[:2], amp[:2], phase[:2])
    with pytest.raises(ValueError):
        v117.fit_wavenumber(x, -amp, phase)
    with pytest.raises(ValueError):
        v117.fit_wavenumber(x, amp, phase, kmin=0.6, kmax=0.1)
    with pytest.raises(ValueError):
        v117.wavenumber_pvalue(x, amp, 0.5, -0.15, 0.15, nperm=0)


def test_verdict_labels(v117):
    c = v117.coherence_verdict(0.6, 0.1, 0.206)
    assert c["label"] == "coherent" and c["anti_better_than_sym"]
    assert v117.coherence_verdict(0.3, 0.1, 0.206)["label"] == "marginal"
    assert v117.coherence_verdict(0.1, 0.05, 0.206)["label"] == "incoherent"
    assert v117.coherence_verdict(float("nan"), 0.1,
                                  0.206)["label"] == "insufficient"
    # 阈值高于 0.2 时，0.25 只是 marginal；低于阈值即 incoherent
    assert v117.coherence_verdict(0.25, 0.1, 0.45)["label"] == "incoherent"
    assert v117.line_verdict(0.7) == "line_dominated"
    assert v117.line_verdict(0.3) == "mixed"
    assert v117.line_verdict(0.05) == "broadband"
    assert v117.line_verdict(float("nan")) == "insufficient"
    assert v117.travelling_verdict(0.9, 0.003) == "coherent_travelling_wave"
    assert v117.travelling_verdict(0.6, 0.03) == "partial"
    assert v117.travelling_verdict(0.6, 0.3) == "no_coherent_wave"
    assert v117.travelling_verdict(float("nan"), 0.1) == "insufficient"
    assert v117.alias_verdict(0.155, 0.151) == "alias_explained"
    assert v117.alias_verdict(0.30, 0.151) == "alias_not_explained"
    sa = v117.st_agreement(0.2490, 0.2500)
    assert sa["label"] == "same_frequency"
    assert abs(sa["rel_diff"] - 0.004) < 1e-12
    assert v117.st_agreement(0.30, 0.25)["label"] == "frequency_mismatch"
    assert v117.st_agreement(float("nan"), 0.25)["label"] == "insufficient"
