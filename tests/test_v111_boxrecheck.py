"""v1.11 窗集合复核单测：锁"先量噪声再判差异"的口径与首窗硬核对。

9 个 10T 窗的 8D/6D 生产跑各约 2 h，不进 pytest；生产脚本用 ``--smoke``。
这里守五类易错口径：
① 记录窗只取 index ≥ t_trans/window_t（别把瞬态窗混进集合）；
② CV 用 ddof=1、range_pct 以均值为分母；
③ gap ≤ noise 必须判 unresolved（不许把噪声当效应）；
④ gap ≥ 2·noise 且方向为 8D 更低才判 holds；
⑤ 首窗与 v1.10 单窗不一致时必须 raise，不静默出判据。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def v111():
    spec = importlib.util.spec_from_file_location(
        "v111_boxrecheck", ROOT / "scripts" / "20_v111_boxrecheck.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _windows(vals, *, start=0, t0=0.0, key="cl_rms"):
    return [{"index": start + i, "t_start": t0 + 10 * i,
             "t_end": t0 + 10 * (i + 1), key: v,
             "cd_mean": 1.58, "st": 0.225, "uz_rel_mean": 0.05}
            for i, v in enumerate(vals)]


def _arm(vals, *, start=4):
    """合成一档：默认从 index=4（40T）开始的记录窗。"""
    return {"windows": _windows(vals, start=start, t0=10.0 * start)}


# ---------------------------------------------------------------- 窗集合口径
def test_record_windows_drop_transient(v111):
    """index < 4 的瞬态窗不能进集合。"""
    row = {"windows": _windows([0.9, 0.9, 0.9, 0.9, 0.45, 0.46], start=0)}
    rec = v111.record_windows(row)
    assert [w["index"] for w in rec] == [4, 5]
    assert len(rec) == 2


def test_ensemble_stats_ddof_and_range(v111):
    ws = _windows([0.40, 0.50], start=4)
    st = v111.ensemble_stats(ws, "cl_rms")
    assert st["n"] == 2
    assert st["mean"] == pytest.approx(0.45)
    # ddof=1：两点样本 sd = |diff|/sqrt(2)
    assert st["sd"] == pytest.approx(0.1 / 2 ** 0.5)
    assert st["cv_pct"] == pytest.approx(100 * (0.1 / 2 ** 0.5) / 0.45)
    assert st["range_pct"] == pytest.approx(100 * 0.1 / 0.45)


def test_ensemble_stats_missing_key_is_not_zero(v111):
    """缺值必须跳过而不是当 0（否则会把均值拉低造假效应）。"""
    ws = _windows([0.4, 0.5], start=4)
    ws[0]["cl_rms"] = None
    st = v111.ensemble_stats(ws, "cl_rms")
    assert st["n"] == 1
    assert st["mean"] == pytest.approx(0.5)
    assert st["sd"] is None or st["sd"] != st["sd"]  # nan for n=1


# ---------------------------------------------------------------- 判据
def test_verdict_unresolved_when_gap_inside_noise(v111):
    """8D 0.45±0.03 vs 6D 0.47±0.03：差 4% 而噪声 6.7% ⇒ unresolved。"""
    a8 = _arm([0.42, 0.48, 0.42, 0.48, 0.42, 0.48])
    a6 = _arm([0.44, 0.50, 0.44, 0.50, 0.44, 0.50])
    v = v111.noise_aware_verdict(a8, a6)
    assert v["label"] == "single_window_unresolved"
    assert v["gap_pct"] < v["noise_pct"]


def test_verdict_holds_when_gap_beats_twice_noise(v111):
    """8D 0.45±0.005 vs 6D 0.56±0.005：差 20%，噪声 1.1% ⇒ holds。"""
    a8 = _arm([0.445, 0.455, 0.445, 0.455, 0.445, 0.455])
    a6 = _arm([0.555, 0.565, 0.555, 0.565, 0.555, 0.565])
    v = v111.noise_aware_verdict(a8, a6)
    assert v["label"] == "box_effect_holds"
    assert v["gap_over_noise"] > 2.0


def test_verdict_direction_matters(v111):
    """同样是 2 倍噪声的差距，但 8D 更高 ⇒ 不能判 box_effect_holds。"""
    a8 = _arm([0.555, 0.565, 0.555, 0.565, 0.555, 0.565])
    a6 = _arm([0.445, 0.455, 0.445, 0.455, 0.445, 0.455])
    v = v111.noise_aware_verdict(a8, a6)
    assert v["label"] == "weak_or_inconclusive"


def test_verdict_incomplete_on_missing_arm(v111):
    v = v111.noise_aware_verdict({"windows": []}, _arm([0.5] * 6))
    assert v["label"] == "incomplete"


def test_single_point_inside_ensemble_flag(v111):
    """v1.10 的 8D 单点 0.4494 落在 0.44–0.46 集合内 ⇒ inside=True。"""
    a8 = _arm([0.44, 0.46] * 3)
    a6 = _arm([0.55, 0.57] * 3)
    v = v111.noise_aware_verdict(a8, a6)
    assert v["single_point_inside_ensemble"]["8D"] is True
    assert v["single_point_inside_ensemble"]["6D"] is True


# ---------------------------------------------------------------- 首窗硬核对
def test_first_window_crosscheck_flags_mismatch(v111):
    ref = {"cl_rms": 0.4494, "cd_mean": 1.55865, "st": 0.22204}

    def _row(cl):
        w = _windows([cl], start=4, t0=40.0)[0]
        w["cd_mean"], w["st"] = ref["cd_mean"], ref["st"]
        return {"windows": [w]}

    ok = v111.first_window_crosscheck(_row(ref["cl_rms"]), ref)
    assert ok["ok"] is True
    bad = v111.first_window_crosscheck(_row(0.5000), ref)
    assert bad["ok"] is False
    assert bad["cl_rms"]["identical"] is False


def test_first_record_index_matches_protocol(v111):
    """40T 瞬态 / 10T 窗宽 ⇒ 第一个记录窗 index=4、t_start=40T。"""
    assert v111.FIRST_REC_INDEX == 4
    ws = _windows([0.5], start=4, t0=40.0)
    assert v111.record_windows({"windows": ws})[0]["t_start"] == 40.0


def test_late_stats_uses_last_windows(v111):
    ws = _windows([0.40, 0.42, 0.44, 0.46, 0.48, 0.50], start=4, t0=40.0)
    out = v111.late_stats({"windows": ws}, n_late=3)
    assert out["n_windows"] == 3
    assert out["cl_rms"] == pytest.approx((0.46 + 0.48 + 0.50) / 3)
    assert out["t_span"] == [70.0, 100.0]


def test_mmap_backend_bitwise_identical(tmp_path, monkeypatch):
    """LBM_MMAP_DIR 的场数组必须与匿名内存版**逐位**一致（同 dtype/layout）。

    提交额度吃紧时用文件映射跑大 nz；如果它改变了数值，跨轮缓存就不可比。
    """
    import numpy as np
    from lbm.solver3d import Case3D, Solver3D

    case = Case3D(nx=64, ny=20, nz=8, d=8.0, cx_c=20.0, u_in=0.1,
                  re=250.0, sponge_width=8)
    monkeypatch.delenv("LBM_MMAP_DIR", raising=False)
    a = Solver3D(case)
    for _ in range(5):
        a.step()
    monkeypatch.setenv("LBM_MMAP_DIR", str(tmp_path))
    b = Solver3D(case)
    for _ in range(5):
        b.step()
    assert b._mmap is True
    assert np.array_equal(a.f, b.f)
    assert np.array_equal(a.f_new, b.f_new)


# ---------------------------------------------------------------- 只读重试
def test_readonly_retry_recovers(v111):
    """只读诊断失败重试是安全的（不推进动力学），必须能恢复。"""
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise MemoryError("synthetic")
        return 42

    assert v111.v17.readonly_retry(flaky, tries=5, wait_s=0.0) == 42
    assert calls["n"] == 3


def test_readonly_retry_gives_up(v111):
    def boom():
        raise MemoryError("synthetic")

    with pytest.raises(MemoryError):
        v111.v17.readonly_retry(boom, tries=3, wait_s=0.0)


# ---------------------------------------------------------------- 内存闸门
def test_wait_for_commit_returns_when_enough(v111, monkeypatch):
    monkeypatch.setattr(v111, "avail_commit_mb", lambda: 5000.0)
    assert v111.wait_for_commit(1500, timeout_s=1.0, poll_s=0.01) == 5000.0


def test_wait_for_commit_raises_on_timeout(v111, monkeypatch):
    """额度不足时必须 raise，不能带着风险硬跑（v1.11 两次启动崩溃的教训）。"""
    monkeypatch.setattr(v111, "avail_commit_mb", lambda: 100.0)
    with pytest.raises(MemoryError):
        v111.wait_for_commit(1500, timeout_s=0.0, poll_s=0.01)


def test_need_commit_mb_drops_with_mmap(v111, monkeypatch):
    """文件映射后端不占提交额度，闸门阈值必须跟着降，否则白等 30 min。"""
    monkeypatch.delenv("LBM_MMAP_DIR", raising=False)
    assert v111.need_commit_mb(128) > v111.need_commit_mb(96)
    monkeypatch.setenv("LBM_MMAP_DIR", str(ROOT / "results"))
    assert v111.need_commit_mb(128) == 400.0
    assert v111.need_commit_mb(96) == 400.0


# ---------------------------------------------------------------- 求解器缓冲
def test_outlet_buffered_is_bitwise_identical():
    """预分配缓冲版出口边界必须与原始一行写法**逐位**相同。

    v1.7/v1.11 都在 nz=128 的 1.5 MiB 临时量上撞过 MemoryError；把出口
    改成写预分配缓冲可以去掉每步分配，但不能改数值——同协议缓存全部依赖
    逐位可复现，所以这里用 `np.array_equal` 而不是近似比较。
    """
    import numpy as np
    from lbm.solver3d import Case3D, Solver3D

    case = Case3D(nx=64, ny=20, nz=8, d=8.0, cx_c=20.0, u_in=0.1,
                  re=250.0, sponge_width=8)
    sim = Solver3D(case)
    f = sim.f_new
    rng = np.random.default_rng(0)
    f[:, :, -2, :] = rng.random(f[:, :, -2, :].shape)
    f[:, :, -1, :] = rng.random(f[:, :, -1, :].shape)
    old_last = f[:, :, -1, :].copy()
    ref = old_last - case.u_in * (old_last - f[:, :, -2, :])
    sim._apply_outlet()
    assert np.array_equal(f[:, :, -1, :], ref)
    assert sim._out_buf.shape == (case.nz, case.ny, 19)


# ---------------------------------------------------------------- 线上缓存守则
def test_reference_constants_match_v110_json():
    """v1.10 单窗基准必须与仓库内 JSON 一致（改了缓存要同步改常量）。"""
    import json
    p = ROOT / "results" / "v110_boxlength.json"
    if not p.exists():
        pytest.skip("v1.10 汇总缺失")
    d = json.loads(p.read_text(encoding="utf-8"))
    from importlib import import_module
    spec = importlib.util.spec_from_file_location(
        "v111b", ROOT / "scripts" / "20_v111_boxrecheck.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for nz in (96, 128):
        ref = d["points"][str(nz)]
        assert m.V110_REF[nz]["cl_rms"] == pytest.approx(ref["cl_rms"], rel=1e-12)
        assert m.V110_REF[nz]["cd_mean"] == pytest.approx(ref["cd"], rel=1e-12)
        assert m.V110_REF[nz]["st"] == pytest.approx(ref["st"], rel=1e-12)
    assert m.V110_4D_CL == pytest.approx(d["points"]["64"]["cl_rms"], rel=1e-12)


# ---------------------------------------------------------------- v1.13 三档配对
def test_pair_gap_matches_preregistered_rule(v111):
    """gap/CV 判据：>2 separated、≤1 unresolved、其间 marginal；t 不参与判据。"""
    a = {"n": 5, "mean": 0.5216, "sd": 0.0427, "cv_pct": 8.2}
    b = {"n": 5, "mean": 0.5507, "sd": 0.0193, "cv_pct": 3.5}
    p = v111.pair_gap(a, b)
    assert p["ok"] is True
    assert p["gap_pct"] == pytest.approx(100 * (0.5507 - 0.5216) / 0.5507)
    assert p["noise_pct"] == pytest.approx(8.2)
    assert p["gap_over_noise"] < 1.0 and p["label"] == "unresolved"
    assert p["t"] == pytest.approx((0.5507 - 0.5216) /
                                   (0.0427 ** 2 / 5 + 0.0193 ** 2 / 5) ** 0.5)


def test_pair_gap_separated_and_marginal(v111):
    big = {"n": 5, "mean": 0.60, "sd": 0.005, "cv_pct": 0.8}
    small = {"n": 5, "mean": 0.50, "sd": 0.005, "cv_pct": 1.0}
    assert v111.pair_gap(big, small)["label"] == "separated"
    # gap 2.7% vs noise 1.85% ⇒ 比值 1.47，落在 (1,2) 的 marginal 带
    mid = {"n": 5, "mean": 0.5836, "sd": 0.0108, "cv_pct": 1.85}
    assert v111.pair_gap(big, mid)["label"] == "marginal"


def test_pair_gap_refuses_missing_or_no_noise(v111):
    assert v111.pair_gap({"n": 0}, {"n": 5, "mean": 1.0, "sd": 0.1,
                                   "cv_pct": 10.0})["ok"] is False
    assert v111.pair_gap({"n": 5, "mean": 1.0, "sd": 0.1, "cv_pct": None},
                         {"n": 5, "mean": 1.1, "sd": 0.1, "cv_pct": None})["ok"] is False


def test_pairwise_pairs_only_when_both_present(v111):
    ens = {"4D": {"cl_rms": {"n": 5, "mean": 0.54, "sd": 0.02, "cv_pct": 3.7}},
           "8D": {"cl_rms": {"n": 5, "mean": 0.52, "sd": 0.04, "cv_pct": 8.2}}}
    out = v111.pairwise_pairs(ens)
    assert list(out) == ["4D<->8D"]
    assert out["4D<->8D"]["ok"] is True
    assert "6D<->8D" not in out


def test_v110_reference_has_four_d(v111):
    """4D 首窗硬核对基准必须与 v1.10 JSON 一致（v1.13 补 4D 窗集合的前提）。"""
    import json
    d = json.loads((v111.RESULTS / "v110_boxlength.json").read_text(encoding="utf-8"))
    ref = d["points"]["64"]
    assert v111.V110_REF[64]["cl_rms"] == pytest.approx(ref["cl_rms"])
    assert v111.V110_REF[64]["cd_mean"] == pytest.approx(ref["cd"])
    assert v111.NZ_LABEL[64] == "4D"


def test_pairs_overall_label_requires_all_unresolved(v111):
    """联合标签（v1.13）：全 unresolved 才允许说"盒长读不出来"。"""
    u = {"ok": True, "label": "unresolved"}
    assert v111.pairs_overall_label({"a": u, "b": u}) == "all_pairs_unresolved"
    assert v111.pairs_overall_label(
        {"a": u, "b": {"ok": True, "label": "marginal"}}) == "marginal_exists"
    assert v111.pairs_overall_label(
        {"a": u, "b": {"ok": True, "label": "separated"}}) == "separated_exists"
    # 缺档不能算"全 unresolved"
    assert v111.pairs_overall_label({"a": {"ok": False, "why": "缺档"}}) == "incomplete"
    assert v111.pairs_overall_label({}) == "incomplete"
