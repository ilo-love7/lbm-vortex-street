"""v1.16 壁面剪切独立核对的纯函数单测。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def v116():
    spec = importlib.util.spec_from_file_location(
        "v116", ROOT / "scripts" / "23_v116_wallshear.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C1, C2 = 0.05, -0.002


def _prof(n=6, c1=C1, c2=C2):
    """u(y) = c1·y + c2·y²，壁面(on-node) y=0 处 u=0。"""
    return np.array([c1 * y + c2 * y * y for y in range(n)], dtype=float)


def test_shear_from_profile_second_order_is_exact(v116):
    """二阶单侧差分对二次剖面精确：τ/ν 必须等于 c1（壁面梯度）。"""
    got = v116.shear_from_profile(_prof(), nu=1.0, order=2)
    assert abs(got - C1) < 1e-12
    got1 = v116.shear_from_profile(_prof(), nu=1.0, order=1)
    assert abs(got1 - _prof()[1]) < 1e-12          # 一阶就是 u1
    # 线性剖面时两者一致（τ 与阶数无关）
    lin = np.array([0.0, 0.03, 0.06, 0.09])
    assert abs(v116.shear_from_profile(lin, 1.0, 2)
               - v116.shear_from_profile(lin, 1.0, 1)) < 1e-12
    # 乘 ν 的线性性
    assert abs(v116.shear_from_profile(_prof(), 2.0, 2) - 2.0 * C1) < 1e-12


def test_shear_from_profile_rejects_short_and_bad_order(v116):
    with pytest.raises(ValueError):
        v116.shear_from_profile([0.0, 0.1], nu=1.0)
    with pytest.raises(ValueError):
        v116.shear_from_profile(_prof(), nu=1.0, order=3)


def test_shear_field_symmetric_gives_equal_walls(v116):
    """上下对称的剖面 ⇒ 两壁 τ 相同；剖面越靠壁越慢 ⇒ τ>0。"""
    ny, nx = 80, 12
    uxy = np.zeros((ny, nx))
    for y in range(ny):
        yy = min(y, ny - 1 - y)
        uxy[y, :] = C1 * yy + C2 * yy * yy
    low, up = v116.shear_field(uxy, nu=1.0)
    assert low.shape == (nx,) and up.shape == (nx,)
    assert np.allclose(low, up, atol=1e-12)
    assert abs(low.mean() - C1) < 1e-12

    with pytest.raises(ValueError):
        v116.shear_field(np.zeros((ny, nx, 3)))
    with pytest.raises(ValueError):
        v116.shear_field(np.zeros((3, nx)))


def test_shear_field_asymmetric_flags_direction(v116):
    """上壁更慢（梯度更陡）⇒ 上壁 τ 更大；这是判"上下不对称"的依据。"""
    ny, nx = 80, 8
    uxy = np.zeros((ny, nx))
    for y in range(ny):
        yy = min(y, ny - 1 - y)
        c1 = C1 if y <= ny // 2 else C1 * 2.0
        uxy[y, :] = c1 * yy + C2 * yy * yy
    low, up = v116.shear_field(uxy, nu=1.0)
    assert up.mean() > low.mean() * 1.5


def test_skin_friction_definition_and_zero_speed(v116):
    tau = np.array([1e-5, 2e-5, 3e-5])
    uc = np.array([0.1, 0.2, 0.0])
    cf = v116.skin_friction(tau, uc)
    assert abs(cf[0] - 1e-5 / (0.5 * 0.01)) < 1e-12
    assert abs(cf[1] - 2e-5 / (0.5 * 0.04)) < 1e-12
    assert not np.isfinite(cf[2])                   # U=0 不参与（不许给 0 或 inf）


def test_momentum_residual_closes_on_constructed_solution(v116):
    """构造解：θ 线性增长、U 常数 ⇒ dθ/dx = Cf/2，残差必须到机器精度。"""
    xs = np.linspace(0, 100, 6)
    dthdx = 0.001
    th = 1.0 + dthdx * xs
    ds = np.full_like(xs, 2.0)
    uc = np.full_like(xs, 0.1)
    tw = np.full_like(xs, 2.0 * dthdx * 0.5 * 0.1 ** 2)
    mom = v116.momentum_residual(xs, th, ds, uc, tw)
    assert mom["rel_median"] < 1e-9
    assert len(mom["segments"]) == 5

    # τ 翻倍 ⇒ 残差显著（这正是"两通道不一致"的样子）
    mom2 = v116.momentum_residual(xs, th, ds, uc, tw * 2.0)
    assert mom2["rel_median"] > 0.1

    # 有压力梯度时：dU/dx>0 会把 RHS 拉低；构造 Cf/2 = dθ/dx + (θ+δ*)/U·dU/dx
    duc = 0.0004
    uc2 = 0.1 + duc * xs
    dthdx2 = 0.0008
    th2 = 1.0 + dthdx2 * xs
    rhs_target = dthdx2
    cf_half = rhs_target + (th2 + ds) / uc2 * duc
    tw2 = 2.0 * cf_half * 0.5 * uc2 ** 2
    mom3 = v116.momentum_residual(xs, th2, ds, uc2, tw2)
    # 段中点近似（θ/δ*/U 取两端平均）带来 ~0.2% 离散误差，不是实现错误；
    # 真实数据上这个误差会叠加采样噪声，所以核对容差本身不能比它更紧。
    assert mom3["rel_median"] < 1e-2


def test_momentum_residual_rejects_bad_input(v116):
    xs = np.linspace(0, 100, 6)
    v = np.ones(6)
    with pytest.raises(ValueError):
        v116.momentum_residual(xs, v, v[:-1], v, v)     # 长度不一致
    with pytest.raises(ValueError):
        v116.momentum_residual(xs[:2], v[:2], v[:2], v[:2], v[:2])   # 少于 3 站
    with pytest.raises(ValueError):
        v116.momentum_residual(np.array([0., 10., 5., 20., 30., 40.]),
                               v, v, v, v)              # x 非单调


def test_shear_verdict_three_labels(v116):
    assert v116.shear_verdict({"rel_median": 0.05})["label"] == \
        "two_channels_consistent"
    assert v116.shear_verdict({"rel_median": 0.35})["label"] == "marginal"
    assert v116.shear_verdict({"rel_median": 2.0})["label"] == \
        "inconsistent_do_not_use"
    assert v116.shear_verdict({"rel_median": float("nan")})["label"] == \
        "insufficient"


def test_total_friction_integrates_both_walls(v116):
    """常数 τ 的梯形积分：total = 2·τ·L（两壁）。"""
    x = np.arange(0.0, 320.0)
    tau = np.full_like(x, 1e-4)
    tot = v116.total_friction(tau, x)
    assert abs(tot["one_wall"] - 1e-4 * 319.0) < 1e-12
    assert abs(tot["total"] - 2 * 1e-4 * 319.0) < 1e-12
    assert abs(tot["span_lu"] - 319.0) < 1e-12


def test_drop_cylinder_segments_removes_only_cylinder_span(v116):
    """圆柱段（70–90）必须剔除：那段有体积力与势流急加速，动量积分不成立。"""
    segs = [{"x_mid": x, "rel": r} for x, r in
            [(20, 0.05), (40, 0.06), (60, 0.08), (80, 9.0), (100, 0.07),
             (120, 0.05)]]
    mom = {"segments": segs, "rel_median": 0.08, "rel_max": 9.0}
    kept = v116.drop_cylinder_segments(mom)
    assert kept["dropped"] == 1
    assert all(not (70 <= s["x_mid"] <= 90) for s in kept["segments"])
    # 剔除后中位数不再被坏段污染
    assert kept["rel_median"] < 0.1
    assert kept["rel_max"] < 0.1
    # 全被剔掉时不许抛异常，返回 nan（判 insufficient）
    only = {"segments": [{"x_mid": 80.0, "rel": 1.0}]}
    got = v116.drop_cylinder_segments(only)
    assert got["dropped"] == 1 and not (got["rel_median"] == got["rel_median"])


def test_station_grid_avoids_outlet_sponge(v116):
    """站点必须止于 sponge（nx-32=288）之前，否则剖面被海绵层改写。"""
    assert max(v116.X_STATIONS) < 288
    assert min(v116.X_STATIONS) > 0
    assert list(v116.X_STATIONS) == sorted(v116.X_STATIONS)
