import numpy as np
import pytest
from conftest import tone

from audioshield.budget import (
    Budget,
    crest_factor,
    fit_delta_np,
    project_alternating,
    project_hybrid,
    sigma_from_snr,
    snr_percentiles,
)
from audioshield.metrics.quality import rms, snr_db

N = 80_000


def _setup(snr=30.0, crest=3.0):
    x = tone(300, dur=N / 16000)
    return x, Budget(snr, rms(x), crest, N)


def test_budget_math():
    b = Budget(30.0, 0.05, 3.0, 160_000)
    assert b.sigma == pytest.approx(0.05 * 10 ** (-1.5))
    assert b.linf == pytest.approx(3 * b.sigma)
    assert b.l2_radius == pytest.approx(b.sigma * 400.0)
    assert Budget.from_dict(b.to_dict()) == b
    assert sigma_from_snr(0.1, 20) == pytest.approx(0.01)


@pytest.mark.parametrize("snr", [20, 30, 40])
@pytest.mark.parametrize("scale", [3, 10, 100])
def test_hybrid_hits_snr_target_and_caps(snr, scale):
    x, b = _setup(snr)
    d = (np.random.default_rng(0).standard_normal(N) * scale * b.sigma).astype(np.float32)
    z = project_hybrid(d, b.l2_radius, b.linf)
    assert snr_db(x, x + z) == pytest.approx(snr, abs=0.05)          # spec: +-0.5 dB, we get ~exact
    assert np.abs(z).max() <= b.linf * (1 + 1e-6)
    assert crest_factor(z) <= b.crest_max + 1e-3


def test_hybrid_identity_inside_budget_and_idempotent():
    _, b = _setup()
    d = (np.random.default_rng(1).standard_normal(N) * 0.2 * b.sigma).astype(np.float32)
    np.testing.assert_array_equal(project_hybrid(d, b.l2_radius, b.linf), d)
    big = (np.random.default_rng(2).standard_normal(N) * 10 * b.sigma).astype(np.float32)
    z = project_hybrid(big, b.l2_radius, b.linf)
    np.testing.assert_allclose(project_hybrid(z, b.l2_radius, b.linf), z, rtol=1e-4, atol=1e-9)


def test_exact_projection_beats_scale_then_clip():
    """One huge spike + moderate floor: scale-then-clip leaves the L2 budget mostly unused."""
    x, b = _setup(30.0, 3.0)
    d = np.full(N, 2 * b.sigma, np.float32)
    d[0] = 1000 * b.sigma
    exact = project_hybrid(d, b.l2_radius, b.linf)
    alt = project_alternating(d, b.l2_radius, b.linf)
    assert snr_db(x, x + exact) == pytest.approx(30.0, abs=0.1)
    assert snr_db(x, x + alt) > 30.0 + 3.0                           # slack: SNR overshoots
    assert np.linalg.norm(d - exact) <= np.linalg.norm(d - alt) + 1e-6   # exact is the nearest point
    assert np.abs(exact).max() <= b.linf * (1 + 1e-6) and np.abs(alt).max() <= b.linf * (1 + 1e-6)


def test_infeasible_cap_saturates_box_without_error():
    x, b = _setup(30.0, 0.5)                                         # c = 0.5 sigma < sigma: cannot reach the sphere
    d = (np.random.default_rng(3).standard_normal(N) * 10 * b.sigma).astype(np.float32)
    z = project_hybrid(d, b.l2_radius, b.linf)
    assert np.abs(z).max() <= b.linf * (1 + 1e-6)
    assert snr_db(x, x + z) > 30.0 + 5.9                            # 20log10(2) = 6.02 dB headroom


def test_sign_saturated_delta():
    x, b = _setup()
    d = (np.random.default_rng(4).choice([-1.0, 1.0], N) * 50 * b.sigma).astype(np.float32)
    z = project_hybrid(d, b.l2_radius, b.linf)
    assert snr_db(x, x + z) == pytest.approx(30.0, abs=0.05)
    assert crest_factor(z) == pytest.approx(1.0, abs=1e-3)           # flat: |z_i| all equal


def test_zero_and_zero_radius():
    z = np.zeros(100, np.float32)
    np.testing.assert_array_equal(project_hybrid(z, 1.0, 1.0), z)
    d = np.ones(100, np.float32)
    assert np.abs(project_hybrid(d, 0.0, 1.0)).max() < 1e-9


def test_fit_delta_np_shift_tile_crop():
    d = np.arange(10, dtype=np.float32)
    np.testing.assert_array_equal(fit_delta_np(d, 4, 0), [0, 1, 2, 3])
    np.testing.assert_array_equal(fit_delta_np(d, 4, 3), [7, 8, 9, 0])          # circular shift
    np.testing.assert_array_equal(fit_delta_np(d, 25, 0)[:12], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1])
    assert len(fit_delta_np(d, 25, 5)) == 25


def test_snr_distribution_tracks_clip_rms():
    """Budget fixed at the median RMS: a clip 2x quieter gets 6 dB less SNR, 2x louder 6 dB more."""
    b = Budget(30.0, 0.1, 3.0, N)
    snrs = [20 * np.log10(r / b.sigma) for r in (0.05, 0.1, 0.2)]
    p = snr_percentiles(snrs)
    assert p["p50"] == pytest.approx(30.0, abs=1e-6)
    assert p["p0"] == pytest.approx(30.0 - 6.02, abs=0.01) and p["p100"] == pytest.approx(30.0 + 6.02, abs=0.01)
