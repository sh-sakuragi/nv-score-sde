"""The samplers we compare (sampling.py): NFE accounting, weak order on
Gaussian data with the exact score (tests/gaussian_exact.py: exact output
variance, no Monte Carlo), and the structure of the merged and BAB schemes."""
import math

import pytest
import torch

import gaussian_exact
import sampling
import sde_lib

CPU = torch.device('cpu')
SDE = sde_lib.VPSDE(beta_min=0.1, beta_max=20, N=1000)
EPS = gaussian_exact.EPS


@pytest.fixture
def float64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


@pytest.fixture
def analytic_score(monkeypatch):
    """Bounded, nonlinear, time-dependent score."""
    def factory(sde, model, train=False, continuous=False):
        def score_fn(x, t):
            return -x + 0.5 * torch.sin(x) * (1.0 + t.reshape(-1, *([1] * (x.dim() - 1))))
        return score_fn
    monkeypatch.setattr(sampling.mutils, 'get_score_fn', factory)


def make(name, n, terminal='none', sde=SDE):
    """Sampler factory: shape -> fn(model, z=None)."""
    kw = dict(n_steps=n, eps=EPS, terminal=terminal)
    return {
        'em': lambda shape: sampling.get_em_sampler(sde, shape, lambda x: x, CPU, **kw),
        'aba': lambda shape: sampling.get_nv_rk3_sampler(sde, shape, lambda x: x, CPU, **kw),
        'merged': lambda shape: sampling.get_nv_rk3_sampler(
            sde, shape, lambda x: x, CPU, merge_drift=True, **kw),
        'bab': lambda shape: sampling.get_bab_rk3_sampler(sde, shape, lambda x: x, CPU, **kw),
        'rbab_gl': lambda shape: sampling.get_bab_rk3_sampler(
            sde, shape, lambda x: x, CPU, measure='gl', **kw),
        'raba_gl': lambda shape: sampling.get_raba_rk3_sampler(
            sde, shape, lambda x: x, CPU, measure='gl', **kw),
        'raba_half': lambda shape: sampling.get_raba_rk3_sampler(
            sde, shape, lambda x: x, CPU, measure='half', **kw),
    }[name]


# ── NFE: what the comparisons are matched on ─────────────────────────────────

@pytest.mark.usefixtures('analytic_score')
@pytest.mark.parametrize('name, n, nfe', [
    ('em', 7, 7), ('aba', 5, 30), ('merged', 5, 18), ('bab', 6, 18), ('rbab_gl', 6, 18),
    ('raba_gl', 5, 18)])
@pytest.mark.parametrize('terminal', ['none', 'tweedie'])
def test_nfe(name, n, nfe, terminal):
    x, got = make(name, n, terminal)((4, 3, 4, 4))(None)
    assert got == nfe + (terminal == 'tweedie')
    assert x.shape == (4, 3, 4, 4) and torch.isfinite(x).all()


def test_terminal_must_be_none_or_tweedie():
    with pytest.raises(ValueError):
        make('aba', 5, 'skip_noise')((4, 3, 4, 4))


# ── weak order on Gaussian data ─────────────────────────────────────────────

def _var_errors(name, terminal, target, monkeypatch, ns):
    out = []
    for n in ns:
        with monkeypatch.context() as m:
            out.append(gaussian_exact.output_variance(make(name, n, terminal), m, sampling) - target)
    return out


@pytest.mark.parametrize('name', ['aba', 'merged', 'bab'])
@pytest.mark.parametrize('terminal', ['none', 'tweedie'])
def test_splittings_are_weak_order_two(name, terminal, monkeypatch, float64):
    """Complete steps to eps, then Tweedie once (terminal='tweedie'). Applying
    it after skipping the last diffusion, as the paper's Table 2 NV did, gives
    an O(h) bias instead."""
    target = (gaussian_exact.tweedie_var(SDE) if terminal == 'tweedie'
              else gaussian_exact.var_t(SDE, torch.tensor(EPS)).item())
    e = _var_errors(name, terminal, target, monkeypatch, (24, 48, 96))
    assert abs(e[0]) > 1e-5, e
    assert e[0] / e[1] > 3.0, e
    assert e[1] / e[2] > 3.4, e


def test_em_is_weak_order_one(monkeypatch, float64):
    e = _var_errors('em', 'none', gaussian_exact.var_t(SDE, torch.tensor(EPS)).item(),
                    monkeypatch, (96, 192))
    assert 1.6 < e[0] / e[1] < 2.6, e


# ── merged = ABA with adjacent drift half-steps composed ────────────────────

@pytest.mark.usefixtures('analytic_score')
def test_merged_equals_aba_for_one_step(float64):
    z = torch.randn(4, 3, 4, 4)
    torch.manual_seed(0)
    a, _ = make('aba', 1)(z.shape)(None, z=z.clone())
    torch.manual_seed(0)
    b, _ = make('merged', 1)(z.shape)(None, z=z.clone())
    torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


@pytest.mark.usefixtures('analytic_score')
def test_merged_pathwise_gap_to_aba_is_third_order(float64):
    """Same Brownian increments: n merges of O(h^4) each."""
    shape = (512, 3, 4, 4)
    torch.manual_seed(123)
    z = torch.randn(shape)
    gaps = []
    for n in (16, 32, 64):
        torch.manual_seed(7)
        a, _ = make('aba', n)(shape)(None, z=z.clone())
        torch.manual_seed(7)
        b, _ = make('merged', n)(shape)(None, z=z.clone())
        gaps.append((a - b).abs().mean().item())
    assert gaps[0] / gaps[1] > 6.0 and gaps[1] / gaps[2] > 6.0, gaps


# ── BAB: the split point s and the merged diffusion widths ──────────────────

def test_bab_measures():
    torch.manual_seed(0)
    s = sampling.sample_bab_s('gl', 2000, 500, CPU).double()
    assert torch.allclose((s - 0.5).abs(), torch.full_like(s, 0.5 / math.sqrt(3.0)))
    for k, moment in ((1, 1 / 2), (2, 1 / 3), (3, 1 / 4)):   # Gauss-Legendre: exact to degree 3
        assert abs((s ** k).mean().item() - moment) < 2e-3
    u = sampling.sample_bab_s('uniform', 1000, 100, CPU)
    assert u.min() >= 0 and u.max() <= 1 and abs((u ** 2).mean().item() - 1 / 3) < 5e-3
    assert torch.all(sampling.sample_bab_s('half', 3, 5, CPU) == 0.5)


def test_bab_noise_widths_merge_adjacent_pieces():
    s = torch.tensor([[0.2, 0.5], [0.7, 0.1], [0.4, 0.9]])
    h = torch.tensor([0.3, 0.2, 0.1])
    expected = torch.stack([s[0] * h[0], (1 - s[0]) * h[0] + s[1] * h[1],
                            (1 - s[1]) * h[1] + s[2] * h[2], (1 - s[2]) * h[2]])
    torch.testing.assert_close(sampling.bab_noise_widths(s, h), expected)


@pytest.mark.usefixtures('analytic_score')
def test_bab_measure_only_moves_the_noise(monkeypatch):
    """With the noise zeroed every measure runs the same n RK3 blocks."""
    z = torch.randn(4, 3, 4, 4)
    monkeypatch.setattr(torch, 'randn_like', lambda x: torch.zeros_like(x))
    out = [make(m, 5)(z.shape)(None, z=z.clone())[0] for m in ('bab', 'rbab_gl')]
    torch.testing.assert_close(out[0], out[1], rtol=0, atol=0)


# ── RABA: randomized ABA with the drift merged across steps ─────────────────

@pytest.mark.usefixtures('analytic_score')
def test_raba_with_s_half_is_the_merged_aba(float64):
    z = torch.randn(4, 3, 4, 4)
    torch.manual_seed(0)
    a, _ = make('merged', 6)(z.shape)(None, z=z.clone())
    torch.manual_seed(0)
    b, _ = make('raba_half', 6)(z.shape)(None, z=z.clone())
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.usefixtures('analytic_score')
def test_raba_samples_follow_their_own_jump_times(monkeypatch, float64):
    """In a batch, sample i runs exactly what a batch of one with its s does."""
    n, z = 4, torch.randn(1, 3, 4, 4).repeat(3, 1, 1, 1)
    s = torch.tensor([[0.2, 0.5, 0.8], [0.7, 0.3, 0.5], [0.4, 0.9, 0.1], [0.6, 0.2, 0.3]])
    monkeypatch.setattr(torch, 'randn_like', lambda x: torch.ones_like(x))
    monkeypatch.setattr(sampling, 'sample_bab_s', lambda m, k, b, d: s[:, cols])
    cols = slice(None)
    batch, _ = make('raba_gl', n)(z.shape)(None, z=z.clone())
    for i in range(3):
        cols = slice(i, i + 1)
        one, _ = make('raba_gl', n)(z[:1].shape)(None, z=z[:1].clone())
        torch.testing.assert_close(batch[i:i + 1], one, rtol=0, atol=1e-12)
    assert not torch.allclose(batch[0], batch[1])
