"""generate_samples in compare_samplers: both terminals from one set of
trajectories (keep_none, --none-out-dir) and the reseeding of resumed batches."""
import numpy as np
import pytest
import torch

import sampling
import sde_lib


@pytest.fixture
def run(cs, monkeypatch):
    def factory(sde, model, train=False, continuous=False):
        def score_fn(x, t):
            return -x + 0.5 * torch.sin(x) * (1.0 + t.reshape(-1, *([1] * (x.dim() - 1))))
        return score_fn
    monkeypatch.setattr(sampling.mutils, 'get_score_fn', factory)
    # keep the samples as floats, so that equal means equal before rounding to uint8
    monkeypatch.setattr(cs, '_to_uint8', lambda s: s.permute(0, 2, 3, 1).cpu().numpy())

    def go(method, terminal, torch_seed=0, **kw):
        torch.manual_seed(torch_seed)
        sde = sde_lib.VPSDE(beta_min=0.1, beta_max=20, N=4)
        return cs.generate_samples(None, method, sde, lambda x: (x + 1) / 2, torch.device('cpu'),
                                   4, num_samples=4, batch_size=2, terminal=terminal, **kw)
    return go


@pytest.mark.parametrize('method', ['em', 'nv_rk3', 'nv_rk3_merged', 'nv_bab_rk3', 'rbab_rk3_gl'])
def test_keep_none_gives_both_terminals_of_one_trajectory(run, method):
    tw, nfe, _, none = run(method, 'tweedie', keep_none=True)
    tw_ref, nfe_ref, _, _ = run(method, 'tweedie')
    none_ref, _, _, no_none = run(method, 'none')
    assert np.array_equal(tw, tw_ref) and np.array_equal(none, none_ref)
    assert nfe == nfe_ref and no_none is None
    assert not np.array_equal(tw, none)


def test_keep_none_needs_tweedie(run):
    with pytest.raises(ValueError):
        run('nv_rk3', 'none', keep_none=True)


def test_resumed_batches_depend_on_the_run_seed(run, tmp_path):
    """Resumed batches of seed runs k and j must not repeat each other."""
    path = tmp_path / 'x.partial.npz'
    z = np.zeros((2, 32, 32, 3), np.float32)
    np.savez(path, samples=z, samples_none=z, actual_nfe=np.int64(25), elapsed=np.float64(1.0))
    a, b, c = (run('nv_rk3', 'tweedie', keep_none=True, partial_path=str(path), seed=seed)
               for seed in (42, 42, 1042))
    assert np.array_equal(a[0][:2], z) and np.array_equal(a[3][:2], z)  # the partial is kept
    assert np.array_equal(a[0], b[0])
    assert not np.array_equal(a[0][2:], c[0][2:])
