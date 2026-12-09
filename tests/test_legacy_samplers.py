"""legacy_samplers.py is a frozen record of the paper's samplers: it was
checked bitwise against the code of the paper's runs. These pinned values
catch any later edit to it."""
import pytest
import torch

import legacy_samplers
import sde_lib


def _analytic_score_fn(sde, model, train=False, continuous=False):
    def score_fn(x, t):
        return -x + 0.5 * torch.sin(x) * (1.0 + t.reshape(-1, *([1] * (x.dim() - 1))))
    return score_fn


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setattr(legacy_samplers.mutils, 'get_score_fn', _analytic_score_fn)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


SHAPE = (4, 3, 8, 8)
# (sum, sum of |x|) of the output for seed 5
PINNED = {
    ('em', 1): (45.21132787277024, 996.244144785866),
    ('em', 2): (45.26346377069546, 997.0956890156494),
    ('nv', 1): (-20.42739897838277, 955.6557973314095),
    ('nv', 2): (-20.425540580627512, 955.5822340231091),
}


def _run(kind, table):
    cpu = torch.device('cpu')
    torch.manual_seed(5)
    if kind == 'em':
        return legacy_samplers.get_paper_em_sampler(
            sde_lib.VPSDE(0.1, 20, N=30), SHAPE, lambda x: x, cpu, table)(None)
    return legacy_samplers.get_paper_nv_rk3_sampler(
        sde_lib.VPSDE(0.1, 20, N=1000), SHAPE, lambda x: x, cpu, 5, table)(None)


@pytest.mark.parametrize('kind,table', list(PINNED))
def test_output_is_unchanged(kind, table):
    x, nfe = _run(kind, table)
    assert nfe == {'em': 30, 'nv': 30 + (table == 2)}[kind]
    s, a = PINNED[(kind, table)]
    assert x.sum().item() == pytest.approx(s, rel=1e-12)
    assert x.abs().sum().item() == pytest.approx(a, rel=1e-12)

