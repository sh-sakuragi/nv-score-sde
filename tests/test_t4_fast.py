"""The fast inference path must compute the same function as the original
NCSN++ forward: SDPA attention, layout-preserving resampling and
channels_last only change kernels, not maths (checked in fp32 on CPU)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from configs.vp.cifar10_ddpmpp_continuous import get_config
from models import ncsnpp  # noqa: F401  (registers the model)
from models import utils as mutils
from models import up_or_down_sampling
import t4_fast


@pytest.fixture
def small_model():
    config = get_config()
    config.device = torch.device('cpu')
    config.model.nf = 32
    config.model.ch_mult = (1, 2)
    config.model.num_res_blocks = 1
    config.model.dropout = 0.0
    torch.manual_seed(0)
    model = mutils.create_model(config).eval()
    # init_scale=0 zeroes the attention output projection; randomise every
    # parameter so the attention path actually contributes
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model


@pytest.fixture(autouse=True)
def restore_resampling(monkeypatch):
    # FastScoreModel(resample=True) patches these module functions globally
    monkeypatch.setattr(up_or_down_sampling, 'naive_upsample_2d', up_or_down_sampling.naive_upsample_2d)
    monkeypatch.setattr(up_or_down_sampling, 'naive_downsample_2d', up_or_down_sampling.naive_downsample_2d)


def _inputs():
    torch.manual_seed(1)
    return torch.randn(3, 3, 32, 32), torch.tensor([999.0, 500.0, 1.0])


@pytest.mark.parametrize('kw', [
    dict(channels_last=False, sdpa=True, resample=False),
    dict(channels_last=False, sdpa=False, resample=True),
    dict(channels_last=True, sdpa=True, resample=True),
])
def test_fast_path_matches_original_fp32(small_model, kw):
    import copy
    x, t = _inputs()
    with torch.no_grad():
        ref = small_model(x, t)
        fast = t4_fast.FastScoreModel(copy.deepcopy(small_model), precision='fp32', **kw)
        out = fast(x, t)
    assert ref.abs().max() > 0
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    assert out.dtype == torch.float32 and out.is_contiguous()


def test_fp32_compile_matches_original(small_model):
    """compare_samplers' default CUDA backend (fp32 + torch.compile) must
    compute the same function as the eager model; Inductor only reorders ops."""
    import copy
    x, t = _inputs()
    with torch.no_grad():
        ref = small_model(x, t)
        fast = t4_fast.FastScoreModel(copy.deepcopy(small_model), precision='fp32',
                                      channels_last=False, sdpa=True, resample=True,
                                      compile=True, compile_mode='default')
        out = fast(x, t)
        out2 = fast(x, t)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out2, out, rtol=0, atol=0)


def test_resampling_replacements_are_exact():
    x = torch.randn(2, 4, 8, 8)
    torch.testing.assert_close(t4_fast._naive_upsample_2d(x), up_or_down_sampling.naive_upsample_2d(x),
                               rtol=0, atol=0)
    torch.testing.assert_close(t4_fast._naive_downsample_2d(x), up_or_down_sampling.naive_downsample_2d(x),
                               rtol=1e-6, atol=1e-6)
