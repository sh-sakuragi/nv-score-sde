"""Exact output variance of a sampler on Gaussian data, without Monte Carlo.

Data N(0, sigma0^2) in VP: the score is exact and affine, so every sampler here
is linear in (x_T, noise). Feeding orthogonal +-1 Hadamard columns instead of
Gaussians makes the sample variance equal the exact output variance.
"""
import torch

SIGMA0 = 0.3
EPS = 1e-3
N = 256


def var_t(sde, t):
    """Var of x_t: m^2 sigma0^2 + 1 - m^2."""
    m2 = torch.exp(-0.5 * t ** 2 * (sde.beta_1 - sde.beta_0) - t * sde.beta_0)
    return m2 * SIGMA0 ** 2 + 1.0 - m2


def tweedie_var(sde):
    """Var of the Tweedie estimate x + sigma^2 s(x) for x ~ p_eps: (m^2 sigma0^2)^2 / v."""
    t = torch.tensor(EPS)
    m2 = torch.exp(-0.5 * t ** 2 * (sde.beta_1 - sde.beta_0) - t * sde.beta_0)
    return ((m2 * SIGMA0 ** 2) ** 2 / var_t(sde, t)).item()


def exact_score_fn(sde, model, train=False, continuous=False):
    def score_fn(x, t):
        return -x / var_t(sde, t).reshape(-1, *([1] * (x.dim() - 1)))
    return score_fn


def output_variance(make_sampler, monkeypatch, sampling_module):
    """make_sampler(shape) -> fn(model, z=...) ; returns the exact Var of its output."""
    H = torch.ones(1, 1)
    while H.shape[0] < N:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    cols = iter(range(1, N))                  # column 0 is constant: not zero-mean
    monkeypatch.setattr(sampling_module.mutils, 'get_score_fn', exact_score_fn)
    monkeypatch.setattr(torch, 'randn_like',
                        lambda x: H[:, next(cols)].reshape(x.shape).to(x.dtype))
    z = H[:, next(cols)].reshape(N, 1, 1, 1)
    x, _ = make_sampler((N, 1, 1, 1))(None, z=z)
    return ((x ** 2).mean() - x.mean() ** 2).item()
