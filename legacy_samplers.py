"""Frozen record of the four samplers behind the paper's Tables 1 and 2.

The paper (STODY 2026 workshop, camera-ready) compares EM and NV-RK3 on
CIFAR-10 VPSDE under two terminal protocols. This module keeps, for each of
the four (sampler, table) pairs, exactly the sampling that produced the
published numbers, copied from the code of the paper's runs and checked
bitwise against it. It is a record, not a tool: do not change it, and do not
use it for new experiments.
New work uses sampling.py, whose samplers stop at t = eps after complete
steps and take terminal in {'none', 'tweedie'} only.

  Table 1, EM  -- Song et al.'s PC sampler, Euler-Maruyama, no corrector.
                  Grid linspace(T, eps, N), step 1/N; the N-th step starts at
                  t = eps and is drift-only (noise_removal), so it ends past eps.
  Table 1, NV  -- Algorithm 1: Strang ABA with RK3 half-steps; the diffusion
                  sub-step of the last iteration is skipped (formally weak
                  order one, as the paper states in Sec. 3).
  Table 2, EM  -- as Table 1, but the N-th step is replaced by the Tweedie map
                  x + sigma(eps)^2 s(x, eps) at t = eps (same NFE).
  Table 2, NV  -- as Table 1 (last diffusion skipped) followed by the Tweedie
                  map at t = eps (NFE + 1). The paper describes this as the
                  Tweedie step "in place of" the reference terminal handling,
                  but the code kept the skipped diffusion: the Tweedie map is
                  applied to a state that already lacks the last step's noise.
                  Found 2026-12-07; the published Table 2 NV column is this.
"""
import numpy as np
import torch

import sde_lib
from models import utils as mutils

PAPER_TABLES = (1, 2)


def _tweedie(sde, score_fn, x, vec_t):
  dummy = torch.zeros(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype)
  _, std = sde.marginal_prob(dummy, vec_t)
  std = std.reshape(-1, *([1] * (x.dim() - 1)))
  return x + std ** 2 * score_fn(x, vec_t)


def _check_table(table):
  if table not in PAPER_TABLES:
    raise ValueError(f"table must be 1 or 2, got {table!r}")


def get_paper_em_sampler(sde, shape, inverse_scaler, device, table, eps=1e-3):
  """EM of the paper; NFE = sde.N. Returns fn(model) -> (samples, nfe)."""
  _check_table(table)

  def sampler(model):
    score_fn = mutils.get_score_fn(sde, model, train=False, continuous=True)
    rsde = sde.reverse(score_fn, probability_flow=False)
    with torch.inference_mode():
      x = sde.prior_sampling(shape).to(device)
      timesteps = torch.linspace(sde.T, eps, sde.N, device=device)
      vec_t = torch.empty(shape[0], device=device)
      for i in range(sde.N):
        vec_t.fill_(timesteps[i].item())
        if table == 2 and i == sde.N - 1:
          x_mean = _tweedie(sde, score_fn, x, vec_t)
          x = x_mean
        else:
          dt = -1. / rsde.N
          z = torch.randn_like(x)
          drift, diffusion = rsde.sde(x, vec_t)
          x_mean = x + drift * dt
          x = x_mean + diffusion[:, None, None, None] * np.sqrt(-dt) * z
      return inverse_scaler(x_mean), sde.N

  return sampler


def get_paper_nv_rk3_sampler(sde, shape, inverse_scaler, device, n_steps, table,
                             eps=1e-3):
  """NV-RK3 of the paper (Algorithm 1); NFE = 6 n_steps (+1 for table 2)."""
  _check_table(table)
  use_vpsde_shortcut = isinstance(sde, sde_lib.VPSDE)

  def sampler(model, z=None):
    score_fn = mutils.get_score_fn(sde, model, train=False, continuous=True)
    batch_size = shape[0]
    with torch.inference_mode():
      x = sde.prior_sampling(shape).to(device) if z is None else z
      timesteps = torch.linspace(sde.T, eps, n_steps + 1, device=device)
      vec_t = torch.empty(batch_size, device=device)
      nfe = 0

      def drift(curr_x, curr_t):
        vec_t.fill_(curr_t)
        score = score_fn(curr_x, vec_t)
        if use_vpsde_shortcut:
          beta_t = sde.beta_0 + curr_t * (sde.beta_1 - sde.beta_0)
          return -0.5 * beta_t * curr_x - beta_t * score
        drift_fwd, diff_fwd = sde.sde(curr_x, vec_t)
        g_sq = diff_fwd.reshape(-1, *([1] * (curr_x.dim() - 1))) ** 2
        return drift_fwd - g_sq * score

      def rk3(x_start, t_start, h):
        k1 = drift(x_start, t_start)
        k2 = drift(x_start + 0.5 * h * k1, t_start + 0.5 * h)
        k3 = drift(x_start - h * k1 + 2.0 * h * k2, t_start + h)
        return x_start + (h / 6.0) * (k1 + 4.0 * k2 + k3)

      for i in range(n_steps):
        t_curr, t_next = timesteps[i], timesteps[i + 1]
        dt = t_curr - t_next
        t_mid = t_curr - dt / 2.0
        x = rk3(x, t_curr, -dt / 2.0)
        nfe += 3
        if i != n_steps - 1:                     # Algorithm 1, line 5
          if use_vpsde_shortcut:
            g = torch.sqrt(sde.beta_0 + t_mid * (sde.beta_1 - sde.beta_0))
          else:
            vec_t.fill_(t_mid)
            _, diff_mid = sde.sde(x, vec_t)
            g = diff_mid.reshape(-1, *([1] * (x.dim() - 1)))
          x = x + g * torch.sqrt(dt) * torch.randn_like(x)
        x = rk3(x, t_mid, -dt / 2.0)
        nfe += 3

      if table == 2:
        vec_t.fill_(eps)
        x = _tweedie(sde, score_fn, x, vec_t)
        nfe += 1
      return inverse_scaler(x), nfe

  return sampler
