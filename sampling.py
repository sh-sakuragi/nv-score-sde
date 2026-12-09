# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified by Shumpei Sakuragi, 2026: Song et al.'s predictor-corrector and
# probability-flow ODE samplers were replaced by the Euler-Maruyama and
# Ninomiya-Victoir / Strang splitting samplers below.

"""Samplers for the reverse-time VP SDE.

Every sampler here integrates from t = T to t = eps in complete steps on the
grid linspace(T, eps, n_steps + 1) and returns the state at t = eps, then the
terminal map: 'none' (return it) or 'tweedie' (x + sigma(eps)^2 s(x, eps),
+1 NFE). The paper's samplers, which end differently, are in legacy_samplers.py.
"""
import torch
import numpy as np

import sde_lib
from models import utils as mutils


def tweedie_denoise(sde, score_fn, x, vec_t):
  """Tweedie estimate E[x_0 | x_t] = x + sigma(t)^2 * score(x, t) (1 NFE).

  Valid for the VP SDE, whose marginal x_t | x_0 is Gaussian with std sigma(t)
  given by sde.marginal_prob. (Without the 1/alpha(t) of the exact Tweedie
  estimate; at t = 1e-3 that factor is 1 - 5.5e-5.)
  """
  # marginal_prob broadcasts over a 4-D dummy; only the (B,) std is needed,
  # so this stays shape-agnostic for x of any rank.
  dummy = torch.zeros(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype)
  _, std = sde.marginal_prob(dummy, vec_t)
  std = std.reshape(-1, *([1] * (x.dim() - 1)))
  return x + std ** 2 * score_fn(x, vec_t)


BAB_MEASURES = ('gl', 'uniform', 'half')


def sample_bab_s(measure, n_steps, batch_size, device):
  """Split points s_k of the randomized BAB scheme, one per step and sample.

  Drawn once up front, shape (n_steps, batch_size). All three measures have
  E[s] = 1/2; 'gl' (two-point Gauss-Legendre, s = 1/2 +- 1/(2 sqrt 3)) and
  'uniform' also have E[s^2] = 1/3, which cancels [B, [B, A]] in the local
  error; 'half' (s = 1/2) is the deterministic Strang BAB.
  """
  if measure == 'half':
    return torch.full((n_steps, batch_size), 0.5, device=device)
  if measure == 'uniform':
    return torch.rand(n_steps, batch_size, device=device)
  if measure == 'gl':
    sign = torch.randint(0, 2, (n_steps, batch_size), device=device) * 2 - 1
    return 0.5 + sign * (0.5 / np.sqrt(3.0))
  raise ValueError(f"measure must be one of {BAB_MEASURES}, got {measure!r}")


def bab_noise_widths(s, h):
  """Widths w_0..w_n of the diffusion blocks at the grid points t_0..t_n.

  Step k is B(s_k h_k) A(h_k) B((1 - s_k) h_k); the two diffusion pieces that
  meet at t_k act at the same frozen time and commute, so they merge exactly:
    w_0 = s_0 h_0,  w_k = (1 - s_{k-1}) h_{k-1} + s_k h_k,  w_n = (1 - s_{n-1}) h_{n-1}.
  s: (n, B); h: (n,) step sizes. Returns (n + 1, B); each column sums to sum(h).
  """
  h = h.reshape(-1, 1).to(s.dtype)
  w = torch.zeros(s.shape[0] + 1, s.shape[1], dtype=s.dtype, device=s.device)
  w[:-1] += s * h
  w[1:] += (1 - s) * h
  return w


TERMINALS = ('none', 'tweedie')


def _check_terminal(terminal):
  if terminal not in TERMINALS:
    raise ValueError(f"terminal must be one of {TERMINALS}, got {terminal!r}")


def _vp_g(sde, t):
  return torch.sqrt(sde.beta_0 + t * (sde.beta_1 - sde.beta_0))


def get_em_sampler(sde, shape, inverse_scaler, device, n_steps, eps=1e-3,
                   terminal='none'):
  """Euler-Maruyama for the reverse SDE: n_steps NFE (+1 for Tweedie).

  Grid linspace(T, eps, n_steps + 1) with step h = (T - eps) / n_steps; every
  step is complete (drift and noise), so the state returned is at t = eps.
  terminal: 'none' returns it; 'tweedie' applies x + sigma(eps)^2 s(x, eps).
  (The paper's EM, Song et al.'s PC sampler with noise_removal, is kept in
  legacy_samplers.py.)
  """
  _check_terminal(terminal)

  def em_sampler(model, z=None):
    score_fn = mutils.get_score_fn(sde, model, train=False, continuous=True)
    rsde = sde.reverse(score_fn, probability_flow=False)
    with torch.inference_mode():
      x = sde.prior_sampling(shape).to(device) if z is None else z
      timesteps = torch.linspace(sde.T, eps, n_steps + 1, device=device)
      vec_t = torch.empty(shape[0], device=device)
      for i in range(n_steps):
        h = timesteps[i] - timesteps[i + 1]
        vec_t.fill_(timesteps[i])
        drift, diffusion = rsde.sde(x, vec_t)
        g = diffusion.reshape(-1, *([1] * (x.dim() - 1)))
        x = x - drift * h + g * torch.sqrt(h) * torch.randn_like(x)
      nfe = n_steps
      if terminal == 'tweedie':
        vec_t.fill_(eps)
        x = tweedie_denoise(sde, score_fn, x, vec_t)
        nfe += 1
      return inverse_scaler(x), nfe

  return em_sampler


def _nv_rk3_sampler_impl(sde, shape, inverse_scaler, device, n_steps, eps,
                          terminal='none', merge_drift=False, bab_measure=None,
                          raba_measure=None):
  """Shared implementation of the RK3 splitting samplers (ABA, merged, BAB, RABA).

  The diffusion vector fields of the reverse SDE commute ([V_i, V_j] = 0), so
  the Ninomiya-Victoir scheme degenerates to the plain Strang splitting:
    x_{n+1} = Phi^{V0}_{dt/2} o Phi^{V1}_{dt} o Phi^{V0}_{dt/2}(x_n)

  where V0 is the reverse-SDE drift (solved with RK3) and V1 is diffusion.

  For the reverse VP SDE:
    drift V0(x, t) = -1/2 * beta(t) * x - beta(t) * score(x, t)
    diffusion: dX = sqrt(beta(t)) * dW

  RK3 (Kutta's 3rd-order method) is sufficient for the NV scheme's
  2nd-order weak convergence (Ninomiya-Victoir, 2008).

  Every step is complete, so the state returned is the scheme's state at
  t = eps. (The paper's Algorithm 1, which skips the last diffusion, is kept in
  legacy_samplers.py.)

  Args:
    terminal: 'none' returns the t = eps state; 'tweedie' applies
      x + sigma(eps)^2 * score(x, eps) to it (+1 NFE).
    merge_drift: If True, merge the trailing V0(dt/2) of each step with the
      leading V0(dt/2) of the next into a single RK3 step of size dt: adjacent
      drift flows compose exactly (no RK stage is reused, so this is not FSAL).
      Drift is integrated over T -> m_0 -> ... -> m_{n-1} -> eps
      with noise injected at the step midpoints m_i: n + 1 RK3 calls, i.e.
      3n + 3 NFE instead of 6n. Weak order 2 is preserved.
    bab_measure: if set, the BAB form B(s h) A(h) B((1 - s) h); see
      get_bab_rk3_sampler.
    raba_measure: if set, the randomized ABA form A(s h) B(h) A((1 - s) h) with
      adjacent drift pieces merged; see get_raba_rk3_sampler.
  """
  _check_terminal(terminal)
  if not isinstance(sde, sde_lib.VPSDE):
    raise NotImplementedError("the splitting samplers are written for the VP SDE")
  if sum(o is not None and o is not False for o in (bab_measure, merge_drift, raba_measure)) > 1:
    raise ValueError("merge_drift, bab_measure and raba_measure are different schemes")

  def nv_sampler(model, z=None):
    score_fn = mutils.get_score_fn(sde, model, train=False, continuous=True)
    batch_size = shape[0]

    with torch.inference_mode():
      x = sde.prior_sampling(shape).to(device) if z is None else z

      timesteps = torch.linspace(sde.T, eps, n_steps + 1, device=device)
      vec_t = torch.empty(batch_size, device=device)
      nfe = 0

      def get_reverse_drift(curr_x, curr_t):
        """Compute the reverse-SDE drift: f_rev(x,t) = f(x,t) - g(t)^2 * score(x,t)."""
        vec_t.fill_(curr_t)
        score = score_fn(curr_x, vec_t)
        beta_t = sde.beta_0 + curr_t * (sde.beta_1 - sde.beta_0)
        return -0.5 * beta_t * curr_x - beta_t * score

      def rk3_step(x_start, t_start, h):
        """Kutta's 3rd-order RK integration of the drift ODE from t_start to t_start + h."""
        k1 = get_reverse_drift(x_start, t_start)
        k2 = get_reverse_drift(x_start + 0.5 * h * k1, t_start + 0.5 * h)
        k3 = get_reverse_drift(x_start - h * k1 + 2.0 * h * k2, t_start + h)
        return x_start + (h / 6.0) * (k1 + 4.0 * k2 + k3)

      def diffusion_step(x_in, t_mid, dt):
        """Diffusion V1(dt): x += g(t_mid) * sqrt(dt) * noise (0 NFE)."""
        g = _vp_g(sde, t_mid)
        sqrt_dt = torch.sqrt(dt)
        if sqrt_dt.dim() == 1:  # per-sample widths (randomized BAB)
          sqrt_dt = sqrt_dt.reshape(-1, *([1] * (x_in.dim() - 1)))
        noise = torch.randn_like(x_in)
        return x_in + g * sqrt_dt * noise

      def bcast(v):
        return v.reshape(-1, *([1] * (x.dim() - 1)))

      def get_reverse_drift_ps(curr_x, t):
        """Reverse-SDE drift at per-sample times t (B,)."""
        score = score_fn(curr_x, t)
        beta_t = bcast(sde.beta_0 + t * (sde.beta_1 - sde.beta_0))
        return -0.5 * beta_t * curr_x - beta_t * score

      def rk3_step_ps(x_start, t_start, h):
        """rk3_step with per-sample start times and widths (B,)."""
        hb = bcast(h)
        k1 = get_reverse_drift_ps(x_start, t_start)
        k2 = get_reverse_drift_ps(x_start + 0.5 * hb * k1, t_start + 0.5 * h)
        k3 = get_reverse_drift_ps(x_start - hb * k1 + 2.0 * hb * k2, t_start + h)
        return x_start + (hb / 6.0) * (k1 + 4.0 * k2 + k3)

      if raba_measure is not None:
        # A(s_k h) B(h) A((1 - s_k) h) per step, adjacent A pieces merged: the
        # drift runs T -> j_0 -> ... -> j_{n-1} -> eps with the noise of width
        # h_k injected at the jump times j_k = t_k - s_k h_k (per sample), with
        # g frozen at j_k. n + 1 RK3 blocks; s = 1/2 is the merged ABA.
        s = sample_bab_s(raba_measure, n_steps, batch_size, device).to(x.dtype)
        t_prev = torch.full((batch_size,), float(timesteps[0]), device=device, dtype=x.dtype)
        for i in range(n_steps):
          dt = timesteps[i] - timesteps[i + 1]
          t_jump = timesteps[i] - s[i] * dt
          x = rk3_step_ps(x, t_prev, t_jump - t_prev)
          nfe += 3
          g = _vp_g(sde, t_jump)
          x = x + bcast(g) * torch.sqrt(dt) * torch.randn_like(x)
          t_prev = t_jump
        x = rk3_step_ps(x, t_prev, timesteps[-1] - t_prev)
        nfe += 3
      elif bab_measure is not None:
        # B(s_k h) A(h) B((1 - s_k) h) per step, adjacent B pieces merged at
        # the grid points; one RK3 block of width h per step.
        h = timesteps[:-1] - timesteps[1:]
        widths = bab_noise_widths(
            sample_bab_s(bab_measure, n_steps, batch_size, device), h).to(x.dtype)
        for i in range(n_steps):
          x = diffusion_step(x, timesteps[i], widths[i])
          x = rk3_step(x, timesteps[i], -h[i])
          nfe += 3
        x = diffusion_step(x, timesteps[-1], widths[-1])
      elif merge_drift:
        # Same Strang composition with adjacent drift half-steps merged:
        # V0(dt/2) V1 V0(dt) V1 ... V0(dt) V1 V0(dt/2)
        t_prev = timesteps[0]
        for i in range(n_steps):
          dt = timesteps[i] - timesteps[i + 1]
          t_mid = timesteps[i] - dt / 2.0
          x = rk3_step(x, t_prev, t_mid - t_prev)
          nfe += 3
          x = diffusion_step(x, t_mid, dt)
          t_prev = t_mid
        x = rk3_step(x, t_prev, timesteps[-1] - t_prev)
        nfe += 3
      else:
        for i in range(n_steps):
          dt = timesteps[i] - timesteps[i + 1]  # positive (going from T to eps)
          t_mid = timesteps[i] - dt / 2.0
          x = rk3_step(x, timesteps[i], -dt / 2.0)   # V0(dt/2)
          x = diffusion_step(x, t_mid, dt)           # V1(dt)
          x = rk3_step(x, t_mid, -dt / 2.0)          # V0(dt/2)
          nfe += 6

      if terminal == 'tweedie':
        vec_t.fill_(eps)
        x = tweedie_denoise(sde, score_fn, x, vec_t)
        nfe += 1

      return inverse_scaler(x), nfe

  return nv_sampler


def get_nv_rk3_sampler(sde, shape, inverse_scaler, device, n_steps=50, eps=1e-3,
                       terminal='none', merge_drift=False):
  """NV sampler with Gaussian noise. See _nv_rk3_sampler_impl for details."""
  return _nv_rk3_sampler_impl(sde, shape, inverse_scaler, device, n_steps, eps,
                              terminal=terminal,
                              merge_drift=merge_drift)


def get_bab_rk3_sampler(sde, shape, inverse_scaler, device, n_steps=50, eps=1e-3,
                        measure='half', terminal='none'):
  """BAB splitting with RK3 for the drift: 3 NFE per step.

  Each step is B(s h) A(h) B((1 - s) h) with A the drift ODE (one RK3 block of
  width h) and B the 0-NFE diffusion; s ~ `measure` (see sample_bab_s) is drawn
  per step and per sample. The chain starts with B(s_0 h) at t = T and ends
  with B((1 - s_{n-1}) h) at t = eps.
    measure='half' (s = 1/2): the Strang BAB splitting, the BAB form of the
      NV scheme (method nv_bab_rk3). Local error -h^3/24 [B, [B, A]]
      + h^3/12 [A, [A, B]].
    measure='gl' / 'uniform': randomized BAB. Averaging over s with E[s] = 1/2,
      E[s^2] = 1/3 makes the local error h^3/12 [A, [A, B]] + O(h^4):
      [B, [B, A]] cancels at no NFE cost. Not a Strang splitting (Q_h is a
      mixture over s).
  """
  return _nv_rk3_sampler_impl(sde, shape, inverse_scaler, device, n_steps, eps,
                              terminal=terminal,
                              bab_measure=measure)



def get_raba_rk3_sampler(sde, shape, inverse_scaler, device, n_steps=50, eps=1e-3,
                         measure='gl', terminal='none'):
  """Randomized ABA splitting with RK3 for the drift: 3 n_steps + 3 NFE.

  Each step is A(s h) B(h) A((1 - s) h), s ~ `measure` (see sample_bab_s) drawn
  per step and per sample; adjacent drift pieces merge exactly, so the drift is
  one RK3 block per interval between consecutive jump times j_k = t_k - s_k h_k
  (n + 1 blocks, the same NFE as the merged ABA), and the noise of width h_k is
  injected at j_k with g frozen there.
    measure='half' (s = 1/2): the merged ABA (nv_rk3_merged).
    measure='gl' / 'uniform': E[s] = 1/2, E[s^2] = 1/3 cancels [A, [A, B]]; the
      local error is h^3/12 [B, [B, A]] + O(h^4). The network is evaluated at
      per-sample times.
  """
  return _nv_rk3_sampler_impl(sde, shape, inverse_scaler, device, n_steps, eps,
                              terminal=terminal, raba_measure=measure)
