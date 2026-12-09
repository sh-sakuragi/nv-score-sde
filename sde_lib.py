# Adapted from yang-song/score_sde_pytorch (Apache-2.0). Modified by Shumpei
# Sakuragi, 2026: reduced to the VP SDE and its reverse-time SDE; the subVP and
# VE SDEs and the discretizations of the PC samplers were removed.
"""The VP SDE of Song et al. and its reverse-time SDE."""
import abc
import torch


class SDE(abc.ABC):
  """SDE abstract class. Functions are designed for a mini-batch of inputs."""

  def __init__(self, N):
    """N: number of discretization time steps (used by the paper's EM)."""
    super().__init__()
    self.N = N

  @property
  @abc.abstractmethod
  def T(self):
    """End time of the SDE."""

  @abc.abstractmethod
  def sde(self, x, t):
    """Drift f(x, t) and diffusion g(t)."""

  @abc.abstractmethod
  def marginal_prob(self, x, t):
    """Mean and std of the marginal x_t | x_0."""

  @abc.abstractmethod
  def prior_sampling(self, shape):
    """One sample from the prior p_T."""

  def reverse(self, score_fn, probability_flow=False):
    """The reverse-time SDE (or, with probability_flow, the probability flow ODE)."""
    N = self.N
    T = self.T
    sde_fn = self.sde

    class RSDE(self.__class__):
      def __init__(self):
        self.N = N
        self.probability_flow = probability_flow

      @property
      def T(self):
        return T

      def sde(self, x, t):
        drift, diffusion = sde_fn(x, t)
        score = score_fn(x, t)
        drift = drift - diffusion[:, None, None, None] ** 2 * score * (0.5 if self.probability_flow else 1.)
        diffusion = 0. if self.probability_flow else diffusion
        return drift, diffusion

    return RSDE()


class VPSDE(SDE):
  def __init__(self, beta_min=0.1, beta_max=20, N=1000):
    """Variance Preserving SDE: beta(t) = beta_min + t (beta_max - beta_min) on [0, 1]."""
    super().__init__(N)
    self.beta_0 = beta_min
    self.beta_1 = beta_max

  @property
  def T(self):
    return 1

  def sde(self, x, t):
    beta_t = self.beta_0 + t * (self.beta_1 - self.beta_0)
    drift = -0.5 * beta_t[:, None, None, None] * x
    diffusion = torch.sqrt(beta_t)
    return drift, diffusion

  def marginal_prob(self, x, t):
    log_mean_coeff = -0.25 * t ** 2 * (self.beta_1 - self.beta_0) - 0.5 * t * self.beta_0
    mean = torch.exp(log_mean_coeff[:, None, None, None]) * x
    std = torch.sqrt(1. - torch.exp(2. * log_mean_coeff))
    return mean, std

  def prior_sampling(self, shape):
    return torch.randn(*shape)
