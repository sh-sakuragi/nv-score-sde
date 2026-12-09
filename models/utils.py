# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified by Shumpei Sakuragi, 2026: the score function is reduced to the
# continuous-time VP SDE; helpers for other SDEs and the ODE sampler removed.

"""All functions and modules related to model definition.
"""

import torch
import sde_lib
import numpy as np


_MODELS = {}


def register_model(cls=None, *, name=None):
  """A decorator for registering model classes."""

  def _register(cls):
    if name is None:
      local_name = cls.__name__
    else:
      local_name = name
    if local_name in _MODELS:
      raise ValueError(f'Already registered model with name: {local_name}')
    _MODELS[local_name] = cls
    return cls

  if cls is None:
    return _register
  else:
    return _register(cls)


def get_model(name):
  return _MODELS[name]


def get_sigmas(config):
  """Get sigmas --- the set of noise levels for SMLD from config files.
  Args:
    config: A ConfigDict object parsed from the config file
  Returns:
    sigmas: a jax numpy arrary of noise levels
  """
  sigmas = np.exp(
    np.linspace(np.log(config.model.sigma_max), np.log(config.model.sigma_min), config.model.num_scales))

  return sigmas


def create_model(config):
  """Create the score model. Only wraps in DataParallel for multi-GPU CUDA."""
  model_name = config.model.name
  score_model = get_model(model_name)(config)
  score_model = score_model.to(config.device)
  if (config.device.type == 'cuda' and torch.cuda.device_count() > 1):
    score_model = torch.nn.DataParallel(score_model)
  return score_model


def get_model_fn(model, train=False):
  """Create a function to give the output of the score-based model.

  Args:
    model: The score model.
    train: `True` for training and `False` for evaluation.

  Returns:
    A model function.
  """

  def model_fn(x, labels):
    if not train:
      model.eval()
      return model(x, labels)
    else:
      model.train()
      return model(x, labels)

  return model_fn


def get_score_fn(sde, model, train=False, continuous=True):
  """The score s(x, t) of a network trained on the continuous-time VP SDE.

  The network takes t * 999 and predicts -sigma(t) s(x, t), with
  sigma(t) = sqrt(1 - exp(2 log_mean_coeff(t))) the std of x_t | x_0.
  """
  if not isinstance(sde, sde_lib.VPSDE):
    raise NotImplementedError(f"SDE class {sde.__class__.__name__} not supported.")
  if not continuous:
    raise NotImplementedError("only continuous-time score networks are supported")
  model_fn = get_model_fn(model, train=train)
  _beta_diff = sde.beta_1 - sde.beta_0
  _beta_0 = sde.beta_0

  def score_fn(x, t):
    labels = t * 999
    score = model_fn(x, labels)
    log_mean_coeff = -0.25 * t ** 2 * _beta_diff - 0.5 * t * _beta_0
    std = torch.sqrt(1. - torch.exp(2. * log_mean_coeff))
    return -score / std[:, None, None, None]

  return score_fn
