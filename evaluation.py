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

# Modified by Shumpei Sakuragi, 2026: FID and IS with the Inception network of
# torchmetrics, against the CIFAR-10 training set (statistics cached on disk).

"""Utility functions for computing FID/Inception scores using torchmetrics.

Uses MPS/CUDA acceleration for Inception feature extraction,
with disk caching of real-image features to avoid redundant computation.
"""

import os
import logging
import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.image.fid import FrechetInceptionDistance

import device_utils

logger = logging.getLogger(__name__)

CACHE_DIR = 'assets/stats'
REAL_FEATURES_CACHE = os.path.join(CACHE_DIR, 'cifar10_train_inception_features.npz')


_inception_cache = None

def _get_inception_model():
  """Get the Inception model from torchmetrics FID (cached after first call)."""
  global _inception_cache
  if _inception_cache is None:
    fid = FrechetInceptionDistance(feature=2048)
    _inception_cache = fid.inception
  return _inception_cache


def _extract_features(inception_model, images_uint8, device='cpu', batch_size=128,
                      return_logits=False):
  """Extract Inception pool_3 features, bypassing torchmetrics' uint8 check for MPS.

  Args:
    inception_model: The Inception network from torchmetrics.
    images_uint8: uint8 tensor (N, C, H, W) in [0, 255].
    device: torch device for forward pass.
    batch_size: batch size for feature extraction.
    return_logits: if True, also return logits for IS computation.

  Returns:
    float32 tensor (N, 2048) on CPU.
    If return_logits: tuple (features, logits) where logits is (N, 1008) on CPU.
  """
  model = inception_model.to(device).float().eval()
  all_features = []
  all_logits = [] if return_logits else None

  # Check if the model has an fc layer for logits
  has_fc = return_logits and hasattr(model, 'fc')

  with torch.inference_mode():
    for i in range(0, len(images_uint8), batch_size):
      batch = images_uint8[i:i + batch_size]
      # Replicate torchmetrics/torch-fidelity preprocessing
      x = batch.to(torch.float32)
      x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
      x = (x - 128.0) / 128.0
      x = x.to(device)

      # Forward through Inception layers (bypass uint8 assert in forward())
      x = model.Conv2d_1a_3x3(x)
      x = model.Conv2d_2a_3x3(x)
      x = model.Conv2d_2b_3x3(x)
      x = model.MaxPool_1(x)
      x = model.Conv2d_3b_1x1(x)
      x = model.Conv2d_4a_3x3(x)
      x = model.MaxPool_2(x)
      x = model.Mixed_5b(x)
      x = model.Mixed_5c(x)
      x = model.Mixed_5d(x)
      x = model.Mixed_6a(x)
      x = model.Mixed_6b(x)
      x = model.Mixed_6c(x)
      x = model.Mixed_6d(x)
      x = model.Mixed_6e(x)
      x = model.Mixed_7a(x)
      x = model.Mixed_7b(x)
      x = model.Mixed_7c(x)
      pool_features = F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)

      all_features.append(pool_features.cpu())

      if has_fc:
        logits = model.fc(pool_features)
        all_logits.append(logits.cpu())

      del x, pool_features
      device_utils.synchronize(device)

  # Move Inception back to CPU to free GPU memory for sampling
  model.cpu()
  device_utils.empty_cache(device)
  features = torch.cat(all_features, dim=0)
  del all_features
  if return_logits and has_fc:
    return features, torch.cat(all_logits, dim=0)
  return features


REAL_STATS_CACHE = os.path.join(CACHE_DIR, 'cifar10_train_inception_stats.npz')


def get_real_features(num_images=50000, force_recompute=False):
  """Get Inception features for CIFAR-10 training images, with disk cache.

  Args:
    num_images: number of training images to use (default 50000 = full set).
    force_recompute: if True, ignore cache and recompute.

  Returns:
    float32 tensor (N, 2048).
  """
  if not force_recompute and os.path.exists(REAL_FEATURES_CACHE):
    data = np.load(REAL_FEATURES_CACHE)
    cached_features = torch.from_numpy(data['features'])
    if cached_features.shape[0] >= num_images:
      logger.info(f'Loaded cached real features: {REAL_FEATURES_CACHE} '
                  f'({cached_features.shape[0]} images)')
      return cached_features[:num_images]

  logger.info(f'Computing Inception features for {num_images} CIFAR-10 training images...')
  real_images = load_cifar10_real_images(num_images)
  device = device_utils.get_device()
  logger.info(f'Using {device} for Inception feature extraction')

  inception = _get_inception_model()
  features = _extract_features(inception, real_images, device=device)

  os.makedirs(CACHE_DIR, exist_ok=True)
  np.savez_compressed(REAL_FEATURES_CACHE, features=features.numpy())
  logger.info(f'Cached real features to {REAL_FEATURES_CACHE}')

  return features


def get_real_stats(num_images=50000):
  """Get precomputed (mu, sigma) for real images. Caches to disk.

  Returns (mu, sigma) as float64 tensors. sigma is (2048, 2048).
  This avoids holding 50k x 2048 features in memory during FID computation.
  """
  if os.path.exists(REAL_STATS_CACHE):
    data = np.load(REAL_STATS_CACHE)
    mu = torch.from_numpy(data['mu'])
    sigma = torch.from_numpy(data['sigma'])
    logger.info(f'Loaded cached real stats: {REAL_STATS_CACHE}')
    return mu, sigma

  # Compute from features (only needed once)
  features = get_real_features(num_images)
  features_d = features.double()
  mu = features_d.mean(dim=0)
  sigma = _cov(features_d)
  del features, features_d

  os.makedirs(CACHE_DIR, exist_ok=True)
  np.savez_compressed(REAL_STATS_CACHE, mu=mu.numpy(), sigma=sigma.numpy())
  logger.info(f'Cached real stats to {REAL_STATS_CACHE}')
  return mu, sigma


def _compute_is_from_logits(logits, splits=10):
  """Compute Inception Score from logits without loading a second Inception model.

  Args:
    logits: (N, num_classes) tensor of Inception logits.
    splits: number of splits for IS computation.

  Returns:
    (is_mean, is_std)
  """
  probs = F.softmax(logits, dim=1)
  n = probs.shape[0]
  split_scores = []
  for k in range(splits):
    part = probs[k * (n // splits): (k + 1) * (n // splits)]
    if len(part) == 0:
      continue
    kl = part * (torch.log(part + 1e-10) - torch.log(part.mean(dim=0, keepdim=True) + 1e-10))
    kl_mean = kl.sum(dim=1).mean()
    split_scores.append(torch.exp(kl_mean))
  split_scores = torch.stack(split_scores)
  return float(split_scores.mean()), float(split_scores.std())


def fake_features_and_is(fake_images, device=None):
  """Inception pool features (N, 2048) and IS of uint8 (N, C, H, W) images (one pass).

  Keep the features to get the FID of several sample sets pooled together
  (fid_from_features on the concatenation) without another Inception pass.
  """
  if device is None:
    device = device_utils.get_device()
  result = _extract_features(_get_inception_model(), fake_images, device=device,
                             return_logits=True)
  if not isinstance(result, tuple):  # Inception without fc head: no logits
    return result, float('nan')
  feats, logits = result
  is_mean, _ = _compute_is_from_logits(logits)
  return feats, is_mean


def fid_from_features(real_stats, fake_features):
  """FID between precomputed real stats (mu, sigma) and fake Inception features."""
  mu_r, sigma_r = real_stats
  fake_d = fake_features.double()
  mu_f = fake_d.mean(dim=0)
  sigma_f = _cov(fake_d)
  del fake_d

  diff = mu_r - mu_f

  # Compute Tr(sqrtm(sigma_r @ sigma_f)) correctly.
  # sigma_r @ sigma_f is NOT symmetric, so eigh cannot be applied directly.
  # Instead use: Tr(sqrtm(A B)) = Tr(sqrtm(sqrt(A) B sqrt(A)))
  # where M = sqrt(A) B sqrt(A) IS symmetric PSD -> eigh is valid.
  eigvals_r, eigvecs_r = torch.linalg.eigh(sigma_r)
  eigvals_r = eigvals_r.clamp(min=0)
  sqrt_sigma_r = eigvecs_r @ torch.diag(eigvals_r.sqrt()) @ eigvecs_r.T

  M = sqrt_sigma_r @ sigma_f @ sqrt_sigma_r
  eigvals_m, _ = torch.linalg.eigh(M)
  eigvals_m = eigvals_m.clamp(min=0)

  return float(diff @ diff + torch.trace(sigma_r) + torch.trace(sigma_f)
               - 2.0 * eigvals_m.sqrt().sum())


def _cov(x):
  """Compute covariance matrix of (N, D) tensor."""
  n = x.shape[0]
  mean = x.mean(dim=0, keepdim=True)
  x_centered = x - mean
  return (x_centered.T @ x_centered) / (n - 1)


def load_cifar10_real_images(num_images=50000):
  """Load CIFAR-10 training images as uint8 tensor (N, C, H, W).

  Uses the training set (50,000 images) as the FID reference distribution,
  following the standard protocol (Heusel et al., 2017).
  """
  from torchvision.datasets import CIFAR10
  import torchvision.transforms as T

  dataset = CIFAR10(root='data', train=True, download=True,
                    transform=T.ToTensor())
  n = min(num_images, len(dataset))
  # Preallocate to avoid list+stack double memory
  images = torch.empty(n, 3, 32, 32, dtype=torch.uint8)
  for i in range(n):
    img, _ = dataset[i]
    images[i] = (img * 255).clamp(0, 255).to(torch.uint8)
  return images
