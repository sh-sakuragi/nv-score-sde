"""Device abstraction utilities for cross-platform support (CUDA / MPS / CPU)."""

import torch
import numpy as np
import logging

logger = logging.getLogger(__name__)


def get_device(preference='auto'):
  """Select the best available device.

  Priority: CUDA > MPS > CPU (when preference='auto').

  Args:
    preference: 'auto', 'cuda', 'mps', 'cpu', or a full device string like 'cuda:1'.

  Returns:
    torch.device
  """
  if preference == 'auto':
    if torch.cuda.is_available():
      return torch.device('cuda')
    elif torch.backends.mps.is_available():
      return torch.device('mps')
    else:
      return torch.device('cpu')
  return torch.device(preference)


def set_seed(seed, device=None):
  """Set random seed for reproducibility across all backends.

  Args:
    seed: integer seed value.
    device: torch.device (optional). If None, seeds all available backends.
  """
  torch.manual_seed(seed)
  np.random.seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def synchronize(device=None):
  """Synchronize device operations (needed for accurate timing and memory safety).

  Args:
    device: torch.device or None. Infers type from device.type.
  """
  if device is None:
    return
  dev_type = device.type if hasattr(device, 'type') else str(device)
  if dev_type == 'mps':
    torch.mps.synchronize()
  elif dev_type == 'cuda':
    torch.cuda.synchronize(device)


def empty_cache(device=None):
  """Clear device memory cache.

  Args:
    device: torch.device or None.
  """
  if device is None:
    return
  dev_type = device.type if hasattr(device, 'type') else str(device)
  if dev_type == 'mps':
    torch.mps.empty_cache()
  elif dev_type == 'cuda':
    torch.cuda.empty_cache()
