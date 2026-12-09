# Adapted from yang-song/score_sde_pytorch (Apache-2.0). Modified by Shumpei
# Sakuragi, 2026: loads the network and EMA weights only (no optimizer state),
# and fails on a missing checkpoint instead of returning random weights.
import os

import torch


def _strip_module_prefix(state_dict):
  """Strip 'module.' prefix from DataParallel state dict keys."""
  return {k.removeprefix('module.'): v for k, v in state_dict.items()}


def _add_module_prefix(state_dict):
  """Add 'module.' prefix to state dict keys for DataParallel models."""
  return {f'module.{k}' if not k.startswith('module.') else k: v
          for k, v in state_dict.items()}


def _match_state_dict(checkpoint_sd, model):
  """Match checkpoint state dict keys to model, handling module. prefix mismatch."""
  model_keys = set(model.state_dict().keys())
  ckpt_keys = set(checkpoint_sd.keys())

  if ckpt_keys <= model_keys:
    return checkpoint_sd

  stripped = _strip_module_prefix(checkpoint_sd)
  if set(stripped.keys()) <= model_keys:
    return stripped

  prefixed = _add_module_prefix(checkpoint_sd)
  if set(prefixed.keys()) <= model_keys:
    return prefixed

  # Fallback: return as-is and let strict=False handle it
  return checkpoint_sd


def restore_checkpoint(ckpt_path, model, ema):
  """Load a checkpoint of Song et al. into model and ema; returns its step."""
  if not os.path.exists(ckpt_path):
    raise FileNotFoundError(
        f"No checkpoint at {ckpt_path}. Download it as described in README.md "
        f"(Checkpoints), or pass --ckpt.")
  loaded = torch.load(ckpt_path, map_location='cpu')
  model.load_state_dict(_match_state_dict(loaded['model'], model), strict=False)
  ema.load_state_dict(loaded['ema'])
  return loaded['step']
