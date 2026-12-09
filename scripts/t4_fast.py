"""How the score network is run: fp32 (eager or compiled), or the fp16 fast path.

The fast path was written for Turing (T4, sm_75): fp16 tensor cores (~65
TFLOPS) vs ~8 TFLOPS fp32, no bf16/TF32/FP8. So it is native fp16 end to end,
laid out for tensor cores:

  precision     'fp32' | 'amp' (autocast, per-op casts, GroupNorm in fp32)
                | 'fp16' (weights + activations in half, no per-op casts)
  channels_last NHWC activations/weights: cuDNN tensor-core convs without
                NCHW<->NHWC transposes; NIN's permute becomes a free view
  sdpa          attention via F.scaled_dot_product_attention (mem-efficient
                kernel on sm_75) instead of einsum + softmax
  resample      naive up/down-sampling via F.interpolate / F.avg_pool2d
                (bit-identical maths, but keeps channels_last)
  compile       torch.compile (Inductor) to fuse GroupNorm/SiLU/add chains

The sampler state, noise and solver updates stay fp32: the wrapper casts the
input in and the score out. The model files are untouched -- patches are
applied per instance (attention) or only while the fast path is built
(resampling), so the eager model is unaffected unless opted in.

resolve_backend / wrap_score_model pick how compare_samplers.py runs the
network: by default on CUDA it is fp32 + compile (exact maths, no fp16).
"""

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import layerspp
from models import up_or_down_sampling


def _attn_forward_sdpa(self, x):
    B, C, H, W = x.shape
    h = self.GroupNorm_0(x)
    q = self.NIN_0(h).reshape(B, C, H * W).transpose(1, 2)[:, None]
    k = self.NIN_1(h).reshape(B, C, H * W).transpose(1, 2)[:, None]
    v = self.NIN_2(h).reshape(B, C, H * W).transpose(1, 2)[:, None]
    # default scale is 1/sqrt(C), as in the original einsum version
    h = F.scaled_dot_product_attention(q, k, v)
    h = h[:, 0].transpose(1, 2).reshape(B, C, H, W)
    h = self.NIN_3(h)
    if not self.skip_rescale:
        return x + h
    return (x + h) / (2. ** 0.5)


def _naive_upsample_2d(x, factor=2):
    return F.interpolate(x, scale_factor=factor, mode='nearest')


def _naive_downsample_2d(x, factor=2):
    return F.avg_pool2d(x, factor, stride=factor)


def patch_resampling():
    """Swap the reshape-based naive resamplers for layout-preserving ones.

    Same values (nearest repeat / 2x2 mean); applied module-wide because the
    ResNet blocks call them as module functions."""
    up_or_down_sampling.naive_upsample_2d = _naive_upsample_2d
    up_or_down_sampling.naive_downsample_2d = _naive_downsample_2d


def _cast_input_to_weight_dtype(module, args):
    x = args[0]
    if x.dtype != module.weight.dtype:
        return (x.to(module.weight.dtype),) + tuple(args[1:])
    return None


class FastScoreModel(nn.Module):
    """Wraps the score network; forward(x, t) takes/returns fp32 NCHW."""

    def __init__(self, model, precision='fp16', channels_last=True, sdpa=True,
                 resample=True, compile=False, compile_mode='max-autotune-no-cudagraphs'):
        super().__init__()
        assert precision in ('fp32', 'amp', 'fp16')
        self.precision = precision
        self.channels_last = channels_last
        self.config = dict(precision=precision, channels_last=channels_last,
                           sdpa=sdpa, resample=resample, compile=compile)

        if resample:
            patch_resampling()
        if sdpa:
            for m in model.modules():
                if isinstance(m, layerspp.AttnBlockpp):
                    m.forward = types.MethodType(_attn_forward_sdpa, m)
        if precision == 'fp16':
            model = model.half()
            # the sinusoidal time embedding is built in fp32 inside forward()
            for m in model.modules():
                if isinstance(m, nn.Linear):
                    m.register_forward_pre_hook(_cast_input_to_weight_dtype)
        if channels_last:
            model = model.to(memory_format=torch.channels_last)
        self.model = model.eval()
        self.net = torch.compile(self.model, mode=compile_mode) if compile else self.model

    def forward(self, x, t):
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        if self.precision == 'fp16':
            out = self.net(x.half(), t)
        elif self.precision == 'amp':
            with torch.autocast('cuda', dtype=torch.float16):
                out = self.net(x, t)
        else:
            out = self.net(x, t)
        return out.float().contiguous()


def resolve_backend(device, fast=False, no_compile=False):
    """How the score network is run.

    'compile' (default on CUDA): fp32 + torch.compile. Same maths as the eager
      model: Inductor only fuses/reorders ops (float reassociation, ~1e-6), SDPA
      and the layout-preserving resamplers are exact rewrites. Convs keep
      PyTorch's default precision (cuDNN TF32 on sm_80+, true fp32 on T4), as
      every earlier "fp32" run did.
    'eager': the original model as is (MPS/CPU, or --no-compile).
    'fast': fp16, for sampler-vs-sampler comparisons (the poster); the score
      differs from fp32 by 4e-4 to 2e-3 in relative error.
    """
    if fast:
        return 'fast'
    if no_compile or torch.device(device).type != 'cuda':
        return 'eager'
    return 'compile'


def wrap_score_model(score_model, backend):
    if backend == 'eager':
        return score_model
    torch.backends.cudnn.benchmark = True
    if backend == 'fast':
        return FastScoreModel(score_model, precision='fp16', channels_last=True,
                              sdpa=True, resample=True, compile=True)
    if backend == 'compile':
        # Pin the precision every earlier fp32 run used (PyTorch defaults):
        # TF32 for cuDNN convs, full fp32 for matmuls.
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        return FastScoreModel(score_model, precision='fp32', channels_last=False,
                              sdpa=True, resample=True, compile=True)
    raise ValueError(f"unknown backend {backend!r}")


def environment_id(arch, backend):
    """What network the samples come from: architecture + how it is run."""
    return f'{arch}:{backend}'


# environments whose maths is the paper's fp32 network; they may share a results file
PAPER_ENVS = {'ddpmpp:compile', 'ddpmpp:eager'}


PAPER_TERMINALS = ('paper_table1', 'paper_table2')


def check_terminal(prev_rows, terminal):
    """Refuse to mix terminal protocols in one results file."""
    bad = {r.get('terminal') for r in prev_rows} - {terminal}
    if bad:
        raise SystemExit(f"results.json here holds rows with terminal {sorted(bad)}, "
                         f"this run is {terminal!r}: use a separate --out-dir")


def check_environment(prev_rows, env):
    """Refuse to add rows of one network environment to a results file that
    holds another: resume, preserved and pooled rows would mix them."""
    found = {r.get('env') for r in prev_rows}
    if env in PAPER_ENVS:
        bad = found - PAPER_ENVS
    else:
        bad = found - {env}
    if bad:
        raise SystemExit(f"results.json here holds rows from environment(s) {sorted(bad)}, "
                         f"this run is {env!r}: use a separate --out-dir")
