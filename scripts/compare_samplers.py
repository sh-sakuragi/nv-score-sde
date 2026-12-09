"""FID of the reverse-SDE samplers at equal NFE (CIFAR-10, VP SDE).

Methods and their cost in NFE (score evaluations per sample) at n steps:
  em             Euler-Maruyama, n
  nv_rk3         NV = Strang ABA, RK3 drift half-steps, 6n
  nv_rk3_merged  ABA with adjacent drift flows merged, 3n + 3
  nv_bab_rk3     BAB (Strang, s = 1/2) with adjacent noise merged, 3n
  rbab_rk3_gl    BAB with a random split point s = 1/2 +- 1/(2 sqrt 3), 3n
  raba_rk3_gl    ABA-merged with the same random split point, 3n + 3

--terminal is required: 'none' and 'tweedie' for the samplers of sampling.py,
or 'paper_table1' / 'paper_table2' for the paper's EM and NV-RK3, kept
exactly as published in legacy_samplers.py. One results directory holds one
network environment and one terminal.

Usage (from the repository root):
  python scripts/compare_samplers.py --terminal paper_table1 --dry-run
  python scripts/compare_samplers.py --terminal paper_table1 --num_samples 50000 --batch_size 250
  python scripts/compare_samplers.py --terminal tweedie --none-out-dir runs/none \\
      --arch ddpm --fast --methods em nv_rk3 --nfe 30 42 48 60 72 90 150 210 \\
      --num_samples 10000 --batch_size 500 --seeds 0 1 2
  python scripts/compare_samplers.py --terminal none --quick-test
"""

import os
import gc
import sys
import time

# Allow imports from project root when running from scripts/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv
import json
import signal
import argparse
import logging
import tempfile

import numpy as np
import torch

import device_utils

from models import ddpm, ncsnpp  # noqa: F401  (register the models)
from models import utils as mutils
from models.ema import ExponentialMovingAverage
import evaluation
import sampling
import sde_lib
from utils import restore_checkpoint
from t4_fast import (PAPER_TERMINALS, check_environment, check_terminal,
                     environment_id, resolve_backend, wrap_score_model)
import legacy_samplers

# ── Logging setup ──

def _setup_logging(out_dir):
    """Configure logging to both console and file."""
    log_path = os.path.join(out_dir, 'comparison.log')
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(log_path, mode='a'),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=handlers,
        force=True,
    )
    return logging.getLogger(__name__)


# ── Signal handling ──

_shutdown_requested = False

def _signal_handler(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    sig_name = signal.Signals(signum).name
    logging.getLogger(__name__).warning(
        f"Received {sig_name}. Will stop after current experiment completes. "
        f"Re-run with --resume to continue."
    )


# ── Core functions ──

class SamplerDiverged(RuntimeError):
    """Most of the first batch is non-finite or far outside [0, 1]."""

    def __init__(self, fraction):
        super().__init__(f'{fraction:.0%} of the first batch diverged')
        self.fraction = fraction


DIVERGED_ABS = 10.0     # |x| beyond this, in [0, 1] pixel units, counts as diverged
DIVERGED_ABORT = 0.5    # abort the experiment if this fraction of batch 1 diverged


def diverged_fraction(samples):
    """Fraction of images with a non-finite or |x| > DIVERGED_ABS pixel."""
    flat = samples.flatten(1)
    bad = ~torch.isfinite(flat).all(1) | (flat.abs() > DIVERGED_ABS).any(1)
    return bad.float().mean().item()


# VP score networks of Song et al.; checkpoints from their Google Drive (README)
ARCH_CKPTS = {
    'ddpmpp': 'checkpoints/vp/cifar10_ddpmpp_continuous/checkpoint_8.pth',
    'ddpm': 'checkpoints/vp/cifar10_ddpm_continuous/checkpoint_21.pth',
}


def load_model(ckpt_path, device, arch='ddpmpp'):
    """Score network with the EMA weights of the checkpoint."""
    if arch == 'ddpm':
        from configs.vp.cifar10_ddpm_continuous import get_config
    else:
        from configs.vp.cifar10_ddpmpp_continuous import get_config
    config = get_config()
    config.device = torch.device('cpu')
    score_model = mutils.create_model(config)
    ema = ExponentialMovingAverage(score_model.parameters(),
                                   decay=config.model.ema_rate)
    step = restore_checkpoint(ckpt_path, score_model, ema)
    ema.copy_to(score_model.parameters())
    del ema
    gc.collect()
    score_model = score_model.float().to(device).eval()
    logging.getLogger(__name__).info(
        f"Model loaded (step {step}) on {device}")
    return score_model, config


EPS = 1e-3

# Methods whose 'tweedie' terminal is sampling.tweedie_denoise on the state at
# eps: for these one trajectory gives both terminals (--none-out-dir).
KEEP_NONE_METHODS = {'em', 'nv_rk3', 'nv_rk3_merged', 'nv_bab_rk3', 'rbab_rk3_gl',
                     'raba_rk3_gl'}


def _to_uint8(samples):
    return np.clip(samples.permute(0, 2, 3, 1).cpu().numpy() * 255., 0, 255).astype(np.uint8)


def generate_samples(score_model, method, sde, inverse_scaler, device,
                     n_steps, num_samples, batch_size,
                     partial_path=None, terminal=None, keep_none=False,
                     seed=42):
    """Generate samples in batches.

    Returns (uint8 numpy (N,H,W,C), actual_nfe, elapsed_sec, samples_none):
    samples_none is None unless keep_none.

    keep_none (terminal 'tweedie', KEEP_NONE_METHODS): run the sampler with
    terminal 'none', apply the same Tweedie step here, and also return the
    state at eps it was applied to: both terminals from one set of trajectories.

    If partial_path is set, saves a rolling checkpoint after each batch
    (time-bounded) and resumes from it if present. On resume, new batches
    reseed per-batch from `seed` (the run's seed) and the batch index, so the
    sample stream stays unbiased without producing duplicates, within a run or
    across the seed runs of --seeds.
    """
    logger = logging.getLogger(__name__)
    if keep_none and (terminal != 'tweedie' or method not in KEEP_NONE_METHODS):
        raise ValueError(f"keep_none needs terminal 'tweedie' and a method in "
                         f"{sorted(KEEP_NONE_METHODS)}, got {terminal!r}, {method!r}")
    all_samples, all_none = [], []
    n_generated = 0
    actual_nfe = 0
    elapsed_prev = 0.0
    resuming = False

    if partial_path and os.path.exists(partial_path):
        try:
            data = np.load(partial_path)
            prev_samples = data['samples']
            if keep_none and 'samples_none' not in data.files:
                raise ValueError("no samples_none in the partial checkpoint")
            if 0 < len(prev_samples) <= num_samples:
                all_samples.append(prev_samples)
                if keep_none:
                    all_none.append(data['samples_none'])
                n_generated = len(prev_samples)
                if 'actual_nfe' in data.files:
                    actual_nfe = int(data['actual_nfe'])
                if 'elapsed' in data.files:
                    elapsed_prev = float(data['elapsed'])
                resuming = True
                logger.info(
                    f"  Resuming from partial: {n_generated}/{num_samples} "
                    f"(prev elapsed {elapsed_prev:.0f}s)")
            data.close()
        except Exception as e:
            logger.warning(
                f"  Failed to load partial {partial_path}: {e}. Starting fresh.")
            all_samples, all_none = [], []
            n_generated = 0
            elapsed_prev = 0.0
            resuming = False

    batch_idx = n_generated // batch_size
    t_start = time.time()
    last_save_time = t_start
    SAVE_INTERVAL_SEC = 60

    # keep_none: the sampler stops at eps in model space; Tweedie and the
    # inverse scaler are applied below
    term, scaler = ('none', lambda x: x) if keep_none else (terminal, inverse_scaler)
    while n_generated < num_samples:
        if resuming:
            device_utils.set_seed(seed + batch_idx * 10007)
        bs = min(batch_size, num_samples - n_generated)
        shape = (bs, 3, 32, 32)

        if terminal in PAPER_TERMINALS and method in ('em', 'nv_rk3'):
            table = PAPER_TERMINALS.index(terminal) + 1
            if method == 'em':
                fn = legacy_samplers.get_paper_em_sampler(
                    sde, shape, inverse_scaler, device, table)
            else:
                fn = legacy_samplers.get_paper_nv_rk3_sampler(
                    sde, shape, inverse_scaler, device, n_steps, table)
        elif method in ('nv_rk3', 'nv_rk3_merged'):
            fn = sampling.get_nv_rk3_sampler(
                sde=sde, shape=shape, inverse_scaler=scaler,
                device=device, n_steps=n_steps, eps=EPS, terminal=term,
                merge_drift=(method == 'nv_rk3_merged'))
        elif method in RABA_METHODS:
            fn = sampling.get_raba_rk3_sampler(
                sde=sde, shape=shape, inverse_scaler=scaler,
                device=device, n_steps=n_steps, eps=EPS,
                measure=RABA_METHODS[method], terminal=term)
        elif method in BAB_METHODS:
            fn = sampling.get_bab_rk3_sampler(
                sde=sde, shape=shape, inverse_scaler=scaler,
                device=device, n_steps=n_steps, eps=EPS,
                measure=BAB_METHODS[method], terminal=term)
        elif method == 'em':
            fn = sampling.get_em_sampler(sde, shape, scaler, device,
                                         n_steps=sde.N, eps=EPS, terminal=term)
        else:
            raise ValueError(f"Unknown method: {method}")

        samples, reported_nfe = fn(score_model)
        if keep_none:
            x_eps = samples
            score_fn = mutils.get_score_fn(sde, score_model, train=False, continuous=True)
            with torch.inference_mode():
                vec_t = torch.full((bs,), EPS, device=x_eps.device)
                samples = inverse_scaler(sampling.tweedie_denoise(sde, score_fn, x_eps, vec_t))
            reported_nfe += 1
            all_none.append(_to_uint8(inverse_scaler(x_eps)))
            del x_eps
        # Clipping would turn a blown-up sampler into a plausible-looking uint8
        # batch: check before, and stop at once rather than spend the full budget
        bad = diverged_fraction(samples)
        if bad > 0:
            logger.warning(f"  {bad:.1%} of this batch diverged (non-finite or |x| > "
                           f"{DIVERGED_ABS})")
            if n_generated == 0 and bad > DIVERGED_ABORT:
                raise SamplerDiverged(bad)
        all_samples.append(_to_uint8(samples))
        del samples
        n_generated += bs
        batch_idx += 1
        actual_nfe = reported_nfe
        logger.info(f"  {n_generated}/{num_samples} generated")

        # Time-bounded partial checkpoint, for --resume after an interruption
        if partial_path and (time.time() - last_save_time) > SAVE_INTERVAL_SEC:
            elapsed_total = elapsed_prev + (time.time() - t_start)
            _save_partial_atomic(all_samples, actual_nfe, elapsed_total, partial_path,
                                 all_none if keep_none else None)
            last_save_time = time.time()

        # Prevent MPS memory fragmentation over many batches
        if n_generated % (batch_size * 10) == 0:
            device_utils.empty_cache(device)

    elapsed_total = elapsed_prev + (time.time() - t_start)
    samples_none = np.concatenate(all_none, axis=0)[:num_samples] if keep_none else None
    return np.concatenate(all_samples, axis=0)[:num_samples], actual_nfe, elapsed_total, samples_none


# ── Experiment grid ──
# (label, method, n_steps or None, sde_N, NFE); EM takes its steps from sde_N.

# The paper's grid (Table 1): NV-RK3 at 6n NFE next to EM at N = 6n; NV-RK3 at
# NFE 1002 goes with EM at 1000, Song et al.'s setting.
ALL_EXPERIMENTS = [
    exp
    for n, n_em in [(5, 30), (7, 42), (8, 48), (10, 60), (12, 72), (15, 90), (25, 150),
                    (35, 210), (50, 300), (100, 600), (167, 1000)]
    for exp in [(f'NV-RK3 ({n} steps)', 'nv_rk3', n, 1000, 6 * n),
                (f'EM (N={n_em})', 'em', None, n_em, n_em)]
]

# NFE 450 (between 300 and 600). Opt-in via --methods so that default runs
# (the paper grid) are unchanged.
EXTRA_EXPERIMENTS = [
    ('NV-RK3 (75 steps)',  'nv_rk3',  75, 1000, 450),
    ('EM (N=450)',         'em',      None,  450, 450),
]

# NV-RK3 with adjacent drift flows merged: NFE = 3 * n_steps + 3. Opt-in.
MERGED_STEPS = [3, 5, 7, 9, 11, 13, 15, 19, 23, 29, 49, 69, 99, 149, 199, 333]
MERGED_EXPERIMENTS = [
    (f'NV-RK3-merged ({n} steps)', 'nv_rk3_merged', n, 1000, 3 * n + 3)
    for n in MERGED_STEPS
]

# BAB splitting (sampling.get_bab_rk3_sampler): NFE = 3 * n_steps. nv_bab_rk3
# is the Strang BAB (s = 1/2), rbab_rk3_gl draws s. The grid holds the merged
# NFEs (n + 1 BAB steps cost what n merged steps cost). Opt-in.
BAB_METHODS = {'nv_bab_rk3': 'half', 'rbab_rk3_gl': 'gl'}
BAB_LABELS = {'nv_bab_rk3': 'NV-BAB-RK3', 'rbab_rk3_gl': 'RBAB-RK3-gl'}
BAB_EXPERIMENTS = [
    (f'{BAB_LABELS[method]} ({n} steps)', method, n, 1000, 3 * n)
    for method in BAB_METHODS
    for n in [4, 6, 8, 10, 12, 14, 16, 20, 24, 30, 50, 70, 100, 150, 200, 334]
]

# Randomized ABA (sampling.get_raba_rk3_sampler): NFE = 3 * n_steps + 3, the
# merged grid. Opt-in.
RABA_METHODS = {'raba_rk3_gl': 'gl'}
RABA_EXPERIMENTS = [
    (f'RABA-RK3-gl ({n} steps)', 'raba_rk3_gl', n, 1000, 3 * n + 3)
    for n in MERGED_STEPS
]

STEPPED_METHODS = {'nv_rk3', 'nv_rk3_merged'} | set(BAB_METHODS) | set(RABA_METHODS)

TERMINAL_CHOICES = ('none', 'tweedie') + PAPER_TERMINALS


def terminal_methods(terminal):
    """Methods a terminal protocol applies to: the paper_* protocols exist only
    for the paper's EM and NV-RK3."""
    if terminal in PAPER_TERMINALS:
        return {'em', 'nv_rk3'}
    return {'em'} | STEPPED_METHODS


def _experiment_key(label, method, nfe):
    """Unique key for identifying an experiment in results."""
    return f"{method}_{nfe}_{label}"


def _filter_experiments(experiments, methods=None, nfes=None):
    """Filter experiments by method and/or NFE."""
    filtered = experiments
    if methods:
        filtered = [e for e in filtered if e[1] in methods]
    if nfes:
        nfe_set = set(nfes)
        filtered = [e for e in filtered if e[4] in nfe_set]
    return filtered


def _load_completed_results(json_path):
    """Load previously completed results from JSON."""
    if not os.path.exists(json_path):
        return {}
    try:
        with open(json_path) as f:
            results_list = json.load(f)
        return {_experiment_key(r['label'], r['method'], r['nfe']): r for r in results_list}
    except (json.JSONDecodeError, KeyError):
        return {}


def _save_results_atomic(results_list, json_path):
    """Atomically write results JSON (temp file + os.replace)."""
    dir_path = os.path.dirname(json_path)
    fd, tmp_path = tempfile.mkstemp(dir=dir_path, suffix='.json.tmp')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(results_list, f, indent=2)
        os.replace(tmp_path, json_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _save_partial_atomic(samples_list, actual_nfe, elapsed, partial_path, none_list=None):
    """Atomically write a per-experiment partial checkpoint (uncompressed)."""
    arrays = {'samples': np.concatenate(samples_list, axis=0)}
    if none_list is not None:
        arrays['samples_none'] = np.concatenate(none_list, axis=0)
    dir_path = os.path.dirname(partial_path)
    fd, tmp_path = tempfile.mkstemp(dir=dir_path, suffix='.npz')
    os.close(fd)
    try:
        with open(tmp_path, 'wb') as f:
            np.savez(f, **arrays,
                     actual_nfe=np.int64(actual_nfe),
                     elapsed=np.float64(elapsed))
        os.replace(tmp_path, partial_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _save_csv(results_list, csv_path):
    """Write results as CSV."""
    if not results_list:
        return
    # Union of keys in first-seen order: pooled and diverged rows have other fields
    fieldnames = list(dict.fromkeys(k for r in results_list for k in r))
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval='')
        w.writeheader()
        w.writerows(results_list)


class ResultsDir:
    """One results directory, which holds one environment and one terminal:
    its rows by experiment key (results.json / comparison_results.csv) and the
    Inception features of seed runs not yet pooled."""

    def __init__(self, out_dir, terminal, env, resume, rerun_labels):
        self.dir, self.terminal = out_dir, terminal
        os.makedirs(out_dir, exist_ok=True)
        self.json_path = os.path.join(out_dir, 'results.json')
        self.csv_path = os.path.join(out_dir, 'comparison_results.csv')
        prev = _load_completed_results(self.json_path)
        check_environment(prev.values(), env)
        check_terminal(prev.values(), terminal)
        # Unless resuming, the rows of the experiments being re-run are dropped
        self.completed = prev if resume else {k: v for k, v in prev.items()
                                              if v['label'] not in rerun_labels}
        self.seed_feats = {}

    def save(self):
        rows = list(self.completed.values())
        _save_results_atomic(rows, self.json_path)
        _save_csv(rows, self.csv_path)


def seed_value(k):
    """RNG seed of seed index k (k = 0 is seed 42, the single-run seed)."""
    return 42 + 1000 * k


def expand_seeds(experiments, seeds):
    """One run per (experiment, seed): label '<label> s<k>'.

    Returns (runs, seed_of, groups): seed_of maps a run label to (k, base label),
    groups maps a base label to (method, steps, sde_N, nfe).
    """
    runs, seed_of, groups = [], {}, {}
    for label, method, steps, sde_N, nfe in experiments:
        groups[label] = (method, steps, sde_N, nfe)
        for k in seeds:
            run = f'{label} s{k}'
            seed_of[run] = (k, label)
            runs.append((run, method, steps, sde_N, nfe))
    return runs, seed_of, groups


def _npz_path(out_dir, label):
    safe = label.replace(' ', '_').replace('(', '').replace(')', '')
    return os.path.join(out_dir, f'{safe}.npz')


def pool_seeds(base, group, seeds, completed, seed_feats, real_stats, out_dir, logger):
    """Row '<base> pooled' once every seed run of `base` is done, else None.

    FID of all seeds' samples together, from the Inception features kept in
    seed_feats (recomputed from the NPZ after a resume); fid_seed_mean/std are
    over the per-seed FIDs. Any diverged seed makes the pooled row diverged.
    """
    method, steps, sde_N, nfe = group
    rows = [completed.get(_experiment_key(f'{base} s{k}', method, nfe)) for k in seeds]
    if any(r is None for r in rows):
        return None
    row = {'label': f'{base} pooled', 'method': method,
           'steps': steps if isinstance(steps, int) else sde_N, 'nfe': rows[0]['nfe'],
           'pooled': True, 'seeds': list(seeds), 'backend': rows[0].get('backend'),
           'env': rows[0].get('env'), 'terminal': rows[0].get('terminal')}
    if any(r.get('fid') is None for r in rows):
        row.update({'fid': None, 'is': None, 'num_samples': 0,
                    'diverged': max(r.get('diverged', 0) for r in rows)})
        return row
    feats = []
    for k in seeds:
        run = f'{base} s{k}'
        f = seed_feats.pop(run, None)
        if f is None:
            with np.load(_npz_path(out_dir, run)) as d:
                imgs = torch.from_numpy(d['samples']).permute(0, 3, 1, 2).contiguous()
            f, _ = evaluation.fake_features_and_is(imgs)
        feats.append(f)
    fid = evaluation.fid_from_features(real_stats, torch.cat(feats))
    seed_fids = np.array([r['fid'] for r in rows], dtype=float)
    n = sum(r['num_samples'] for r in rows)
    t = sum(r['time_sec'] for r in rows)
    row.update({
        'fid': round(fid, 2), 'is': round(float(np.mean([r['is'] for r in rows])), 2),
        'fid_seed_mean': round(float(seed_fids.mean()), 2),
        'fid_seed_std': round(float(seed_fids.std(ddof=1)), 2) if len(rows) > 1 else 0.0,
        'time_sec': round(t, 1), 'ms_per_sample': round(t / n * 1000, 1), 'num_samples': n,
    })
    logger.info(f"  POOLED {base}: FID={row['fid']:.2f} over {n} samples "
                f"(per-seed {row['fid_seed_mean']:.2f} +- {row['fid_seed_std']:.2f})")
    return row


def _print_results_table(results):
    """Print formatted results table."""
    print("\n" + "=" * 90)
    print(f"{'Sampler':<25} {'Steps':>6} {'NFE':>6} "
          f"{'FID':>10} {'IS':>8} {'ms/sample':>10}")
    print("-" * 90)
    for r in sorted(results, key=lambda x: (x['method'], x['nfe'])):
        if r.get('fid') is None:
            print(f"{r['label']:<25} {r['steps']:>6} {r['nfe']:>6} "
                  f"{'diverged':>10} ({r.get('diverged', 0):.0%} of batch 1)")
            continue
        print(f"{r['label']:<25} {r['steps']:>6} {r['nfe']:>6} "
              f"{r['fid']:>10.2f} {r['is']:>8.2f} "
              f"{r['ms_per_sample']:>10.1f}")
    print("=" * 90)


def _format_eta(seconds):
    """Format seconds as human-readable duration."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def main():
    parser = argparse.ArgumentParser(
        description='FID of the reverse-SDE samplers at equal NFE')
    parser.add_argument('--num_samples', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from existing results.json, skip completed experiments')
    # Experiment subset selection
    parser.add_argument('--methods', nargs='+', default=None,
                        help='Filter methods (e.g., nv_rk3 em). Without it, the paper '
                             'grid of em and nv_rk3 runs')
    parser.add_argument('--nfe', nargs='+', type=int, default=None,
                        help='Filter by NFE values (e.g., 150 300)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show experiment plan without running')
    parser.add_argument('--quick-test', action='store_true',
                        help='Pipeline validation: 16 samples, batch_size=8')
    parser.add_argument('--terminal', required=True, choices=TERMINAL_CHOICES,
                        help="What happens at t = eps. 'none': every sampler runs "
                             "complete steps to eps and returns that state; 'tweedie': "
                             "then applies x + sigma(eps)^2 s(x, eps) (+1 NFE). "
                             "'paper_table1' / 'paper_table2': the paper's EM and "
                             "NV-RK3 exactly as published (legacy_samplers.py), for "
                             "reproduction only")
    parser.add_argument('--out-dir', default=None,
                        help='Results directory (default runs/<arch>_<backend>_<terminal>)')
    parser.add_argument('--none-out-dir', default=None,
                        help="With --terminal tweedie: also keep the state at eps the "
                             "Tweedie step is applied to, i.e. the 'none' terminal of the "
                             "same trajectories, and write its samples and FID here (its "
                             "own results dir). Costs one FID per experiment")
    parser.add_argument('--fast', action='store_true',
                        help='fp16 fast path (scripts/t4_fast.py): native fp16, '
                             'channels_last, SDPA, torch.compile. CUDA only, for '
                             'sampler-vs-sampler comparisons')
    parser.add_argument('--seeds', nargs='+', type=int, default=None,
                        help='Run each experiment once per seed index k (RNG seed '
                             '42 + 1000 k, --num_samples each) and add a pooled row '
                             'with the FID of all seeds together')
    parser.add_argument('--sort-nfe', action='store_true',
                        help='Run the selected experiments in increasing NFE, all '
                             'methods at one NFE before the next')
    parser.add_argument('--arch', choices=list(ARCH_CKPTS), default='ddpmpp',
                        help="VP score network: 'ddpmpp' (the paper) or 'ddpm' (Ho et al., "
                             "~half the FLOPs; the poster)")
    parser.add_argument('--ckpt', default=None,
                        help='Checkpoint path (default: ARCH_CKPTS[--arch])')
    parser.add_argument('--no-compile', action='store_true',
                        help='Run the fp32 score network eagerly. By default '
                             'CUDA runs use fp32 + torch.compile (same maths; '
                             'see resolve_backend); MPS/CPU are always eager')
    args = parser.parse_args()

    if args.quick_test:
        args.num_samples = 16
        args.batch_size = 8

    device = device_utils.get_device(args.device)
    backend = resolve_backend(device, fast=args.fast, no_compile=args.no_compile)
    env = environment_id(args.arch, backend)
    ckpt_path = args.ckpt or ARCH_CKPTS[args.arch]
    out_dir = args.out_dir or os.path.join('runs', f'{args.arch}_{backend}_{args.terminal}')
    os.makedirs(out_dir, exist_ok=True)

    logger = _setup_logging(out_dir)

    # Install signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    logger.info(f"Using device: {device}")

    # Filter experiments
    pool = ALL_EXPERIMENTS + (EXTRA_EXPERIMENTS + MERGED_EXPERIMENTS + RABA_EXPERIMENTS
                              + BAB_EXPERIMENTS if args.methods else [])
    experiments = _filter_experiments(pool, args.methods, args.nfe)
    unsupported = sorted({e[1] for e in experiments} - terminal_methods(args.terminal))
    if unsupported:
        parser.error(f"--terminal {args.terminal} does not apply to {unsupported}")
    if args.none_out_dir:
        no_none = sorted({e[1] for e in experiments} - KEEP_NONE_METHODS)
        if args.terminal != 'tweedie' or no_none:
            parser.error(f"--none-out-dir goes with --terminal tweedie, "
                         f"for {sorted(KEEP_NONE_METHODS)} only")
        if os.path.normpath(args.none_out_dir) == os.path.normpath(out_dir):
            parser.error('--none-out-dir must differ from --out-dir')
    if args.sort_nfe:
        experiments.sort(key=lambda e: e[4])
    seed_of, groups = {}, {}
    if args.seeds:
        experiments, seed_of, groups = expand_seeds(experiments, args.seeds)

    if not experiments:
        logger.error("No experiments match the given filters.")
        sys.exit(1)

    # Dry-run: show plan and exit
    if args.dry_run:
        print(f"\nExperiment plan ({len(experiments)} experiments):")
        print(f"  Samples: {args.num_samples}, Batch size: {args.batch_size}")
        print(f"  Device: {device}, environment: {env}, results: {out_dir}")
        print()
        for i, (label, method, nv_steps, sde_N, nfe) in enumerate(experiments, 1):
            steps_str = str(nv_steps) if method in STEPPED_METHODS else str(sde_N)
            print(f"  [{i}/{len(experiments)}] {label:<25} "
                  f"method={method:<13} steps={steps_str:<6} NFE={nfe}")
        return

    current_labels = {e[0] for e in experiments}
    sinks = [ResultsDir(out_dir, args.terminal, env, args.resume, current_labels)]
    if args.none_out_dir:
        sinks.append(ResultsDir(args.none_out_dir, 'none', env, args.resume, current_labels))
    if args.resume and sinks[0].completed:
        logger.info(f"Resuming: {len(sinks[0].completed)} experiments already completed")

    # ── Main experiment loop ──

    score_model, config = load_model(ckpt_path, device, arch=args.arch)
    score_model = wrap_score_model(score_model, backend)
    if backend == 'eager':
        logger.info("score network: eager fp32")
    else:
        logger.info(f"score network backend '{backend}': {score_model.config}, "
                    f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}, "
                    f"matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
                    "(first batch compiles, ~5 min without Inductor cache)")
    # the networks are trained on data scaled to [-1, 1]
    assert config.data.centered
    inverse_scaler = lambda x: (x + 1.) / 2.  # noqa: E731

    logger.info("Loading real image statistics (cached if available)...")
    real_stats = evaluation.get_real_stats(num_images=50000)
    logger.info(f"Real stats ready: mu {real_stats[0].shape}, sigma {real_stats[1].shape}")

    elapsed_times = []
    total = len(experiments)

    def _pool_ready():
        """Add pooled rows for every seed group that just became complete."""
        for sink in sinks:
            added = False
            for base, group in groups.items():
                pkey = _experiment_key(f'{base} pooled', group[0], group[3])
                if pkey in sink.completed:
                    continue
                row = pool_seeds(base, group, args.seeds, sink.completed, sink.seed_feats,
                                 real_stats, sink.dir, logger)
                if row is not None:
                    sink.completed[pkey] = row
                    added = True
            if added:
                sink.save()

    for i, (label, method, nv_steps, sde_N, expected_nfe) in enumerate(experiments, 1):
        # Check for graceful shutdown
        if _shutdown_requested:
            logger.warning("Shutdown requested. Saving progress and exiting.")
            logger.info(f"Re-run with --resume to continue from experiment {i}/{total}")
            break

        # Skip completed experiments in resume mode
        key = _experiment_key(label, method, expected_nfe)
        if all(key in sink.completed for sink in sinks):
            logger.info(f"[{i}/{total}] Skipping (already completed): {label}")
            continue

        # ETA calculation
        eta_str = ""
        if elapsed_times:
            avg_time = sum(elapsed_times) / len(elapsed_times)
            remaining = total - i + 1
            eta_str = f" | ETA: {_format_eta(avg_time * remaining)}"

        logger.info(f"\n{'='*60}")
        logger.info(f"[{i}/{total}] {label}  (expected NFE={expected_nfe}){eta_str}")

        # Reset seed per experiment for reproducibility (same seed -> same x_T
        # across methods: common random numbers)
        run_seed = seed_value(seed_of[label][0]) if label in seed_of else 42
        device_utils.set_seed(run_seed)

        sde = sde_lib.VPSDE(beta_min=config.model.beta_min,
                            beta_max=config.model.beta_max, N=sde_N)
        n_steps = nv_steps if method in STEPPED_METHODS else 1
        steps = nv_steps if isinstance(nv_steps, int) else sde_N

        try:
            # Only use a partial checkpoint when resuming; otherwise a fresh
            # run should ignore any stale partial from a previous attempt.
            partial_path = (_npz_path(out_dir, label)[:-len('.npz')] + '.partial.npz'
                            if args.resume else None)

            samples_np, actual_nfe, t_elapsed, samples_none = generate_samples(
                score_model, method, sde, inverse_scaler, device,
                n_steps, args.num_samples, args.batch_size,
                partial_path=partial_path, terminal=args.terminal,
                keep_none=bool(args.none_out_dir), seed=run_seed)
            elapsed_times.append(t_elapsed)
            actual_nfe = expected_nfe

            # The none results first: until the main row is saved the
            # experiment counts as not done, and a rerun overwrites both rows
            outputs = [(sinks[1], samples_none)] if args.none_out_dir else []
            outputs.append((sinks[0], samples_np))
            for sink, samples in outputs:
                np.savez_compressed(_npz_path(sink.dir, label), samples=samples)
                feats, is_score = evaluation.fake_features_and_is(
                    torch.from_numpy(samples).permute(0, 3, 1, 2).contiguous())
                fid = evaluation.fid_from_features(real_stats, feats)
                if label in seed_of:
                    sink.seed_feats[label] = feats  # for the pooled FID, no second Inception pass
                del feats
                logger.info(f"  [{sink.terminal}] FID={fid:.2f}, IS={is_score:.2f}, "
                            f"NFE={actual_nfe}, Time={t_elapsed:.1f}s")
                result = {
                    'label': label, 'method': method, 'steps': steps,
                    'nfe': actual_nfe,
                    'fid': round(fid, 2), 'is': round(is_score, 2),
                    'time_sec': round(t_elapsed, 1),
                    'ms_per_sample': round(t_elapsed / args.num_samples * 1000, 1),
                    'num_samples': args.num_samples,
                    'backend': backend, 'env': env, 'terminal': sink.terminal,
                }
                if label in seed_of:
                    result['seed'] = seed_of[label][0]
                sink.completed[key] = result
                sink.save()
            if partial_path and os.path.exists(partial_path):
                os.unlink(partial_path)

        except SamplerDiverged as e:
            logger.warning(f"  DIVERGED: {label}: {e}; recorded without FID")
            for sink in sinks:
                sink.completed[key] = {
                    'label': label, 'method': method, 'steps': steps,
                    'nfe': expected_nfe, 'fid': None, 'is': None,
                    'diverged': round(e.fraction, 3), 'num_samples': 0, 'backend': backend,
                    'env': env, 'terminal': sink.terminal,
                }
                sink.save()
        except Exception as e:
            logger.error(f"  FAILED: {label}: {e}", exc_info=True)
            continue

        if groups:
            _pool_ready()

        gc.collect()
        device_utils.empty_cache(device)

    if groups and not _shutdown_requested:
        _pool_ready()  # groups whose seeds were all done before a resume

    # Final output
    for sink in sinks:
        if sink.completed:
            _print_results_table(list(sink.completed.values()))
            _try_auto_plot(sink.dir, sink.json_path, logger)
            print(f"\nResults ({sink.terminal}): {sink.csv_path}")
            print(f"Samples: {sink.dir}/")

    if _shutdown_requested:
        logger.info("Session interrupted. Re-run with --resume to continue.")


def _try_auto_plot(out_dir, json_path, logger):
    """Attempt to auto-generate FID vs NFE plot."""
    try:
        from plot_results import plot_fid_vs_nfe
        with open(json_path) as f:
            results = json.load(f)
        plot_path = os.path.join(out_dir, 'fid_vs_nfe.png')
        plot_fid_vs_nfe(results, plot_path)
        logger.info(f"Plot saved: {plot_path}")
    except Exception as e:
        logger.warning(f"Auto-plot failed: {e}")


if __name__ == '__main__':
    main()
