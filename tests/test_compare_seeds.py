"""--seeds in compare_samplers: per-seed runs and the pooled FID row."""
import logging

import numpy as np
import pytest
import torch


def test_expand_seeds(cs):
    exps = [('A (3 steps)', 'nv_rk3_merged', 3, 1000, 12), ('B (12 steps)', 'em', None, 12, 12)]
    runs, seed_of, groups = cs.expand_seeds(exps, [0, 1])
    assert [r[0] for r in runs] == ['A (3 steps) s0', 'A (3 steps) s1',
                                    'B (12 steps) s0', 'B (12 steps) s1']
    assert seed_of['B (12 steps) s1'] == (1, 'B (12 steps)')
    assert groups['A (3 steps)'] == ('nv_rk3_merged', 3, 1000, 12)
    assert cs.seed_value(0) == 42 and cs.seed_value(1) != cs.seed_value(2)


def _row(cs, label, fid, n=4, diverged=None):
    r = {'label': label, 'method': 'nv_rk3_merged', 'steps': 3, 'nfe': 6, 'fid': fid, 'is': 2.0,
         'time_sec': 1.0, 'ms_per_sample': 250.0, 'num_samples': n, 'backend': 'eager'}
    if diverged is not None:
        r.update(fid=None, diverged=diverged, num_samples=0)
    return r


def test_pool_seeds(cs, monkeypatch, tmp_path):
    seen = []

    def fid_from_features(real_stats, feats):
        seen.append(feats.shape[0])
        return float(feats.mean())

    def fake_features_and_is(imgs):
        return imgs.float().flatten(1)[:, :2], 1.0

    monkeypatch.setattr(cs.evaluation, 'fid_from_features', fid_from_features, raising=False)
    monkeypatch.setattr(cs.evaluation, 'fake_features_and_is', fake_features_and_is,
                        raising=False)
    group = ('nv_rk3_merged', 3, 1000, 6)
    base = 'A (3 steps)'
    key = lambda k: cs._experiment_key(f'{base} s{k}', 'nv_rk3_merged', 6)  # noqa: E731
    log = logging.getLogger('t')
    completed = {key(0): _row(cs, f'{base} s0', 10.0)}
    feats = {f'{base} s0': torch.zeros(4, 2)}
    assert cs.pool_seeds(base, group, [0, 1], completed, feats, None, str(tmp_path), log) is None

    # seed 1 finished before a resume: its features come back from the NPZ
    completed[key(1)] = _row(cs, f'{base} s1', 14.0)
    np.savez(cs._npz_path(str(tmp_path), f'{base} s1'),
             samples=np.full((4, 1, 1, 2), 3, np.uint8))
    row = cs.pool_seeds(base, group, [0, 1], completed, feats, None, str(tmp_path), log)
    assert seen == [8] and row['fid'] == 1.5 and row['pooled'] is True
    assert row['label'] == f'{base} pooled' and row['num_samples'] == 8
    assert row['fid_seed_mean'] == 12.0 and row['fid_seed_std'] == pytest.approx(2.83, abs=0.01)
    assert feats == {}

    completed[key(1)] = _row(cs, f'{base} s1', None, diverged=0.9)
    row = cs.pool_seeds(base, group, [0, 1], completed, {}, None, str(tmp_path), log)
    assert row['fid'] is None and row['diverged'] == 0.9
