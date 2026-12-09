"""Monochrome FID / ΔFID vs NFE figure for the paper (Table 1 data, 50k samples).

Usage:
    python scripts/plot_paper_figure.py \
        [--csv results/paper_table1.csv] \
        [--out figures/vp_fid_vs_nfe_50k.pdf]

ΔFID = FID_NV - FID_EM (negative = NV-RK3 better), matching Table 1.
NV-RK3 at NFE 1002 is paired with EM at NFE 1000.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator


def load(csv_path):
    nv, em = {}, {}
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            target = nv if row['method'] == 'nv_rk3' else em
            target[int(row['nfe'])] = float(row['fid'])
    return nv, em


def pair(nv, em, tol_frac=0.01):
    pairs = []
    for n in sorted(nv):
        m = min(em, key=lambda k: abs(k - n))
        if abs(m - n) / n <= tol_frac:
            pairs.append((m, nv[n] - em[m]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results/paper_table1.csv')
    ap.add_argument('--out', default='figures/vp_fid_vs_nfe_50k.pdf')
    args = ap.parse_args()

    nv, em = load(args.csv)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    pairs = pair(nv, em)

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'Times New Roman', 'Times'],
        'mathtext.fontset': 'stix',
        'font.size': 8,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'legend.frameon': False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.2))
    ticks = [30, 60, 100, 300, 1000]

    # (a) FID vs NFE, log-log
    ax1.plot(sorted(nv), [nv[n] for n in sorted(nv)], '-o', color='black',
             lw=1.0, ms=3.5, label='NV-RK3')
    ax1.plot(sorted(em), [em[n] for n in sorted(em)], '--s', color='0.45',
             lw=1.0, ms=3.5, mfc='white', mew=0.9, label='Euler–Maruyama')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('NFE')
    ax1.set_ylabel('FID (↓)')
    ax1.legend(loc='upper right', handlelength=2.6)

    # (b) ΔFID vs NFE
    xs = [p[0] for p in pairs]
    ds = [p[1] for p in pairs]
    better = [x for x, d in pairs if d < 0]
    ax2.axvspan(min(better), max(better), color='0.92', lw=0, zorder=0)
    ax2.axhline(0, color='0.3', lw=0.6, zorder=1)
    ax2.plot(xs, ds, '-o', color='black', lw=1.0, ms=3.5, zorder=3)
    peak_x, peak_d = min(pairs, key=lambda p: p[1])
    ax2.annotate(f'{peak_d:+.2f}', (peak_x, peak_d), xytext=(-5, 0), ha='right',
                 textcoords='offset points', va='center', fontsize=7.5)
    ax2.text((min(better) * max(better)) ** 0.5, 4.5, 'NV-RK3 better',
             ha='center', va='center', fontsize=7.5, color='0.25')
    ax2.set_xscale('log')
    ax2.set_xlabel('NFE')
    ax2.set_ylabel(r'$\Delta$FID (NV-RK3 $-$ EM)')

    for ax, tag in ((ax1, '(a)'), (ax2, '(b)')):
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([str(t) for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.spines[['top', 'right']].set_visible(False)
        ax.text(-0.2, 1.02, tag, transform=ax.transAxes, fontsize=9, va='bottom')
    ax1.yaxis.set_major_locator(FixedLocator([3, 10, 30, 100]))
    ax1.set_yticklabels(['3', '10', '30', '100'])
    ax1.yaxis.set_minor_locator(NullLocator())

    fig.tight_layout(w_pad=2.0)
    fig.savefig(args.out, bbox_inches='tight')
    fig.savefig(args.out.rsplit('.', 1)[0] + '.png', dpi=300, bbox_inches='tight')
    print(f'Saved to {args.out}')


if __name__ == '__main__':
    main()
