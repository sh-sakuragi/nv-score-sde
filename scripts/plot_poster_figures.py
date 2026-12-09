"""Figure and tables of the STODY 2026 poster, from results/poster_ddpm10k.csv.

    python scripts/plot_poster_figures.py [--csv results/poster_ddpm10k.csv] [--out figures]

The CSV holds the FID of every DDPM 10k run on the poster (one row per method,
NFE, terminal and seed; seed k is RNG seed 42 + 1000 k; `run` names the
results directory, with the GPU: t4 or l4). From it, in --out:
  q2_main.pdf / .png    schematic of the six samplers at NFE 12 (it is the
                        legend) above FID vs NFE, Tweedie terminal, seed 0
  table2.tex            EM vs ABA, Tweedie terminal, 3 seeds, NFE 30-210
  table_pairs.tex       the two one-factor pairs (merge, GL split), seed 0,
                        NFE 30-210
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, NullLocator

# two hues that pass the all-pairs CVD gate and 3:1 on white (dataviz
# validator), plus the ink for the baseline; the variant inside a family is
# line style x marker
BLUE, ORANGE, GRAY = '#1757ac', '#e76624', '#191919'
INK, INK2, GRID, AXIS, BLOCK = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#c2c2c2'
STYLE = {  # method -> (label, color, linestyle, marker, filled)
    'em':            ('EM',            GRAY,   '-',  's', True),
    'nv_rk3':        ('ABA',           BLUE,   ':',  'o', False),
    'nv_rk3_merged': ('ABA-merged',    BLUE,   '-',  'o', True),
    'raba_rk3_gl':   ('GL-ABA-merged', BLUE,   '--', 'D', True),
    'nv_bab_rk3':    ('BAB-merged',    ORANGE, '-',  'o', True),
    'rbab_rk3_gl':   ('GL-BAB-merged', ORANGE, '--', 'D', True),
}
GL = 0.5 / np.sqrt(3.0)


def load(csv_path):
    """{(method, terminal): {nfe: {seed: fid}}}"""
    out = {}
    with open(csv_path, newline='') as f:
        for r in csv.DictReader(f):
            out.setdefault((r['method'], r['terminal']), {}).setdefault(
                int(r['nfe']), {})[int(r['seed'])] = float(r['fid'])
    return out


def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'mathtext.fontset': 'stix',
        'font.size': 16.5, 'text.color': INK, 'axes.labelcolor': INK2, 'axes.edgecolor': AXIS,
        'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.8, 'pdf.fonttype': 42,
    })


def line_kw(method, ms=10.5):
    _, color, ls, marker, filled = STYLE[method]
    ls = {':': (0, (0.6, 1.8)), '--': (0, (4.5, 2.2))}.get(ls, ls)
    return dict(color=color, ls=ls, lw=3, marker=marker, ms=ms, mec=color if not filled else 'white',
                mfc=color if filled else 'white', mew=2.2 if not filled else 1.4,
                solid_capstyle='round', dash_capstyle='round')


def clean(ax, grid_axis='y'):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ── schematic: the six samplers over the same interval at NFE 12 ────────────

def schedules():
    """method -> (drift block edges, [(noise position, variance in units of L)], grid points).
    Time runs T -> eps over [0, 1]. Four RK3 blocks each (EM: 12 Euler steps)."""
    out = {}
    n = 12
    out['em'] = (np.linspace(0, 1, n + 1), [((k + 1) / n, 1 / n) for k in range(n)], np.linspace(0, 1, n + 1))
    h = 1 / 2                                            # ABA, n = 2
    out['nv_rk3'] = (np.linspace(0, 1, 5), [((k + 0.5) * h, h) for k in range(2)], np.linspace(0, 1, 3))
    h = 1 / 3                                            # merged, n = 3
    mids = [(k + 0.5) * h for k in range(3)]
    out['nv_rk3_merged'] = (np.array([0, *mids, 1]), [(m, h) for m in mids], np.linspace(0, 1, 4))
    s = 0.5 + GL * np.array([-1, 1, -1])                 # one draw of s
    jumps = [(k + s[k]) * h for k in range(3)]
    out['raba_rk3_gl'] = (np.array([0, *jumps, 1]), [(j, h) for j in jumps], np.linspace(0, 1, 4))
    h = 1 / 4                                            # BAB, n = 4
    grid = np.linspace(0, 1, 5)
    out['nv_bab_rk3'] = (grid, list(zip(grid, [h / 2, h, h, h, h / 2])), grid)
    s = 0.5 + GL * np.array([-1, 1, -1, 1])
    w = np.zeros(5)
    w[:-1] += s * h
    w[1:] += (1 - s) * h
    out['rbab_rk3_gl'] = (grid, list(zip(grid, w)), grid)
    return out


def draw_schematic(ax, name_x):
    """Bars span the axes width (x in [0, 1]), which is the width of the plot
    below; keys and names go in the column to its left (name_x < 0, axes units)."""
    sched = schedules()
    order = ['em', 'nv_rk3', 'nv_rk3_merged', 'raba_rk3_gl', 'nv_bab_rk3', 'rbab_rk3_gl']
    pitch, gap, bh, lift, area = 1.2, 0.006, 0.30, 0.42, 560
    key = (name_x, name_x + 0.085)

    def block(a, b, y, hgt):
        ax.add_patch(FancyBboxPatch((a + gap / 2, y - hgt / 2), (b - a) - gap, hgt,
                                    boxstyle='round,pad=0,rounding_size=0.006',
                                    fc=BLOCK, ec='none', mutation_aspect=6, clip_on=False))

    def noise(pos, y, var):                              # enters above the bar; area = variance
        ax.plot([pos, pos], [y, y + lift], color=INK, lw=1.0, zorder=2, clip_on=False)
        ax.scatter([pos], [y + lift], s=area * var, color=INK, edgecolor='white', linewidth=1.2,
                   zorder=3, clip_on=False)

    for row, method in enumerate(order):
        y = -row * pitch
        edges, events, grid = sched[method]
        kw = dict(line_kw(method), clip_on=False)
        ax.plot(key, [y, y], **{**kw, 'marker': None})   # the line of the plot below
        ax.plot([sum(key) / 2], [y], **{**kw, 'ls': 'none'})
        ax.text(key[1] + 0.015, y, STYLE[method][0], va='center', ha='left', fontsize=16.5, color=INK)
        for a, b in zip(edges[:-1], edges[1:]):
            block(a, b, y, bh * (0.5 if method == 'em' else 1))
        for g in grid:                                   # the step grid of this sampler
            ax.plot([g, g], [y - 0.36, y - 0.25], color=INK2, lw=0.8, clip_on=False)
        for pos, var in events:
            noise(pos, y, var)
    top = 1.0
    ax.annotate('', xy=(1.0, top), xytext=(0.0, top),
                arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9, shrinkA=0, shrinkB=0))
    ax.text(0.0, top + 0.12, r'$t=T$', ha='left', va='bottom', fontsize=15.5, color=INK2)
    ax.text(1.0, top + 0.12, r'$t=\varepsilon$', ha='right', va='bottom', fontsize=15.5, color=INK2)
    ax.text(0.5, top + 0.12, 'same budget: NFE 12', ha='center', va='bottom', fontsize=15.5, color=INK2)
    yk = -(len(order) - 1) * pitch - 1.0
    block(0.0, 0.06, yk, bh)
    ax.text(0.075, yk, 'drift: one RK3 block (3 NFE); EM: one Euler step (1 NFE)', va='center',
            fontsize=14.5, color=INK2)
    ax.scatter([0.03], [yk - 0.68], s=area / 4, color=INK, edgecolor='white', linewidth=1.2, clip_on=False)
    ax.text(0.075, yk - 0.68, 'noise, area = variance  ·  tick = step grid  ·  GL rows: one draw of s',
            va='center', fontsize=14.5, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(yk - 1.1, top + 0.75)
    ax.axis('off')


# ── FID vs NFE ──────────────────────────────────────────────────────────────

def draw_fid(ax, data, terminal='tweedie'):
    for method in STYLE:
        d = data[(method, terminal)]
        nfe = sorted(d)
        ax.plot(nfe, [d[n][0] for n in nfe], **line_kw(method), zorder=3 if method != 'em' else 2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(FixedLocator([30, 60, 150, 300, 600]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(['30', '60', '150', '300', '600'])
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(['5', '10', '20', '50', '100'])
    ax.set_xlabel('NFE (score evaluations per sample)', fontsize=17)
    ax.set_ylabel('FID')
    ax.set_xlim(27, 670)
    clean(ax)


def fig_main(data, out, width=10.7):
    """Schematic above the plot, on one grid: both span the same left and right
    edges; the column to their left holds the sampler names and the FID axis.
    Saved at exactly `width` inches (the poster column), fonts in true points."""
    left, right = 3.0, 0.12                              # inches
    h_s, h_p, pad_bottom, pad_top = 4.5, 4.5, 0.85, 0.05
    height = pad_bottom + h_p + h_s + pad_top
    fig = plt.figure(figsize=(width, height))
    w = width - left - right
    ax_p = fig.add_axes([left / width, pad_bottom / height, w / width, h_p / height])
    ax_s = fig.add_axes([left / width, (pad_bottom + h_p) / height, w / width, h_s / height])
    draw_schematic(ax_s, name_x=-(left - 0.05) / w)
    draw_fid(ax_p, data)
    ax_p.set_ylabel('')
    ax_p.text(-0.012, 1.0, 'FID', transform=ax_p.transAxes, ha='right', va='center',
              fontsize=17, color=INK2)
    ax_p.set_ylim(top=150)
    fig.savefig(out)
    fig.savefig(out.replace('.pdf', '.png'), dpi=110)
    plt.close(fig)


def signed(v):
    """+1.23 / -1.23 with a math-mode sign and text-mode digits."""
    return f"${'-' if v < 0 else '+'}${abs(v):.2f}"


# ── the two one-factor pairs, as a table ───────────────────────────────────

def table_pairs(data, out, terminal='tweedie'):
    pairs = [('nv_rk3', 'nv_rk3_merged'), ('nv_bab_rk3', 'rbab_rk3_gl')]
    lines = ['% auto-generated by scripts/plot_poster_figures.py -- do not edit',
             r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} r rrr rrr @{}}', r'  \toprule',
             '  NFE & ' + ' & '.join(f'{STYLE[a][0]} & {STYLE[b][0]} & $\\Delta$' for a, b in pairs) + r' \\',
             r'  \cmidrule(lr){2-4} \cmidrule(lr){5-7}']
    for n in [n for n in sorted(data[(pairs[0][0], terminal)]) if n <= 210]:   # the range of Table 2
        cells = []
        for a, b in pairs:
            fa, fb = data[(a, terminal)][n][0], data[(b, terminal)][n][0]
            cells += [f'{fa:.2f}', f'{fb:.2f}', signed(fb - fa)]
        lines.append(f'  {n} & ' + ' & '.join(cells) + r' \\')
    lines += [r'  \bottomrule', r'\end{tabular*}']
    with open(out, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ── Table 2: EM vs ABA, shared Tweedie terminal, 3 seeds ───────────────────

def table2(data, out, terminal='tweedie'):
    aba, em = data[('nv_rk3', terminal)], data[('em', terminal)]
    lines = ['% auto-generated by scripts/plot_poster_figures.py -- do not edit',
             r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} r rrr @{}}', r'  \toprule',
             r'  NFE & NV (ABA) & EM & $\Delta$FID \\', r'  \midrule']
    for n in sorted(aba):
        seeds = sorted(set(aba[n]) & set(em[n]))
        if len(seeds) < 3:
            continue
        a = np.array([aba[n][k] for k in seeds])
        e = np.array([em[n][k] for k in seeds])
        d = a - e
        lines.append(f'  {n} & \\textbf{{{a.mean():.2f}}} $\\pm$ {a.std(ddof=1):.2f} & '
                     f'{e.mean():.2f} $\\pm$ {e.std(ddof=1):.2f} & '
                     f'{signed(d.mean())} $\\pm$ {d.std(ddof=1):.2f} \\\\')
    lines += [r'  \bottomrule', r'\end{tabular*}']
    with open(out, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results/poster_ddpm10k.csv')
    ap.add_argument('--out', default='figures')
    args = ap.parse_args()
    data = load(args.csv)
    os.makedirs(args.out, exist_ok=True)
    setup()
    fig_main(data, os.path.join(args.out, 'q2_main.pdf'))
    table_pairs(data, os.path.join(args.out, 'table_pairs.tex'))
    table2(data, os.path.join(args.out, 'table2.tex'))


if __name__ == '__main__':
    main()
