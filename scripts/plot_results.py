"""Plot FID vs NFE comparison from experiment results.

Usage:
  python scripts/plot_results.py --input runs/<dir>/results.json [--output fid_vs_nfe.png]
"""

import json
import os
import argparse
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

METHOD_STYLE = {
    'em':            {'label': 'EM',            'color': '#191919', 'marker': 's'},
    'nv_rk3':        {'label': 'ABA (NV-RK3)',  'color': '#1757ac', 'marker': 'o'},
    'nv_rk3_merged': {'label': 'ABA-merged',    'color': '#1757ac', 'marker': 'v'},
    'raba_rk3_gl':   {'label': 'GL-ABA-merged', 'color': '#1757ac', 'marker': 'D'},
    'nv_bab_rk3':    {'label': 'BAB-merged',    'color': '#e76624', 'marker': 'o'},
    'rbab_rk3_gl':   {'label': 'GL-BAB-merged', 'color': '#e76624', 'marker': 'D'},
}


def plot_fid_vs_nfe(results, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))

    # With --seeds runs, plot the pooled rows only (per-seed rows are subsets)
    if any(r.get('pooled') for r in results):
        results = [r for r in results if r.get('pooled')]

    # Group by method
    grouped = {}
    for r in results:
        if r.get('fid') is None:  # diverged sampler, no FID
            continue
        m = r['method']
        grouped.setdefault(m, []).append(r)

    for method, entries in grouped.items():
        entries.sort(key=lambda x: x['nfe'])
        nfes = [e['nfe'] for e in entries]
        fids = [e['fid'] for e in entries]
        style = METHOD_STYLE.get(method, {'label': method, 'color': 'gray', 'marker': 'x'})
        errs = [e.get('fid_seed_std', 0.0) for e in entries]
        ax.errorbar(nfes, fids, yerr=errs if any(errs) else None, marker=style['marker'],
                    color=style['color'], label=style['label'], linewidth=2, markersize=8,
                    capsize=3)

        # Annotate each point with FID value
        for nfe, fid in zip(nfes, fids):
            ax.annotate(f'{fid:.1f}', (nfe, fid), textcoords='offset points',
                        xytext=(0, 10), ha='center', fontsize=8, color=style['color'])

    ax.set_xlabel('NFE (Number of Function Evaluations)', fontsize=12)
    ax.set_ylabel('FID', fontsize=12)
    ax.set_title('FID vs NFE: Sampler Comparison (CIFAR-10)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f'Saved: {output_path}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='results.json of compare_samplers.py')
    parser.add_argument('--output', default=None, help='default: fid_vs_nfe.png next to --input')
    args = parser.parse_args()

    with open(args.input) as f:
        results = json.load(f)

    print(f'Loaded {len(results)} results from {args.input}')
    for r in sorted(results, key=lambda x: (x['method'], x['nfe'])):
        fid = 'diverged' if r.get('fid') is None else f"{r['fid']:.2f}"
        print(f"  {r['label']:<25} NFE={r['nfe']:>5}  FID={fid}")

    plot_fid_vs_nfe(results, args.output or os.path.join(os.path.dirname(args.input),
                                                         'fid_vs_nfe.png'))


if __name__ == '__main__':
    main()
