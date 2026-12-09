# Efficient Sampling for Score-Based Generative Models via Ninomiya–Victoir Splitting

**Shumpei Sakuragi** (Universal Shell Programming Laboratory)  
NeurIPS 2026 Workshop: AI for Stochastic Dynamics (STODY).
Paper: [OpenReview 9h7aWDPzOq](https://openreview.net/forum?id=9h7aWDPzOq). Poster: [`poster.pdf`](poster.pdf).

Sampling a score-based model means integrating a reverse-time SDE, and the cost is the number of
score evaluations (NFE). The Ninomiya–Victoir (NV) scheme, a weak-order-2 scheme from mathematical
finance, reduces on a score SDE to a Strang splitting of the drift flow A and the noise flow B.
This repository holds the samplers built on that splitting and the CIFAR-10 FID experiments that
compare them with Euler–Maruyama (EM) at equal NFE, using the pretrained VP-SDE score networks of
[Song et al. (2021)](https://github.com/yang-song/score_sde_pytorch).

## From the poster

How each part of the [poster](poster.pdf) maps to this repository:

| On the poster | Code and command | Recorded numbers |
|---|---|---|
| NV, EM and the four merged samplers | [`sampling.py`](sampling.py), [Samplers](#samplers) | |
| Table 1 (as published) | [Table 1](#table-1-paper-and-poster) | [`results/paper_table1.csv`](results/paper_table1.csv) |
| Table 2 (new) | [Table 2](#table-2-poster) | [`results/poster_ddpm10k.csv`](results/poster_ddpm10k.csv) |
| Q2 figure and pair table | [Q2](#q2-figure-and-pair-table-poster) | [`results/poster_ddpm10k.csv`](results/poster_ddpm10k.csv) |

The poster's Table 2, Q2 figure and pair table can be redrawn from the recorded numbers alone, with
no GPU and no checkpoint:

```bash
pip install numpy matplotlib
python scripts/plot_poster_figures.py    # figures/q2_main.pdf, table2.tex, table_pairs.tex
```

## Samplers

Uniform grid from t = T to ε = 10⁻³ with n steps of width h; each A-flow is one Kutta RK3 block
(3 NFE), B adds `g √h ξ` exactly (0 NFE). Products read left to right in time.

| Poster name | `--methods` | One run | NFE |
|---|---|---|---|
| EM | `em` | n Euler–Maruyama steps | n |
| NV, ABA | `nv_rk3` | (e^{hA/2} e^{hB} e^{hA/2})ⁿ | 6n |
| ABA-merged | `nv_rk3_merged` | adjacent A-flows merged | 3n + 3 |
| GL-ABA-merged | `raba_rk3_gl` | steps e^{s hA} e^{hB} e^{(1−s) hA}, merged | 3n + 3 |
| BAB-merged | `nv_bab_rk3` | (e^{hB/2} e^{hA} e^{hB/2})ⁿ, adjacent B merged | 3n |
| GL-BAB-merged | `rbab_rk3_gl` | steps e^{s hB} e^{hA} e^{(1−s) hB}, merged | 3n |

The GL samplers draw s = ½ ± 1/(2√3) (two-point Gauss–Legendre) per step and per sample: with
E[s] = ½ and E[s²] = ⅓ the random split point removes one third-order commutator of the Strang
step at no extra NFE. All of them run complete steps to t = ε; `--terminal` then either returns
that state (`none`) or applies the Tweedie map x + σ(ε)² s_θ(x, ε) (`tweedie`, +1 NFE).

The paper's two samplers end differently and are kept, exactly as published, in
[`legacy_samplers.py`](legacy_samplers.py) (`--terminal paper_table1` / `paper_table2`).

## Setup

```bash
pip install torch torchvision          # for your platform, see https://pytorch.org
pip install -r requirements.txt
python -m pytest                       # ~15 s on CPU
```

**Checkpoints.** Download from the [Google Drive of Song et al.](https://drive.google.com/drive/folders/10pQygNzF7hOOLwP3q8GiNxSnFRpArUxQ?usp=sharing)
(the PyTorch checkpoints of [yang-song/score_sde_pytorch](https://github.com/yang-song/score_sde_pytorch#pretrained-checkpoints))
and place them as below (or pass `--ckpt`):

| `--arch` | Used for | Drive folder | Path |
|---|---|---|---|
| `ddpmpp` (default) | Table 1 | `vp/cifar10_ddpmpp_continuous` | `checkpoints/vp/cifar10_ddpmpp_continuous/checkpoint_8.pth` |
| `ddpm` | Table 2, Q2 | `vp/cifar10_ddpm_continuous` | `checkpoints/vp/cifar10_ddpm_continuous/checkpoint_21.pth` |

**FID.** Against the 50,000 CIFAR-10 training images, with the Inception network of torchmetrics.
The first run downloads CIFAR-10 to `data/` and caches the reference statistics in `assets/stats/`.

## Reproducing the results

All experiments go through [`scripts/compare_samplers.py`](scripts/compare_samplers.py); add
`--dry-run` to see the plan. Each experiment reseeds with seed 42 (seed index k: 42 + 1000k), so all
samplers start from the same x_T. Results go to `runs/<arch>_<backend>_<terminal>/` unless
`--out-dir` is given; one results directory holds one network environment and one terminal.
Expect agreement within seed noise, not digit for digit: the numbers depend on the GPU, the batch
size and the order of random draws.

### Table 1 (paper and poster)

DDPM++, fp32, 50k samples; EM as in Song et al.'s code, NV as Algorithm 1 of the paper:

```bash
python scripts/compare_samplers.py --terminal paper_table1 --num_samples 50000 --batch_size 250
python scripts/plot_paper_figure.py      # the paper's figure, figures/vp_fid_vs_nfe_50k.pdf
```

### Table 2 (poster)

DDPM network, fp16 fast path, 10k samples, 3 seeds; both samplers run complete steps to ε and share
the Tweedie map:

```bash
python scripts/compare_samplers.py --arch ddpm --fast --terminal tweedie \
    --none-out-dir runs/ddpm_fast_none --methods em nv_rk3 \
    --nfe 30 42 48 60 72 90 150 210 --num_samples 10000 --batch_size 500 --seeds 0 1 2
```

### Q2 figure and pair table (poster)

The six samplers, seed 0:

```bash
python scripts/compare_samplers.py --arch ddpm --fast --terminal tweedie \
    --none-out-dir runs/ddpm_fast_none \
    --methods em nv_rk3 nv_rk3_merged raba_rk3_gl nv_bab_rk3 rbab_rk3_gl \
    --nfe 30 42 48 60 72 90 150 210 300 450 600 --num_samples 10000 --batch_size 500 --sort-nfe
```

`--fast` (CUDA only) runs the network in fp16 with `torch.compile`; its score differs from fp32 by
4×10⁻⁴ to 2×10⁻³ in relative error, so use it to compare samplers, not to compare with fp32 numbers.
Without `--fast`, CUDA runs use fp32 with `torch.compile`, which is the same maths as the eager model.
`--resume` continues an interrupted run.

### Paper, Table 2

DDPM++, fp32, 50k samples, with the Tweedie terminal map:

```bash
python scripts/compare_samplers.py --terminal paper_table2 --nfe 30 42 48 60 72 90 150 210 \
    --num_samples 50000 --batch_size 250
```

In the published NV column of this table the Tweedie map is applied to a state whose last diffusion
step was skipped (see the docstring of `legacy_samplers.py`). The poster's Table 2 replaces it:
both samplers run complete steps to ε and share the Tweedie map.

## Recorded results

| File | Content |
|---|---|
| [`results/paper_table1.csv`](results/paper_table1.csv) | Table 1 (DDPM++, 50k) |
| [`results/paper_table2.csv`](results/paper_table2.csv) | Paper, Table 2 (DDPM++, 50k); `nfe` is nominal, NV used one more |
| [`results/poster_ddpm10k.csv`](results/poster_ddpm10k.csv) | Every number of the poster's Table 2, Q2 figure and pair table (DDPM, 10k, `--fast`): method, NFE, terminal, seed index, FID; `run` names the run and its GPU (T4 or L4) |

## Layout

```
sampling.py            the samplers above
legacy_samplers.py     the paper's EM and NV-RK3, frozen
sde_lib.py             VP SDE and its reverse-time SDE
evaluation.py          FID / IS
models/, configs/      score networks of Song et al. (DDPM++, DDPM)
scripts/               compare_samplers.py (experiments), t4_fast.py (network backends), plots
results/               the numbers above
poster.pdf             the poster
tests/                 weak order on Gaussian data with the exact score, pinned outputs, guards
```

## Citation

```bibtex
@inproceedings{sakuragi2026nv,
  title     = {Efficient Sampling for Score-Based Generative Models via Ninomiya--Victoir Splitting},
  author    = {Sakuragi, Shumpei},
  booktitle = {NeurIPS 2026 Workshop on AI for Stochastic Dynamics},
  year      = {2026},
  url       = {https://openreview.net/forum?id=9h7aWDPzOq}
}
```

## License

Apache License 2.0 ([`LICENSE`](LICENSE)), as for the code this builds on,
[yang-song/score_sde_pytorch](https://github.com/yang-song/score_sde_pytorch)
(Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations*, ICLR 2021).
The score networks and configurations come from that repository; files that carry its copyright
header and were changed say so at the top.
