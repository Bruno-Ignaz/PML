"""Figures of the Milestone 2 report (Fig. 1 to 8).

    python report_figures_ms2.py --runs RUNS --vdrift vdrift.jsonl --stylegan stylegan2_50k.npz --ddpm ddpm_50k.npz \
        --out OUT

--runs      one directory per complete run of drifting.train_images (eval.jsonl, samples/step_*.png), named as listed
            below, each trained with --eval-samples 50000
--vdrift    output of vdrift.py --run RUNS/NAME --per-class 128 --repeats 4 for cnx, cnx_seed1 and cnx_seed2
--stylegan, --ddpm  50k baseline samples as .npz with uint8 'images' (N, 3, 32, 32) and 'labels' (pack_samples.py)

Runs: pixel and atto (40k steps), tiny, vit, vit_shift, dual (20k), cnx (DINOv3 ConvNeXt-T, seed 0, 40k),
cnx_seed1 and cnx_seed2 (20k), final (ViT-S/16 + ConvNeXt-T + shift, 100k) and the anti-symmetry runs (20k).
Figures over 20k steps show the first 20k steps of longer runs. The output files have the names the report includes.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ARIAL = Path('/System/Library/Fonts/Supplemental/Arial.ttf')
ink, grid = '#222222', '#e7e7e7'
blue, orange, aqua, yellow, magenta, green, violet, red, gray = (
    '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647', '#8a8a8a')

# anti-symmetry runs (run, legend label, panel title); the balanced field is the cnx run
ANTI = [('cnx', 'balanced (A = R = 1)', 'balanced, A = R = 1'),
        ('anti_attr1.5', 'excess attraction, A = 1.5', 'excess attraction, A = 1.5'),
        ('anti_rep1.5', 'excess repulsion, R = 1.5', 'excess repulsion, R = 1.5'),
        ('anti_attr2.0', 'excess attraction, A = 2', 'excess attraction, A = 2'),
        ('anti_rep2.0', 'excess repulsion, R = 2', 'excess repulsion, R = 2'),
        ('anti_rep0.0', 'no repulsion, R = 0', 'no repulsion, R = 0')]
SEEDS = [('cnx', 'seed 0'), ('cnx_seed1', 'seed 1'), ('cnx_seed2', 'seed 2')]


def style():
    if ARIAL.exists():
        font_manager.fontManager.addfont(str(ARIAL))
        plt.rcParams['font.family'] = 'Arial'
    plt.rcParams.update({
        'font.size': 8, 'axes.edgecolor': '#9c9c9c', 'axes.linewidth': 0.6,
        'axes.labelcolor': '#333333', 'xtick.color': '#555555', 'ytick.color': '#555555',
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    })


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def line(ax, xy, color, label, lw=1.6, ms=2.4):
    ax.plot(*xy, '-', color=color, lw=lw, label=label, marker='o', ms=ms, mec='white', mew=0.4)


def log_axis(ax, ticks, lim=None):
    ax.set_yscale('log')
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    if lim:
        ax.set_ylim(*lim)


def finish(ax, title='', xlabel='training steps (thousands)', ylabel='FID (torchvision, 50k samples)'):
    ax.set_title(title, loc='left', fontsize=8.5, color=ink)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color=grid, lw=0.6)
    ax.set_axisbelow(True)


def image_grid(images):
    # 10 x 10 uint8 images (N, 3, 32, 32) in a grid with 2-pixel black borders, like torchvision's save_image(nrow=10)
    n, c, h, w = images.shape
    out = np.zeros((c, 2 + 10 * (h + 2), 2 + 10 * (w + 2)), dtype=np.uint8)
    for k, image in enumerate(images):
        y, x = 2 + (k // 10) * (h + 2), 2 + (k % 10) * (w + 2)
        out[:, y:y + h, x:x + w] = image
    return out.transpose(1, 2, 0)


def baseline_grid(path):
    # ten samples per class, one class per column; class c shows its images 10c..10c+9, so that no two cells share a
    # seed (the StyleGAN2-ADA samples use the same latent for image i of every class).
    with np.load(path, allow_pickle=False) as data:
        images, labels = data['images'], data['labels']
    order = np.stack([np.flatnonzero(labels == c)[10 * c:10 * c + 10] for c in range(10)], 1).reshape(-1)
    return image_grid(images[order])


class Figures:
    def __init__(self, runs, vdrift, stylegan, ddpm, out):
        self.runs, self.vdrift, self.stylegan, self.ddpm, self.out = Path(runs), vdrift, stylegan, ddpm, Path(out)

    def curve(self, run, key='fid', last=None, scale=1):
        evals = [r for r in rows(self.runs / run / 'eval.jsonl') if last is None or r['step'] <= last]
        return [r['step'] / 1000 for r in evals], [scale * r[key] for r in evals]

    def samples(self, run, step):
        return self.runs / run / 'samples' / f'step_{step:06d}.png'

    def save(self, fig, name, **kwargs):
        fig.savefig(self.out / name, bbox_inches='tight', pad_inches=0.03, **kwargs)
        plt.close(fig)

    def panels(self, images, name, cols=3, width=7.0, **kwargs):
        nrows = (len(images) + cols - 1) // cols
        fig, axes = plt.subplots(nrows, cols, figsize=(width, width / cols * nrows * 1.1), squeeze=False)
        for ax in axes.flat:
            ax.axis('off')
        for ax, (image, title) in zip(axes.flat, images):
            ax.imshow(plt.imread(image) if isinstance(image, Path) else image, interpolation='nearest')
            ax.set_title(title, fontsize=7.2, color=ink, pad=3)
        fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.6)
        self.save(fig, name, **kwargs)

    def fig1_pixel_vs_feature(self):
        fig, ax = plt.subplots(figsize=(7.0, 2.6))
        line(ax, self.curve('pixel'), orange, 'pixel space')
        line(ax, self.curve('atto'), blue, 'feature space, ConvNeXt-V2 atto')
        line(ax, self.curve('cnx'), aqua, 'feature space, DINOv3 ConvNeXt-T')
        log_axis(ax, [10, 20, 50, 100, 200, 400], (7, 480))
        ax.set_xticks(range(0, 41, 5)); ax.set_xlim(0, 41)
        finish(ax)
        ax.legend(frameon=False, fontsize=7, loc='center right', bbox_to_anchor=(1.0, 0.6))
        self.save(fig, 'fig_pixel_vs_feature.png', dpi=300)

    def fig2_encoders(self):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for run, color, label in [('atto', blue, 'ConvNeXt-V2 atto'), ('tiny', yellow, 'ConvNeXt-V2 tiny'),
                                  ('vit', violet, 'DINOv3 ViT-S/16'), ('cnx', aqua, 'DINOv3 ConvNeXt-T')]:
            line(a, self.curve(run, last=20000), color, label)
        log_axis(a, [10, 20, 50, 100, 200, 400], (9, 480))
        finish(a, 'a) single encoders')
        for run, color, label in [('vit', violet, 'ViT-S/16'), ('vit_shift', magenta, 'ViT-S/16 + shift'),
                                  ('cnx', aqua, 'ConvNeXt-T'), ('dual', green, 'ViT-S/16 + ConvNeXt-T'),
                                  ('final', red, 'ViT-S/16 + ConvNeXt-T + shift')]:
            line(b, self.curve(run, last=20000), color, label)
        log_axis(b, [5, 10, 20, 50, 100, 200, 400], (5, 480))
        finish(b, 'b) DINOv3: shift and combined encoders', ylabel='')
        for ax in (a, b):
            ax.set_xticks(range(0, 21, 4)); ax.set_xlim(0, 20.5)
            ax.legend(frameon=False, fontsize=6.6, loc='upper right')
        fig.tight_layout(w_pad=2.0)
        self.save(fig, 'fig_encoders.png', dpi=300)

    def fig3_encoder_samples(self):
        self.panels([(self.samples(run, 20000), title) for run, title in [
            ('pixel', 'pixel space'), ('atto', 'ConvNeXt-V2 atto'), ('cnx', 'DINOv3 ConvNeXt-T'),
            ('vit', 'DINOv3 ViT-S/16'), ('vit_shift', 'ViT-S/16 + shift'), ('final', 'ViT-S/16 + ConvNeXt-T + shift')]],
            'fig_grids_encoders.png', dpi=300)

    def fig4_antisymmetry_samples(self):
        self.panels([(self.samples(run, 20000), title) for run, _, title in ANTI],
                    'anti-symmetry sample comparision-new.pdf', dpi=300)

    def fig5_antisymmetry_curves(self):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for (run, label, _), color in zip(ANTI, (aqua, blue, orange, violet, red, gray)):
            line(a, self.curve(run, last=20000), color, label)
            line(b, self.curve(run, 'kid', last=20000, scale=1e3), color, label)
        log_axis(a, [10, 20, 50, 100, 200, 500], (9, 600))
        finish(a, 'a) FID (torchvision, 50k samples)', ylabel='FID')
        log_axis(b, [2, 5, 10, 20, 50, 100, 200, 500], (2.5, 700))
        finish(b, 'b) KID (10k samples)', ylabel=r'KID $\times 10^3$')
        for ax in (a, b):
            ax.set_xticks(range(0, 21, 4)); ax.set_xlim(0, 20.5)
        handles, labels = a.get_legend_handles_labels()
        order = [0, 5, 1, 3, 2, 4]  # columns: balanced / no repulsion, attraction 1.5 / 2, repulsion 1.5 / 2
        fig.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=7,
                   loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(w_pad=2.0, rect=(0, 0.1, 1, 1))
        self.save(fig, 'anti-symmetry metric curves.pdf')

    def fig6_drift_magnitude(self):
        measured = rows(self.vdrift)
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
        for (run, label), color in zip(SEEDS, (blue, orange, aqua)):
            drift = sorted((r for r in measured if r['run'] == run and r['step'] <= 20000), key=lambda r: r['step'])
            line(a, ([r['step'] / 1000 for r in drift], [r['gen_mean'] for r in drift]), color, label, lw=1.4, ms=3)
            line(b, self.curve(run, last=20000), color, label, lw=1.4, ms=3)
        a.axhline(measured[0]['real_mean'], color=gray, lw=1.2, ls='--', label='real vs. real (noise floor)', zorder=1)
        finish(a, 'a) raw $\\|V\\|^2$', ylabel='mean squared drift (before normalization)')
        log_axis(b, [10, 20, 50, 100, 200, 400])
        finish(b, 'b) FID')
        for ax in (a, b):
            ax.set_xlim(-0.8, 20.8); ax.set_xticks([0, 4, 8, 12, 16, 20])
        fig.tight_layout(w_pad=1.2, rect=(0, 0.07, 1, 1))
        handles, labels = a.get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=7, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.01))
        self.save(fig, 'fig_vnorm_seeds_v5.png', dpi=300)

    def fig7_final(self):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1.35, 1]})
        steps, fid = self.curve('final')
        line(a, (steps, fid), red, 'ViT-S/16 + ConvNeXt-T + shift')
        log_axis(a, [3, 5, 10, 20, 50, 100, 200, 400], (3, 480))
        a.set_xticks(range(0, 101, 20)); a.set_xlim(0, 102)
        a.text(steps[-1], fid[-1] * 1.12, f'{fid[-1]:.2f}', fontsize=6.8, ha='center', color=ink)
        finish(a, 'a) FID (torchvision, 50k samples)', ylabel='FID')
        b.imshow(plt.imread(self.samples('final', 100000)), interpolation='nearest')
        b.axis('off')
        b.set_title('b) samples after 100k steps (one class per column)', loc='left', fontsize=8.5, color=ink)
        fig.tight_layout(w_pad=1.5)
        self.save(fig, 'fig_main.png', dpi=300)

    def fig8_baseline_samples(self):
        self.panels([(self.samples('final', 100000), 'Drifting (100k steps)'),
                     (baseline_grid(self.stylegan), 'StyleGAN2-ADA'),
                     (baseline_grid(self.ddpm), 'DDPM (100 DDIM steps)')],
                    'fig_baseline_samples.png', dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('--runs', '--vdrift', '--stylegan', '--ddpm', '--out'):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    style()
    figures = Figures(args.runs, args.vdrift, args.stylegan, args.ddpm, args.out)
    for make in (figures.fig1_pixel_vs_feature, figures.fig2_encoders, figures.fig3_encoder_samples,
                 figures.fig4_antisymmetry_samples, figures.fig5_antisymmetry_curves, figures.fig6_drift_magnitude,
                 figures.fig7_final, figures.fig8_baseline_samples):
        make()
    print('figures written to', args.out)


if __name__ == '__main__':
    main()
