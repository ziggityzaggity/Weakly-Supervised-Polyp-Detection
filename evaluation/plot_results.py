"""Make report tables and figures from experiment outputs.
Run from the repository root: python3 -m evaluation.plot_results --runs runs/... --split test --out figures/
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Can work on SSH servers without a display.
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve

from evaluation.evaluation import evaluate, get_frame_predictions
from evaluation.evaluate_predictions import load_records, held_out_operating_points


MODEL_NAMES = {'mean': 'Mean pooling', 'max': 'Max pooling', 'abmil': 'ABMIL',
               'frame_transformer': 'Frame transformer', 'm2': 'M2 (learned)',
               'random_k': 'Random-k', 'norm_k': 'Norm-k', 'full_attention': 'Full patch attention'}
PATCH_MODELS = {'m2', 'random_k', 'norm_k'}


def finite(value):
    return isinstance(value, (int, float, np.number)) and math.isfinite(value)


def write_csv(path, rows):
    if not rows:
        return

    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: '' if isinstance(v, (float, np.floating)) and not finite(v)
                             else v for k, v in row.items()})


def tex_escape(value):
    special = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
               '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
               '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(special.get(c, c) for c in str(value))


def write_table(out, name, rows, columns):
    """CSV for analysis and a compact LaTeX tabular for the report."""
    if not rows:
        return

    write_csv(out / f'{name}.csv', [{heading: row.get(key, '') for key, heading in columns}
                                   for row in rows])
    lines = [r'\begin{tabular}{l' + 'r' * (len(columns) - 1) + '}', r'\hline',
             ' & '.join(tex_escape(h) for _, h in columns) + r' \\', r'\hline']

    for row in rows:
        cells = []
        for key, _ in columns:
            v = row.get(key)
            cells.append(f'{v:.3f}' if finite(v) else
                         tex_escape(v) if isinstance(v, str) and v else '--')
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\hline', r'\end{tabular}']
    (out / f'{name}.tex').write_text('\n'.join(lines) + '\n')


def save_figure(fig, out, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def read_run(path, split, specificity, small_area):
    config = json.loads((path / 'config.json').read_text())
    model = config['model']
    k = config.get('k', 8) if model in PATCH_MODELS else None
    fraction = float(config.get('train_fraction', 1.0))
    seed = config.get('seed', 0)
    label = MODEL_NAMES.get(model, model)

    if k is not None:
        label += f', k={k}'
    label += f', {fraction:.0%}, s={seed} [{path.name}]'
    records = load_records(path, split)
    ids = {r['video_id']: (int(r['label']), int(r['n_frames'])) for r in records}

    if not ids or len(ids) != len(records):
        raise ValueError(f'{path}: empty or duplicate video IDs')
    row = dict(run=str(path), label=label, model=model, k=k, train_fraction=fraction,
               seed=seed, split=split, target_specificity=specificity, small_area_fraction=small_area)
    row.update(evaluate(records, specificity=specificity, small_area_fraction=small_area))

    if split == 'test' and (path / 'predictions_val.pt').exists():
        val = load_records(path, 'val')
        if set(ids) & {r['video_id'] for r in val}:
            raise ValueError(f'{path}: validation and test video IDs overlap')
        row.update(held_out_operating_points(val, records, specificity))
    return dict(path=path, config=config, row=row, records=records, ids=ids)


def plot_curves(runs, out, split):
    """One curve per run; no pooling of scores across seeds or models."""
    for name in ('video_roc', 'frame_roc', 'frame_pr'):
        fig, ax = plt.subplots(figsize=(7, 5))
        plotted = False

        for run in runs:
            row, records = run['row'], run['records']
            if name == 'video_roc':
                y = [r['label'] for r in records]
                s = [r['video_prob'] for r in records]
            else:
                y, s = get_frame_predictions(records)
            if len(np.unique(y)) != 2:
                continue
            if name == 'frame_pr':
                precision, recall, _ = precision_recall_curve(y, s)
                x, z, value = recall, precision, row['frame_ap']
            else:
                x, z, _ = roc_curve(y, s)
                value = row['video_auroc' if name == 'video_roc' else 'frame_auroc']
            ax.plot(x, z, label=f"{row['label']} ({value:.3f})")
            plotted = True

        if not plotted:
            plt.close(fig)
            continue
        if name == 'frame_pr':
            ax.set(xlabel='Recall', ylabel='Precision', title=f'Frame precision–recall ({split}; AP in legend)')
        else:
            ax.plot([0, 1], [0, 1], '--', color='0.6', label='Chance')
            ax.set(xlabel='False positive rate', ylabel='True positive rate',
                   title=f'{name.split("_")[0].title()} ROC ({split}; AUROC in legend)')
        ax.set(xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(fontsize=7, loc='best')
        save_figure(fig, out, name)


def plot_bars(rows, metrics, title, out, name):
    """Missing values are not drawn as zero-height bars."""
    rows = [r for r in rows if any(finite(r.get(key)) for key, _ in metrics)]
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(rows)), 5))
    x = np.arange(len(rows))
    width = 0.8 / len(metrics)

    for i, (key, heading) in enumerate(metrics):
        values = [r.get(key, np.nan) for r in rows]
        ax.bar(x + (i - (len(metrics) - 1) / 2) * width,
               [v if finite(v) else np.nan for v in values], width, label=heading)
    ax.set_xticks(x, [r['label'] for r in rows], rotation=35, ha='right', fontsize=8)
    ax.set(ylim=(0, 1.06), ylabel='Score', title=title)
    ax.legend(fontsize=8)
    save_figure(fig, out, name)


def plot_sweep(runs, axis, out, split):
    """Connect only runs with identical other training settings and the same seed."""
    # Exclude output/data paths and execution settings, but keep model settings,
    # learning rate, epochs, augmentation, etc. fixed within each curve.
    ignore = {'out', 'device', 'num_workers', 'eval_test', 'split_csv',
              'features_dir', 'ann_dir', axis}
    groups = defaultdict(list)

    for run in runs:
        row = run['row']
        if axis == 'k' and row['model'] not in PATCH_MODELS:
            continue
        config = {k: v for k, v in run['config'].items() if k not in ignore}
        if row['model'] not in PATCH_MODELS:
            config.pop('k', None)  # irrelevant for CLS-only models
        groups[json.dumps(config, sort_keys=True)].append(row)
    metrics = [('video_auroc', 'Video AUROC'), ('frame_ap', 'Frame AP')]
    if axis == 'k':
        metrics.append(('patch_topk_hit_rate', 'Top-k hit rate'))
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False

    for i, group in enumerate(groups.values(), 1):
        if len({r[axis] for r in group}) < 2:
            continue
        if len({r[axis] for r in group}) != len(group):
            print(f'Skip ambiguous {axis} sweep group {i}: duplicate settings/seed')
            continue
        group.sort(key=lambda r: r[axis])
        first = group[0]
        fixed = (f"{first['train_fraction']:.0%}" if axis == 'k' else
                 f"k={first['k']}" if first['k'] is not None else 'CLS')
        for key, heading in metrics:
            if sum(finite(r.get(key)) for r in group) < 2:
                continue
            x = [r[axis] * (100 if axis == 'train_fraction' else 1) for r in group]
            y = [r.get(key, np.nan) for r in group]
            ax.plot(x, y, 'o-', label=f"{first['model']} ({fixed}, s={first['seed']}, group {i}): {heading}")
            plotted = True

    if plotted:
        ax.set(xlabel='Selected patches per frame (k)' if axis == 'k' else 'Training data (%)',
               ylabel='Score', ylim=(0, 1.05), title=f'{axis} sweep ({split})')
        ax.legend(fontsize=7)
        save_figure(fig, out, f'{axis}_sweep')
    else:
        plt.close(fig)
        print(f'No comparable {axis} sweep runs yet; skipping figure.')


def read_profile(run, split):
    path = run['path'] / f'profile_{split}.csv'
    if not path.exists():
        return None

    with path.open(newline='') as f:
        data = list(csv.DictReader(f))
    row = run['row']

    if (not data or len(data) != len(run['ids']) or
        {r['video_id']: int(r['n_frames']) for r in data} != {k: v[1] for k, v in run['ids'].items()}):
        raise ValueError(f'{path}: profiling videos/lengths do not match predictions')
    
    for key in ('model', 'split', 'hardware', 'device'):
        if len({r[key] for r in data}) != 1:
            raise ValueError(f'{path}: mixed {key} in profile')
    
    if data[0]['model'] != row['model'] or data[0]['split'] != split:
        raise ValueError(f'{path}: model or split mismatch')
    
    memory = [float(r['peak_gpu_allocated_mib']) for r in data if r['peak_gpu_allocated_mib']]
    return dict(label=row['label'], run=row['run'], hardware=data[0]['hardware'], device=data[0]['device'],
                video_auroc=row['video_auroc'],
                mean_latency_ms=1000 * np.mean([float(r['median_seconds']) for r in data]),
                peak_gpu_mib=max(memory) if memory else np.nan,
                mean_pairwise_mflops=np.mean([float(r['pairwise_attention_flops']) for r in data]) / 1e6)


def plot_efficiency(rows, out, split):
    groups = defaultdict(list)
    for r in rows:
        groups[r['device'], r['hardware']].append(r)

    for i, ((device, hardware), group) in enumerate(groups.items(), 1):
        fig, ax = plt.subplots(figsize=(7, 5))
        for r in group:
            if finite(r['video_auroc']):
                ax.scatter(r['mean_latency_ms'], r['video_auroc'], label=r['label'])
        ax.set(xlabel='Mean per-video median inference time (ms)', ylabel='Video AUROC',
               ylim=(0, 1.05), title=f'Accuracy vs latency ({split})\n{hardware} / {device}')
        if ax.collections:
            ax.legend(fontsize=7)
            save_figure(fig, out, f'efficiency_{i}')
        else:
            plt.close(fig)


def plot_localisation(run, out, video_id=None, frame=None, image=None):
    """Plot selected patches and boxes in 224x224 coordinates, optionally over an aligned image."""
    for record in run['records']:

        if video_id is not None and record['video_id'] != video_id:
            continue
        if record.get('frame_labels') is None or record.get('boxes') is None:
            continue
        selected = np.asarray(record['selected_patches'])
        if not selected.shape[1]:
            continue
        candidates = [frame] if frame is not None else np.flatnonzero(np.asarray(record['frame_labels']) == 1)
        for t in candidates:
            if not 0 <= t < len(selected):
                continue
            fig, ax = plt.subplots(figsize=(5, 5))
            if image:
                img = plt.imread(image)
                if img.shape[:2] != (224, 224):
                    raise ValueError('Overlay image must be the exact cropped/resized 224x224 frame')
                ax.imshow(img, extent=(0, 224, 224, 0))
            for j, idx in enumerate(selected[t]):
                r, c = divmod(int(idx), 16)
                ax.add_patch(Rectangle((c * 14, r * 14), 14, 14, facecolor='tab:blue',
                                       alpha=0.35, edgecolor='tab:blue'))
                if j == 0:
                    ax.add_patch(Rectangle((c * 14, r * 14), 14, 14, fill=False,
                                           edgecolor='tab:orange', linewidth=2))
            for x1, y1, x2, y2 in np.asarray(record['boxes'][t]).reshape(-1, 4):
                ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                                       edgecolor='tab:green', linewidth=2))
            ax.set(xlim=(0, 224), ylim=(224, 0), aspect='equal',
                   title=f"{run['row']['model']} | {record['video_id']} | frame {t}\n" +
                         ('Aligned image overlay' if image else 'Patch grid (no source image)'))
            ax.set_xticks(np.arange(0, 225, 14)); ax.set_yticks(np.arange(0, 225, 14))
            ax.grid(alpha=0.25); ax.tick_params(labelbottom=False, labelleft=False, length=0)
            ax.legend(handles=[Patch(color='tab:blue', alpha=.35, label='Selected patches'),
                               Patch(facecolor='none', edgecolor='tab:orange', label='First selected'),
                               Patch(facecolor='none', edgecolor='tab:green', label='Ground truth')],
                      loc='upper center', bbox_to_anchor=(.5, -.02), ncol=3, fontsize=7)
            save_figure(fig, out, 'localisation')
            print(f"Localisation example: {record['video_id']}, frame {t}")
            return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--out', type=Path, default=Path('results/val_figures'))
    p.add_argument('--reference-k', type=int, default=8)
    p.add_argument('--specificity', type=float, default=.95)
    p.add_argument('--small-area', type=float, default=.01)
    p.add_argument('--localisation-run', type=Path)
    p.add_argument('--video-id'); p.add_argument('--frame', type=int)
    p.add_argument('--image', type=Path)
    args = p.parse_args()
    
    if args.image and (args.localisation_run is None or args.video_id is None or args.frame is None):
        p.error('--image requires --localisation-run, --video-id and --frame')
    if (args.video_id is not None or args.frame is not None) and args.localisation_run is None:
        p.error('--video-id / --frame require --localisation-run')
    if args.out.exists() and any(args.out.iterdir()):
        p.error('Choose a new/empty --out directory to avoid stale or overwritten figures')
    runs = [read_run(path, args.split, args.specificity, args.small_area) for path in args.runs]
    # Do not compare models on different sets of videos or annotations.
    reference = runs[0]
    ref_records = {r['video_id']: r for r in reference['records']}
    for run in runs[1:]:
        if run['ids'] != reference['ids']:
            p.error(f"{run['path']}: prediction video IDs, labels or lengths differ from first run")
        for r in run['records']:
            ref = ref_records[r['video_id']]
            for key in ('frame_labels', 'patch_mask'):
                a, b = r.get(key), ref.get(key)
                if (a is None) != (b is None) or (a is not None and not np.array_equal(a, b)):
                    p.error(f"{run['path']}: {key} differs for {r['video_id']}")
            a, b = r.get('boxes'), ref.get('boxes')
            if (a is None) != (b is None) or (a is not None and (len(a) != len(b) or any(not np.array_equal(x,y) for x,y in zip(a,b)))):
                p.error(f"{run['path']}: boxes differ for {r['video_id']}")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r['row'] for r in runs]
    write_csv(args.out / 'all_metrics.csv', rows)
    # Keep ablation settings out of the main comparison; retain all seeds as separate rows.
    main_runs = [r for r in runs if r['row']['train_fraction'] == 1.0 and
                 r['row']['k'] in (None, args.reference_k)]
    main_rows = [r['row'] for r in main_runs]
    cols = [('label', 'Run')]
    video = [('video_auroc', 'AUROC'), ('video_balanced_acc', 'Balanced acc.'), ('video_f1', 'F1')]
    frames = [('frame_auroc', 'Frame AUROC'), ('frame_ap', 'Frame AP')]
    patch = [('patch_hit_rate', 'Top-1 hit'), ('patch_topk_hit_rate', 'Top-k hit')]
    write_table(args.out, 'model_comparison', main_rows, cols + video + frames)
    write_table(args.out, 'localisation_table', main_rows, cols + patch +
                [('n_patch_eval_frames', 'Eligible frames'), ('small_polyp_frame_auroc', 'Small-frame AUROC'),
                 ('small_polyp_patch_hit_rate', 'Small top-1'), ('small_polyp_topk_hit_rate', 'Small top-k'),
                 ('n_small_polyp_frames', 'Small frames')])
    if args.split == 'test':
        write_table(args.out, 'operating_points', main_rows, cols +
                    [(f'{level}_test_{metric}_at_val_threshold', f'{level.title()} {metric}')
                     for level in ('video', 'frame') for metric in ('sensitivity', 'specificity')])
    plot_curves(main_runs, args.out, args.split)
    plot_bars(main_rows, video + frames, f'Model comparison ({args.split})', args.out, 'model_comparison')
    plot_bars(main_rows, patch + [('small_polyp_topk_hit_rate', 'Small top-k')],
              f'Patch localisation ({args.split})', args.out, 'patch_hit_rates')
    if args.split == 'val':  # Choose hyperparameters on validation, not test.
        for axis in ('k', 'train_fraction'):
            plot_sweep(runs, axis, args.out, args.split)
    profiles = [p for r in main_runs if (p := read_profile(r, args.split)) is not None]
    write_table(args.out, 'efficiency_table', profiles, cols + [('hardware', 'Hardware'), ('device', 'Device'),
                ('mean_latency_ms', 'Latency (ms)'), ('peak_gpu_mib', 'Peak GPU MiB'),
                ('mean_pairwise_mflops', 'Pairwise MFLOPs')])
    plot_efficiency(profiles, args.out, args.split)
    if args.localisation_run:
        matches = [r for r in runs if r['path'].resolve() == args.localisation_run.resolve()]
        if not matches:
            p.error('--localisation-run must be included in --runs')
        if not plot_localisation(matches[0], args.out, args.video_id, args.frame, args.image):
            print('No eligible localisation example found.')
    else:
        for run in main_runs:
            if run['row']['model'] == 'm2' and plot_localisation(run, args.out):
                break
    print(f'Saved report outputs in {args.out}')


if __name__ == '__main__':
    main()
