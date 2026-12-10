"""Smoke test for plot_results.py, using fake features and untrained models.
Run from the repository root: python3 tests/test_plot_results.py
The output is temporary and must NOT be used as real experimental results.
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # tests/
from test_pipeline import make_fake_dataset
from models.registry import build_model
from data.loader import VideoFeatureDataset
from training.train import predict
from evaluation.profile_checkpoint import profile


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    device = torch.device('cpu')
    tmp = tempfile.mkdtemp(prefix='figure_test_', dir=".")
    
    root = Path(tmp).resolve()
    split, features, ann = make_fake_dataset(str(root), n_per_split=(4, 4, 4))
    runs = []
    
    for name, model_name, k, fraction in [('mean', 'mean', 8, 1.0),
                                        ('m2_k8', 'm2', 8, 1.0),
                                        ('m2_k4', 'm2', 4, 1.0),
                                        ('m2_half', 'm2', 8, 0.5)]:
        run = root / 'runs' / name
        run.mkdir(parents=True)
        runs.append(str(run))
        config = dict(model=model_name, k=k, train_fraction=fraction, seed=0)
        (run / 'config.json').write_text(json.dumps(config))
        model = build_model(model_name, **({'k': k} if model_name == 'm2' else {}))
        for split_name in ('val', 'test'):
            dataset = VideoFeatureDataset(split, features, split_name, ann_dir=ann,
                                        load_patches=model.uses_patches)
            torch.save(predict(model, dataset, device), run / f'predictions_{split_name}.pt')
            if name in ('mean', 'm2_k8'):
                rows = profile(model, model_name, dataset, device, repeats=1)
                for row in rows:
                    row.update(model=model_name, split=split_name, device='cpu', hardware='cpu')
                with (run / f'profile_{split_name}.csv').open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    repo_root = Path(__file__).resolve().parents[1]
    for split_name in ('val', 'test'):
        out = root / split_name
        subprocess.run([sys.executable, '-m', 'evaluation.plot_results', '--runs', *runs,
                        '--split', split_name, '--out', str(out)], check=True, cwd=repo_root)
        expected = ['all_metrics.csv', 'model_comparison.csv', 'model_comparison.tex',
                    'model_comparison.png', 'video_roc.pdf', 'frame_roc.pdf', 'frame_pr.pdf',
                    'localisation_table.csv', 'patch_hit_rates.png', 'localisation.png',
                    'efficiency_table.csv', 'efficiency_1.pdf']
        expected += ['k_sweep.png', 'train_fraction_sweep.png'] if split_name == 'val' else ['operating_points.csv']
        for file in expected:
            assert (out / file).stat().st_size > 0, file
        with (out / 'model_comparison.csv').open(newline='') as f:
            assert len(list(csv.DictReader(f))) == 2  # Ablations excluded from main table.
        with (out / 'all_metrics.csv').open(newline='') as f:
            assert len(list(csv.DictReader(f))) == 4
        assert (out / 'k_sweep.png').exists() == (split_name == 'val')
        print(f'{split_name}: all expected outputs verified')
    print('ALL PLOTTING TESTS PASSED (synthetic data only)')


if __name__ == '__main__':
    main()
