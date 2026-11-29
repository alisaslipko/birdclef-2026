"""Інференс: передбачення моделі для кожного 5 с вікна саундскейпів, ансамбль моделей і сабміт."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import dataset as ds
import submission as subm
from model import AudioClassifier

@torch.no_grad()
def predict_files(model: torch.nn.Module, file_ds: ds.ScapeFileDataset, species: list[str],
                  device: torch.device, batch_files: int = 4, num_workers: int = 0) -> pd.DataFrame:
    """Ймовірності видів для кожного 5 с вікна: row_id і колонка на вид."""
    model.eval()
    loader = DataLoader(file_ds, batch_size=batch_files, shuffle=False, num_workers=num_workers, collate_fn=ds.collate_files, generator=torch.Generator())
    probs, row_ids = [], []
    for wav, rid in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            logits = model(wav.to(device, non_blocking=True))['logits']
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        row_ids += rid
    out = pd.DataFrame(np.concatenate(probs), columns=species)
    out.insert(0, 'row_id', row_ids)
    return out

def load_model(ckpt_path: str | Path, species: list[str], device: torch.device) -> tuple[AudioClassifier, dict]:
    """Модель з last.pt за її збереженим конфігом. Повертає модель і конфіг."""
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = state['config']
    if list(state['species']) != list(species):
        raise ValueError(f'{ckpt_path}: species order differs from sample_submission.csv')
    model = AudioClassifier(n_classes=len(species), backbone=cfg['backbone'], pretrained=False,
                            pooling=cfg['pooling'], drop_rate=cfg['drop_rate'],
                            temporal=cfg.get('temporal', 'none'), gru_hidden=cfg.get('gru_hidden', 256))
    model.load_state_dict(state['model'])
    return model.eval().to(device), cfg

def predict_ensemble(ckpts: list[str | Path], files: list[str], scape_dir: str | Path, species: list[str],
                     device: torch.device, batch_files: int = 4, num_workers: int = 0,
                     smooth_w: tuple[float, float, float] = (0.25, 0.5, 0.25)) -> pd.DataFrame:
    """Ранговий ансамбль моделей, передбачення моделей з GRU перед цим згладжуються."""
    file_ds = ds.ScapeFileDataset(files, scape_dir)
    preds, smooth_names = {}, set()
    for p in ckpts:
        model, cfg = load_model(p, species, device)
        name = str(p)
        preds[name] = predict_files(model, file_ds, species, device, batch_files, num_workers)
        if cfg.get('temporal', 'none') == 'gru':
            smooth_names.add(name)
        print(f'{p}: temporal {cfg.get("temporal", "none")}, pooling {cfg["pooling"]}', flush=True)
    return subm.rank_ensemble(preds, smooth_names, smooth_w)

def main():
    ap = argparse.ArgumentParser(description='Predict soundscapes with an ensemble of trained models and write a submission')
    ap.add_argument('--data-root', required=True, help='competition data folder')
    ap.add_argument('--ckpt', nargs='+', required=True, help='last.pt of each model in the ensemble')
    ap.add_argument('--scapes-dir', help='folder with .ogg files (default: <data-root>/test_soundscapes)')
    ap.add_argument('--out', default='submission.csv')
    a = ap.parse_args()

    data_root = Path(a.data_root)
    scape_dir = Path(a.scapes_dir) if a.scapes_dir else data_root / subm.TEST_DIR
    files = [p.name for p in subm.list_test_files(scape_dir)]
    if not files:
        raise FileNotFoundError(f'no .ogg files in {scape_dir}')
    species = subm.species_columns(data_root)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pred = predict_ensemble(a.ckpt, files, scape_dir, species, device)
    sub = subm.write_submission(pred['row_id'].tolist(), pred[species].values, species, a.out)
    print(f'saved {sub.shape[0]} rows to {a.out}')

if __name__ == '__main__':
    main()
