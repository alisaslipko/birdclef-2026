"""Сабміт: row_id тесту, постобробка передбачень і запис submission.csv."""

from pathlib import Path
import numpy as np
import pandas as pd
from audio import WIN_SEC, SCAPE_SEC

SAMPLE_SUB = 'sample_submission.csv'
TEST_DIR = 'test_soundscapes'

def list_test_files(test_dir: str | Path) -> list[Path]:
    return sorted(Path(test_dir).glob('*.ogg'))

def make_row_ids(files) -> list[str]:
    return [f'{Path(f).stem}_{end}'
            for f in files for end in range(WIN_SEC, SCAPE_SEC + 1, WIN_SEC)]

def species_columns(root: str | Path) -> list[str]:
    cols = pd.read_csv(Path(root) / SAMPLE_SUB, nrows=0).columns.tolist()
    return [c for c in cols if c != 'row_id']

def get_row_ids(root: str | Path) -> tuple[list[str], int]:
    """row_id тесту; якщо тестових файлів немає, з sample_submission.csv."""
    files = list_test_files(Path(root) / TEST_DIR)
    if files:
        return make_row_ids(files), len(files)
    return pd.read_csv(Path(root) / SAMPLE_SUB, usecols=['row_id'])['row_id'].tolist(), 0

def smooth_windows(pred: pd.DataFrame, weights: tuple[float, float, float] = (0.25, 0.5, 0.25)) -> pd.DataFrame:
    """Згладжує передбачення по сусідніх вікнах одного файлу."""
    stem_end = pred['row_id'].str.rsplit('_', n=1)
    stem_all = stem_end.str[0].to_numpy()
    order = np.lexsort((stem_end.str[1].astype(int).to_numpy(), stem_all))
    species = [c for c in pred.columns if c != 'row_id']
    x = pred[species].to_numpy(dtype=np.float64)[order]
    stem = stem_all[order]
    has_prev = np.r_[False, stem[1:] == stem[:-1]][:, None]
    has_next = np.r_[stem[:-1] == stem[1:], False][:, None]
    prev = np.vstack([x[:1], x[:-1]])
    nxt = np.vstack([x[1:], x[-1:]])
    w_prev, w_self, w_next = weights
    smoothed = np.empty_like(x)
    smoothed[order] = (w_self * x + w_prev * prev * has_prev + w_next * nxt * has_next) / (
        w_self + w_prev * has_prev + w_next * has_next)
    out = pd.DataFrame(smoothed, columns=species, index=pred.index)
    out.insert(0, 'row_id', pred['row_id'].to_numpy())
    return out

def smooth_windows_by_group(pred: pd.DataFrame, kernel_of: dict[str, tuple[float, float, float]], default: tuple[float, float, float] = (0.25, 0.5, 0.25)) -> pd.DataFrame:
    """Згладжування з окремими вагами сусідніх вікон для кожного виду."""
    species = [c for c in pred.columns if c != 'row_id']
    kernels = {sp: kernel_of.get(sp, default) for sp in species}
    out = pred.copy()
    for kernel in set(kernels.values()):
        cols = [sp for sp in species if kernels[sp] == kernel]
        out[cols] = smooth_windows(pred[['row_id'] + cols], kernel)[cols]
    return out

def rank_ensemble(preds: dict[str, pd.DataFrame], smooth_names: set[str] = frozenset(), weights: tuple[float, float, float] = (0.25, 0.5, 0.25)) -> pd.DataFrame:
    """Ансамбль моделей через середнє рангів."""
    names = list(preds)
    first = preds[names[0]]
    species = [c for c in first.columns if c != 'row_id']
    for n in names[1:]:
        if not preds[n]['row_id'].equals(first['row_id']) or [c for c in preds[n].columns if c != 'row_id'] != species:
            raise ValueError(f'model {n!r} has different rows / species order than {names[0]!r}')
    ranks = []
    for n in names:
        p = smooth_windows(preds[n], weights) if n in smooth_names else preds[n]
        ranks.append(p[species].rank(pct=True).to_numpy())
    out = pd.DataFrame(np.mean(ranks, axis=0), columns=species)
    out.insert(0, 'row_id', first['row_id'].to_numpy())
    return out

def write_submission(row_ids, probs: np.ndarray, species: list[str], out: str | Path = 'submission.csv') -> pd.DataFrame:
    """Записує сабміт і перевіряє форму, дублікати й пропуски."""
    probs = np.asarray(probs, dtype=np.float32)
    if probs.shape != (len(row_ids), len(species)):
        raise ValueError(f'probs shape {probs.shape} != ({len(row_ids)}, {len(species)})')
    if not np.isfinite(probs).all():
        raise ValueError('probs contain NaN or inf')
    if len(set(row_ids)) != len(row_ids):
        raise ValueError('duplicate row_id')
    sub = pd.DataFrame(probs, columns=species)
    sub.insert(0, 'row_id', list(row_ids))
    sub.to_csv(out, index=False)
    return sub
