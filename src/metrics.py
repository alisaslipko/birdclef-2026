"""Метрика змагання (macro ROC-AUC по видах з позитивами) і її варіанти для локальної валідації.
Рахуємо трьома способами:
- within-fold - AUC виду в кожному фолді, де він має позитиви, середнє по цих фолдах, потім по видах;
- pooled - AUC виду по всіх сегментах разом, потім середнє по видах;
- fold-mean - macro AUC у кожному фолді, потім середнє фолдів.
main - види, які модель могла вивчити, full - усі види з позитивами.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from audio import WIN_SEC
from folds import species_stats

def row_id(filename: str, slot: int) -> str:
    """row_id сегмента у форматі сабміту."""
    return f'{Path(filename).stem}_{(int(slot) + 1) * WIN_SEC}'

def label_matrix(seg: pd.DataFrame, species: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Матриця міток 0/1 (рядки row_id, колонки види) і назва файлу кожного рядка."""
    rid = [row_id(f, s) for f, s in zip(seg['filename'], seg['slot'])]
    col = {sp: j for j, sp in enumerate(species)}
    y = np.zeros((len(seg), len(species)), dtype=np.int8)
    for i, labels in enumerate(seg['labels']):
        for sp in labels:
            if sp not in col:
                raise KeyError(f'label {sp!r} is not among prediction columns')
            y[i, col[sp]] = 1
    return pd.DataFrame(y, index=rid, columns=species), pd.Series(list(seg['filename']), index=rid)

def per_class_auc(y: pd.DataFrame, p: pd.DataFrame) -> pd.Series:
    """ROC-AUC кожного виду, NaN, якщо немає позитивів або негативів."""
    out = {}
    for c in y.columns:
        n_pos = int(y[c].sum())
        out[c] = (roc_auc_score(y[c].values, p[c].values)
                  if 0 < n_pos < len(y) else np.nan)
    return pd.Series(out, name='auc')

def bce_loss(pred: pd.DataFrame, seg_subset: pd.DataFrame, eps: float = 1e-7) -> float:
    """Середня BCE передбачень на розмічених сегментах (val_loss)."""
    species = [c for c in pred.columns if c != 'row_id']
    y, _ = label_matrix(seg_subset, species)
    p = align(pred, y).values.clip(eps, 1 - eps)
    yv = y.values
    return float(-(yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean())

def align(pred: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """Передбачення для розмічених рядків y; помилка, якщо якогось бракує."""
    p = pred.set_index('row_id') if 'row_id' in pred.columns else pred
    missing = y.index.difference(p.index)
    if len(missing):
        raise ValueError(f'{len(missing)} labeled rows have no prediction, e.g. {list(missing[:3])}')
    return p.loc[y.index, y.columns].astype(float)

def main_species_set(seg: pd.DataFrame, folds: pd.DataFrame, train_species: set[str]) -> set[str]:
    st = species_stats(seg, folds, train_species)
    return set(st.index[st['main_metric']])

def quick_scores(pred: pd.DataFrame, seg_subset: pd.DataFrame, main_species: set[str]) -> dict:
    """main і full macro AUC на частині сегментів."""
    species = [c for c in pred.columns if c != 'row_id']
    y, _ = label_matrix(seg_subset, species)
    auc = per_class_auc(y, align(pred, y)).dropna()
    main = auc[auc.index.isin(main_species)]
    return {'main_auc': float(main.mean()), 'full_auc': float(auc.mean()), 'n_main': len(main), 'n_full': len(auc)}

def per_fold_class_auc(y: pd.DataFrame, p: pd.DataFrame, fold_of: pd.Series) -> pd.DataFrame:
    """AUC кожного виду окремо в кожному фолді (рядки види, колонки фолди)."""
    cols = {}
    for f in sorted(fold_of.unique()):
        rows = fold_of.index[fold_of == f]
        cols[int(f)] = per_class_auc(y.loc[rows], p.loc[rows])
    return pd.DataFrame(cols)

def evaluate(pred: pd.DataFrame, seg: pd.DataFrame, folds: pd.DataFrame, train_species: set[str], taxonomy: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Повна оцінка OOF: три способи AUC для main і full та таблиця по видах."""
    species = [c for c in pred.columns if c != 'row_id']
    y, file_of = label_matrix(seg, species)
    p = align(pred, y)
    fold_of = file_of.map(folds.set_index('filename')['fold'])

    st = species_stats(seg, folds, train_species)
    taxon = taxonomy.assign(primary_label=taxonomy['primary_label'].astype(str)).set_index('primary_label')['class_name']
    by_fold = per_fold_class_auc(y, p, fold_of)

    pc = pd.DataFrame({'auc_within': by_fold.mean(axis=1),
                       'auc_pooled': per_class_auc(y, p),
                       'n_folds_pos': by_fold.notna().sum(axis=1),
                       'positives': y.sum()})
    pc['taxon'] = taxon.reindex(pc.index).values
    pc['in_train_audio'] = pc.index.isin(train_species)
    pc['main_metric'] = st['main_metric'].reindex(pc.index).fillna(False).astype(bool)
    scored = pc[pc['auc_within'].notna()]
    is_main = scored['main_metric']

    main_idx = scored.index[is_main]
    fold_main = by_fold.loc[by_fold.index.isin(main_idx)].mean()
    fold_full = by_fold.mean()

    summary = {
        'within_main': float(scored.loc[is_main, 'auc_within'].mean()),
        'within_full': float(scored['auc_within'].mean()),
        'pooled_main': float(scored.loc[is_main, 'auc_pooled'].mean()),
        'pooled_full': float(scored['auc_pooled'].mean()),
        'foldmean_main': float(fold_main.mean()),
        'foldmean_full': float(fold_full.mean()),
        'n_main': int(is_main.sum()),
        'n_full': len(scored),
        'fold_main': {int(k): round(float(v), 4) for k, v in fold_main.items()},
        'fold_full': {int(k): round(float(v), 4) for k, v in fold_full.items()},
        'fold_main_std': float(fold_main.std(ddof=0)),
    }
    return summary, pc.sort_values('auc_within')

def format_summary(s: dict) -> str:
    """Текстовий звіт з результатами evaluate."""
    lines = [f"within-fold AUC (PRIMARY): main {s['within_main']:.4f} ({s['n_main']} sp) | "
             f"full {s['within_full']:.4f} ({s['n_full']} sp)",
             f"pooled OOF AUC:            main {s['pooled_main']:.4f} | full {s['pooled_full']:.4f}",
             f"fold-mean AUC:             main {s['foldmean_main']:.4f} | full {s['foldmean_full']:.4f}",
             f"per-fold main AUC: {s['fold_main']} | std {s['fold_main_std']:.4f}"]
    return '\n'.join(lines)
