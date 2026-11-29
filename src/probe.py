"""Перевірка Perch як вчителя на збережених ембедінгах і балах: probe-голова поверх ембедінгів і AUC балів Perch без донавчання."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
import metrics
from train import masked_bce

@dataclass
class PerchSet:
    """Збережені ембедінги, бали й індекс однієї частини даних."""
    emb: np.ndarray
    scores: np.ndarray
    index: pd.DataFrame
    species: pd.DataFrame

def load_perch_set(perch_dir: str | Path, prefix: str) -> PerchSet:
    d = Path(perch_dir)
    return PerchSet(emb=np.load(d / f'{prefix}_emb.npy', mmap_mode='r'),
                    scores=np.load(d / f'{prefix}_scores.npy', mmap_mode='r'),
                    index=pd.read_csv(d / f'{prefix}_index.csv'),
                    species=pd.read_csv(d / f'{prefix}_species.csv', dtype={'primary_label': str}))

def scores_in_order(ps: PerchSet, species: list[str], rows=slice(None)) -> np.ndarray:
    """Бали Perch у порядку наших видів."""
    order = pd.Index(ps.species['primary_label']).get_indexer(species)
    if (order < 0).any():
        raise ValueError(f'{(order < 0).sum()} species missing in perch species file')
    return np.asarray(ps.scores[rows], dtype=np.float32)[:, order]

def file_spans(index: pd.DataFrame) -> pd.DataFrame:
    """Перший рядок і кількість вікон кожного файлу."""
    g = index.reset_index().groupby('filename', sort=False)['index']
    spans = pd.DataFrame({'first': g.min(), 'count': g.size()})
    if not (g.max() - g.min() + 1 == spans['count']).all():
        raise ValueError('rows of a file are not contiguous in index')
    return spans

def record_targets(ta_table: pd.DataFrame, species: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Мітки й маска записів train_audio: основний вид 1, вторинні замасковані."""
    col = {s: j for j, s in enumerate(species)}
    y = np.zeros((len(ta_table), len(species)), dtype=np.float32)
    m = np.ones_like(y)
    for i, (p, sec) in enumerate(zip(ta_table['primary_label'], ta_table['secondary'])):
        y[i, col[p]] = 1.0
        m[i, [col[s] for s in sec if s in col and s != p]] = 0.0
    return y, m

@dataclass
class ProbeConfig:
    head: str = 'linear' #linear або mlp
    hidden: int = 512
    drop_rate: float = 0.2
    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42

def make_head(cfg: ProbeConfig, n_in: int, n_out: int) -> nn.Module:
    """Голова probe: лінійний шар або MLP з одним прихованим шаром."""
    if cfg.head == 'linear':
        return nn.Linear(n_in, n_out)
    if cfg.head == 'mlp':
        return nn.Sequential(nn.Linear(n_in, cfg.hidden), nn.ReLU(), nn.Dropout(cfg.drop_rate), nn.Linear(cfg.hidden, n_out))
    raise ValueError(f'unknown head {cfg.head!r}')

def emb_stats(ps: PerchSet, spans: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Середнє і std ембедінгів по першому вікну кожного запису."""
    x = np.asarray(ps.emb[np.sort(spans['first'].to_numpy())], dtype=np.float32)
    return x.mean(0), x.std(0) + 1e-6

def run_probe_fold(fold: int, cfg: ProbeConfig, ta: PerchSet, sc: PerchSet, ta_table: pd.DataFrame,
                   seg: pd.DataFrame, folds: pd.DataFrame, species: list[str],
                   main_species: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Тренує probe на одному фолді. Повертає OOF і лог по епохах."""
    torch.manual_seed(cfg.seed + fold)
    rng = np.random.default_rng(cfg.seed + fold)

    spans = file_spans(ta.index).reindex(ta_table['filename'])
    if spans['first'].isna().any():
        raise ValueError(f"{spans['first'].isna().sum()} train_audio files have no perch windows")
    first, count = spans['first'].to_numpy(int), spans['count'].to_numpy(int)
    y_ta, m_ta = record_targets(ta_table, species)

    fold_of = folds.set_index('filename')['fold']
    sc_row = pd.Series(np.arange(len(sc.index)), index=pd.MultiIndex.from_frame(sc.index[['filename', 'slot']]))
    seg_tr = seg[seg['filename'].map(fold_of) != fold]
    rows_tr = sc_row.loc[list(zip(seg_tr['filename'], seg_tr['slot']))].to_numpy()
    y_sc, _ = metrics.label_matrix(seg_tr, species)
    y_sc = y_sc.to_numpy(np.float32)
    val_files = sorted(fold_of.index[fold_of == fold])
    val_idx = sc.index[sc.index['filename'].isin(val_files)]
    seg_val = seg[seg['filename'].isin(val_files)]

    mu, sd = emb_stats(ta, spans)
    def x_of(ps: PerchSet, rows: np.ndarray) -> torch.Tensor:
        return torch.from_numpy((np.asarray(ps.emb[np.sort(rows)], np.float32)[np.argsort(np.argsort(rows))] - mu) / sd)

    x_sc_tr = x_of(sc, rows_tr)
    x_val = x_of(sc, val_idx.index.to_numpy())
    y_all = torch.from_numpy(np.concatenate([y_ta, y_sc]))
    m_all = torch.from_numpy(np.concatenate([m_ta, np.ones_like(y_sc)]))

    head = make_head(cfg, ta.emb.shape[1], len(species))
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    log = []
    for epoch in range(cfg.epochs):
        head.train()
        pick = first + (rng.random(len(first)) * count).astype(int)
        x_all = torch.cat([x_of(ta, pick), x_sc_tr])
        perm = torch.randperm(len(x_all))
        loss_sum, n = 0.0, 0
        for k in range(0, len(perm), cfg.batch_size):
            b = perm[k:k + cfg.batch_size]
            loss = masked_bce(head(x_all[b]), y_all[b], m_all[b])
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum, n = loss_sum + loss.item(), n + 1
        head.eval()
        with torch.no_grad():
            p_val = torch.sigmoid(head(x_val)).numpy()
        oof = pd.DataFrame(p_val, columns=species)
        oof.insert(0, 'row_id', [metrics.row_id(f, s) for f, s in zip(val_idx['filename'], val_idx['slot'])])
        sc_q = metrics.quick_scores(oof, seg_val, main_species)
        log.append({'fold': fold, 'epoch': epoch, 'train_loss': loss_sum / n,
                    'val_loss': metrics.bce_loss(oof, seg_val),
                    'val_main_auc': sc_q['main_auc'], 'val_full_auc': sc_q['full_auc']})
    return oof, pd.DataFrame(log)

def run_probe(cfg: ProbeConfig, ta: PerchSet, sc: PerchSet, ta_table: pd.DataFrame, seg: pd.DataFrame,
              folds: pd.DataFrame, species: list[str], main_species: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Probe на всіх фолдах. Повертає OOF і лог."""
    parts, logs = [], []
    for fold in sorted(folds['fold'].unique()):
        oof, log = run_probe_fold(int(fold), cfg, ta, sc, ta_table, seg, folds, species, main_species)
        parts.append(oof); logs.append(log)
        last = log.iloc[-1]
        print(f"{cfg.head} fold {fold}: val_main_auc {last['val_main_auc']:.4f} | val_loss {last['val_loss']:.4f}",
              flush=True)
    return pd.concat(parts, ignore_index=True), pd.concat(logs, ignore_index=True)

def perch_record_auc(ta: PerchSet, ta_table: pd.DataFrame, species: list[str]) -> pd.DataFrame:
    """AUC Perch по записах train_audio: бал запису - максимум по його вікнах."""
    spans = file_spans(ta.index)
    s = scores_in_order(ta, species)
    rec = pd.DataFrame(np.maximum.reduceat(s, spans['first'].to_numpy()), index=spans.index, columns=species)
    rec = rec.loc[ta_table['filename']].to_numpy()
    y, m = record_targets(ta_table, species)
    rows = []
    for j, sp in enumerate(species):
        keep = m[:, j] > 0
        n_pos = int(y[keep, j].sum())
        ok = not np.isnan(rec[keep, j]).any() and 0 < n_pos < keep.sum()
        rows.append({'species': sp, 'auc_record': roc_auc_score(y[keep, j], rec[keep, j]) if ok else np.nan, 'n_records': n_pos})
    return with_match(pd.DataFrame(rows).set_index('species'), ta)

def perch_scape_auc(sc: PerchSet, seg: pd.DataFrame, species: list[str]) -> pd.DataFrame:
    """AUC Perch по розмічених вікнах саундскейпів."""
    pred = pd.DataFrame(scores_in_order(sc, species), columns=species)
    pred.insert(0, 'row_id', [metrics.row_id(f, s) for f, s in zip(sc.index['filename'], sc.index['slot'])])
    y, _ = metrics.label_matrix(seg, species)
    p = pred.set_index('row_id').loc[y.index, species]
    no_score = p.columns[p.isna().any()]
    auc = metrics.per_class_auc(y, p.fillna(0.0))
    auc[auc.index.isin(no_score)] = np.nan #
    out = pd.DataFrame({'auc_window': auc, 'positives': y.sum()})
    return with_match(out, sc)

def with_match(df: pd.DataFrame, ps: PerchSet) -> pd.DataFrame:
    """Додає спосіб зіставлення виду з Perch і групу (class_name)."""
    info = ps.species.set_index('primary_label')[['match', 'class_name']]
    return df.join(info)
