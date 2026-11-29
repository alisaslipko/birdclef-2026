"""Perch_v2 - вчитель, ембедінги і бали по наших видах.
"""

import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable
import numpy as np
import pandas as pd
import audio
from submission import make_row_ids

HOP_TRAIN = audio.WIN // 2
EMB_DIM = 1536
INSECT_CLASS = 'Insect'

def load_perch_classes(perch_dir: str | Path) -> tuple[pd.Series, pd.Series]:
    """Назви і коди eBird класів Perch."""
    assets = Path(perch_dir) / 'assets'
    sci = pd.read_csv(assets / 'labels.csv')['inat2024_fsd50k'].str.strip()
    ebird = pd.read_csv(assets / 'perch_v2_ebird_classes.csv')['ebird2021'].str.strip()
    if len(sci) != len(ebird):
        raise ValueError(f'class files differ in length: {len(sci)} vs {len(ebird)}')
    return sci, ebird

def build_species_map(tax: pd.DataFrame, perch_sci: pd.Series, perch_ebird: pd.Series) -> pd.DataFrame:
    """Зіставляє види з класами Perch: за назвою, кодом eBird, родом або класом Insect."""
    sci_lower = perch_sci.str.lower()
    sci_to_idx = {s: i for i, s in enumerate(sci_lower)}
    ebird_to_idx = {c: i for i, c in enumerate(perch_ebird) if c != 'no_ebird_code'}
    genus = sci_lower.str.split().str[0]
    insect_idx = sci_to_idx.get(INSECT_CLASS.lower())

    rows = []
    for r in tax.itertuples():
        name = r.scientific_name.strip().lower()
        if name in sci_to_idx:
            idx, how = [sci_to_idx[name]], 'scientific_name'
        elif r.class_name == 'Aves' and str(r.primary_label) in ebird_to_idx:
            idx, how = [ebird_to_idx[str(r.primary_label)]], 'ebird_code'
        elif r.class_name == 'Insecta' and 'son' in str(r.primary_label) and insect_idx is not None:

            idx, how = [insect_idx], 'insect_generic'
        else:
            same = np.flatnonzero((genus == name.split()[0]).to_numpy())
            idx, how = (same.tolist(), 'genus') if len(same) else ([], 'none')
        rows.append({'primary_label': str(r.primary_label), 'scientific_name': r.scientific_name,
                     'class_name': r.class_name, 'match': how, 'perch_idx': idx,
                     'perch_names': '; '.join(perch_sci.iloc[idx])})
    return pd.DataFrame(rows)

def species_scores(logits: np.ndarray, sp_map: pd.DataFrame) -> np.ndarray:
    """Бали наших видів з логітів Perch."""
    out = np.full((len(logits), len(sp_map)), np.nan, dtype=np.float32)
    for j, idx in enumerate(sp_map['perch_idx']):
        if len(idx) == 1:
            out[:, j] = logits[:, idx[0]]
        elif len(idx) > 1:
            z = logits[:, idx]
            m = z.max(axis=1, keepdims=True)
            out[:, j] = (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True)))[:, 0]
    return out

def grid_starts(n_frames: int, win: int = audio.WIN, hop: int = HOP_TRAIN) -> np.ndarray:
    """Початки вікон сітки, короткий запис дає одне вікно."""
    if n_frames <= win:
        return np.zeros(1, dtype=np.int64)
    return np.arange(0, n_frames - win + 1, hop, dtype=np.int64)

def train_audio_index(lengths: pd.DataFrame, hop: int = HOP_TRAIN) -> pd.DataFrame:
    parts = []
    for f, n in zip(lengths['filename'], lengths['n_frames']):
        s = grid_starts(int(n), hop=hop)
        parts.append(pd.DataFrame({'filename': f, 'win': np.arange(len(s)), 'start': s}))
    return pd.concat(parts, ignore_index=True)

def scape_index(files: list[str]) -> pd.DataFrame:
    slots = np.arange(audio.N_SCAPE_WIN)
    return pd.DataFrame({'filename': np.repeat(files, len(slots)),
                         'slot': np.tile(slots, len(files)),
                         'start': np.tile(slots * audio.WIN, len(files))})

def read_windows(path: Path, starts: np.ndarray, pad_mode: str) -> np.ndarray:
    x = audio.read_audio(path)
    return np.stack([audio.pad_to(x[s:s + audio.WIN], audio.WIN, pad_mode) for s in starts])

def extract(infer_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
            index: pd.DataFrame, audio_dir: str | Path, sp_map: pd.DataFrame,
            out_prefix: str | Path, pad_mode: str, batch_size: int = 128,
            n_threads: int = 4, log_every_s: float = 120.0) -> None:
    """Рахує ембедінги і бали Perch для всіх вікон index і зберігає їх."""
    out_prefix, audio_dir = Path(out_prefix), Path(audio_dir)
    n = len(index)
    emb = np.lib.format.open_memmap(f'{out_prefix}_emb.npy', mode='w+', dtype=np.float16, shape=(n, EMB_DIM))
    scores = np.lib.format.open_memmap(f'{out_prefix}_scores.npy', mode='w+', dtype=np.float16, shape=(n, len(sp_map)))
    index.to_csv(f'{out_prefix}_index.csv', index=False)
    sp_map.drop(columns='perch_idx').to_csv(f'{out_prefix}_species.csv', index=False)

    groups = [(f, g.index.to_numpy(), g['start'].to_numpy()) for f, g in index.groupby('filename', sort=False)]

    def run(rows: np.ndarray, wavs: np.ndarray) -> None:
        k = len(rows)
        if k < batch_size:
            wavs = np.concatenate([wavs, np.zeros((batch_size - k, audio.WIN), np.float32)])
        e, z = infer_fn(wavs)
        emb[rows] = e[:k].astype(np.float16)
        scores[rows] = species_scores(z[:k], sp_map).astype(np.float16)

    t0 = last = time.perf_counter()
    done = 0
    buf_rows = np.empty(0, dtype=np.int64)
    buf_wavs = np.empty((0, audio.WIN), dtype=np.float32)
    with ThreadPoolExecutor(n_threads) as pool:
        pending = deque()
        it = iter(groups)
        for _ in range(4 * n_threads):
            g = next(it, None)
            if g is not None:
                pending.append((g[1], pool.submit(read_windows, audio_dir / g[0], g[2], pad_mode)))
        while pending:
            rows, fut = pending.popleft()
            g = next(it, None)
            if g is not None:
                pending.append((g[1], pool.submit(read_windows, audio_dir / g[0], g[2], pad_mode)))
            buf_rows = np.concatenate([buf_rows, rows])
            buf_wavs = np.concatenate([buf_wavs, fut.result()])
            while len(buf_rows) >= batch_size:
                run(buf_rows[:batch_size], buf_wavs[:batch_size])
                buf_rows, buf_wavs = buf_rows[batch_size:], buf_wavs[batch_size:]
                done += batch_size
            if time.perf_counter() - last > log_every_s:
                last = time.perf_counter()
                rate = done / (last - t0)
                print(f'{done}/{n} windows | {rate:.0f} w/s | eta {(n - done) / max(rate, 1e-9) / 60:.1f} min',
                      flush=True)
        if len(buf_rows):
            run(buf_rows, buf_wavs)
            done += len(buf_rows)
    emb.flush(); scores.flush()
    print(f'done: {done}/{n} windows in {(time.perf_counter() - t0) / 60:.1f} min, saved to {out_prefix}_*', flush=True)

def predict_scapes(infer_fn: Callable[[np.ndarray], np.ndarray], files: list[str], scape_dir: str | Path, sp_map: pd.DataFrame, batch_files: int = 4) -> pd.DataFrame:
    """Сирий Perch для саундскейпів у форматі сабміту."""
    batch = batch_files * audio.N_SCAPE_WIN
    parts = []
    with ThreadPoolExecutor(1) as pool:
        groups = [files[i:i + batch_files] for i in range(0, len(files), batch_files)]
        read = lambda g: np.concatenate([audio.soundscape_windows(Path(scape_dir) / f) for f in g])
        pending = pool.submit(read, groups[0]) if groups else None
        for i in range(len(groups)):
            wavs = pending.result()
            if i + 1 < len(groups):
                pending = pool.submit(read, groups[i + 1])
            k = len(wavs)
            if k < batch:
                wavs = np.concatenate([wavs, np.zeros((batch - k, audio.WIN), np.float32)])
            parts.append(species_scores(infer_fn(wavs)[:k], sp_map))
    scores = np.nan_to_num(np.concatenate(parts), nan=-30.0)   
    out = pd.DataFrame(scores, columns=sp_map['primary_label'].astype(str).tolist())
    out.insert(0, 'row_id', make_row_ids(files))
    return out

def main():
    import tensorflow as tf
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description='Compute Perch v2 embeddings and species scores for train_audio and soundscapes')
    ap.add_argument('--root', required=True, help='competition data folder')
    ap.add_argument('--perch-dir', required=True, help='Perch v2 SavedModel folder (with saved_model.pb)')
    ap.add_argument('--out', required=True, help='output folder (teacher_dir for training)')
    ap.add_argument('--lengths-csv', default=str(root / 'train_audio_lengths.csv'))
    a = ap.parse_args()
    data_root, perch_dir, out = Path(a.root), Path(a.perch_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print('tf', tf.__version__, '| gpus:', tf.config.list_physical_devices('GPU'))
    model = tf.saved_model.load(str(perch_dir))
    infer = model.signatures['serving_default']
    def infer_fn(batch):
        o = infer(inputs=tf.constant(batch))
        return o['embedding'].numpy(), o['label'].numpy()

    sci, ebird = load_perch_classes(perch_dir)
    sp_map = build_species_map(pd.read_csv(data_root / 'taxonomy.csv'), sci, ebird)
    print(sp_map['match'].value_counts().to_string())
    print(sp_map.loc[sp_map['match'] == 'genus', ['scientific_name', 'perch_names']].to_string(index=False))

    lengths = pd.read_csv(a.lengths_csv)
    scape_files = sorted(p.name for p in (data_root / 'train_soundscapes').glob('*.ogg'))
    ta_idx, sc_idx = train_audio_index(lengths), scape_index(scape_files)
    print(f'windows: train_audio {len(ta_idx)} | soundscapes {len(sc_idx)}')

    extract(infer_fn, sc_idx, data_root / 'train_soundscapes', sp_map, out / 'scapes', pad_mode='zero')
    extract(infer_fn, ta_idx, data_root / 'train_audio', sp_map, out / 'train_audio', pad_mode='repeat')

if __name__ == '__main__':
    main()
