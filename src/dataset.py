"""Датасети для тренування і валідації.
Приклад для тренування - словник wav, target, mask і, якщо є вчитель, teacher_emb.
mask = 0 - штраф за вид не рахуємо (вторинні види train_audio, усі види нерозмічених файлів).
Валідація - усі 12 вікон кожного файлу val-фолду, метрика рахується лише на вікнах, що мають розмітку.
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset
import audio
import folds as fmod
import perch
import teacher as tch

LENGTHS_CSV = 'train_audio_lengths.csv'

def species_list(root: str | Path) -> list[str]:
    cols = pd.read_csv(Path(root) / 'sample_submission.csv', nrows=0).columns
    return [c for c in cols if c != 'row_id']

def parse_secondary(x) -> list[str]:
    if pd.isna(x) or str(x).strip() in ('', '[]'):
        return []
    return [str(v) for v in ast.literal_eval(str(x))]

def build_lengths_from_features(feat_dir: str | Path, out: str | Path | None = None) -> pd.DataFrame:
    parts = [pd.read_parquet(p, columns=['file', 'n_samples']) for p in sorted(Path(feat_dir).glob('train_audio_*.parquet'))]
    lengths = pd.concat(parts).groupby('file')['n_samples'].sum().rename('n_frames').rename_axis('filename').reset_index()
    if out is not None:
        lengths.to_csv(out, index=False)
    return lengths

def build_lengths_from_audio(audio_dir: str | Path, out: str | Path | None = None, workers: int = 8) -> pd.DataFrame:
    """Довжини файлів train_audio після декодування."""
    audio_dir = Path(audio_dir)
    files = sorted(p.relative_to(audio_dir).as_posix() for p in audio_dir.glob('*/*.ogg'))
    with ThreadPoolExecutor(workers) as ex:
        n_frames = list(ex.map(lambda f: len(audio.read_audio(audio_dir / f)), files))
    lengths = pd.DataFrame({'filename': files, 'n_frames': n_frames})
    if out is not None:
        lengths.to_csv(out, index=False)
    return lengths

def train_audio_table(root: str | Path, lengths: pd.DataFrame) -> pd.DataFrame:
    """Таблиця train_audio з довжинами файлів і списками видів."""
    tr = pd.read_csv(Path(root) / 'train.csv')
    tr['primary_label'] = tr['primary_label'].astype(str)
    tr['secondary'] = tr['secondary_labels'].map(parse_secondary)
    tr = tr.merge(lengths, on='filename', how='left')
    if tr['n_frames'].isna().any():
        missing = tr.loc[tr['n_frames'].isna(), 'filename'].tolist()
        raise ValueError(f'{len(missing)} files without length, e.g. {missing[:3]}')
    tr['n_frames'] = tr['n_frames'].astype(int)
    return tr[['filename', 'primary_label', 'secondary', 'n_frames', 'collection']]

def unlabeled_files(scape_dir: str | Path, labeled: set[str], exclude_groups: set[str]) -> list[str]:
    """Нерозмічені саундскейпи без файлів з груп val-фолду."""
    files = sorted(p.name for p in Path(scape_dir).glob('*.ogg') if p.name not in labeled)
    groups = fmod.file_groups(files)
    return groups.loc[~groups['group'].isin(exclude_groups), 'filename'].tolist()

def first_rows(part: tch.TeacherPart, files: list[str]) -> np.ndarray:
    """Номер першого вікна кожного файлу в масиві вчителя."""
    missing = [f for f in files if f not in part.first_row]
    if missing:
        raise ValueError(f'{len(missing)} files have no teacher embeddings, e.g. {missing[:3]}')
    return np.array([part.first_row[f] for f in files], dtype=np.int64)

class BackgroundPool:
    """Фонові вікна нерозмічених саундскейпів з найнижчим балом Perch по наших видах."""

    def __init__(self, files: list[str], scape_dir: str | Path, perch_dir: str | Path, quiet_quantile: float = 0.5, snr_db: tuple[float, float] = (0.0, 20.0)):
        perch_dir = Path(perch_dir)
        idx = pd.read_csv(perch_dir / 'scapes_index.csv')
        scores = np.load(perch_dir / 'scapes_scores.npy', mmap_mode='r')
        keep = idx['filename'].isin(set(files)).to_numpy()
        if not keep.any():
            raise ValueError('no background files found in the Perch scapes index')
        top = np.nanmax(np.asarray(scores[keep], dtype=np.float32), axis=1)  
        quiet = top <= np.quantile(top, quiet_quantile)
        sel = idx[keep][quiet]
        self.files = sel['filename'].tolist()
        self.slots = sel['slot'].astype(int).tolist()
        self.scape_dir = Path(scape_dir)
        self.snr_db = snr_db

    def __len__(self):
        return len(self.files)

    def mix(self, wav: np.ndarray) -> np.ndarray:
        """Додає до запису фон з випадковим SNR"""
        j = int(torch.randint(0, len(self.files), (1,)))
        bg = audio.read_segment(self.scape_dir / self.files[j], self.slots[j] * audio.WIN, pad_mode='zero')
        snr = float(torch.empty(1).uniform_(*self.snr_db))
        rms_wav = float(np.sqrt(np.mean(wav ** 2))) + 1e-8
        rms_bg = float(np.sqrt(np.mean(bg ** 2))) + 1e-8
        return (wav + bg * (rms_wav / (rms_bg * 10 ** (snr / 20)))).astype(np.float32)

class TrainAudioDataset(Dataset):
    """Випадкові 5 с вікна train_audio, вторинні види замасковані."""

    def __init__(self, table: pd.DataFrame, audio_dir: str | Path, species: list[str],
                 grid_hop: int | None = None, teacher: tch.TeacherPart | None = None,
                 background: BackgroundPool | None = None, bg_prob: float = 0.0):
        self.audio_dir = Path(audio_dir)
        idx = {s: i for i, s in enumerate(species)}
        self.n_cls = len(species)
        self.paths = table['filename'].tolist()
        self.n_frames = table['n_frames'].to_numpy()
        self.primary = [idx[s] for s in table['primary_label']]
        self.secondary = [[idx[s] for s in sec if s in idx and s != p] for sec, p in zip(table['secondary'], table['primary_label'])]
        self.grid_hop = grid_hop
        self.background = background
        self.bg_prob = bg_prob
        self.n_grid = (None if grid_hop is None else
                       np.array([len(perch.grid_starts(int(n), hop=grid_hop)) for n in self.n_frames]))
        self.teacher = teacher
        self.teacher_row0 = None
        if teacher is not None:
            if grid_hop is None:
                raise ValueError('teacher embeddings exist only for grid windows, set grid_hop')
            self.teacher_row0 = first_rows(teacher, self.paths)
            n_teacher = np.array([teacher.n_windows[f] for f in self.paths])
            steps = {teacher.step[f] for f in self.paths} - {0} #0 файл з одним вікном
            if steps - {grid_hop} or not np.array_equal(n_teacher, self.n_grid):
                raise ValueError(f'teacher grid (steps {sorted(steps)}) does not match grid_hop={grid_hop}')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        n = int(self.n_frames[i])
        if self.grid_hop is None:
            k, start = None, (int(torch.randint(0, n - audio.WIN + 1, (1,))) if n > audio.WIN else 0)
        else:
            k = int(torch.randint(0, int(self.n_grid[i]), (1,))) #номер вікна сітки
            start = k * self.grid_hop
        wav = audio.read_segment(self.audio_dir / self.paths[i], start, pad_mode='repeat')
        if self.background is not None and float(torch.rand(1)) < self.bg_prob:
            wav = self.background.mix(wav)
        target = torch.zeros(self.n_cls)
        target[self.primary[i]] = 1.0
        mask = torch.ones(self.n_cls)
        mask[self.secondary[i]] = 0.0
        item = {'wav': torch.from_numpy(wav), 'target': target, 'mask': mask}
        if self.teacher is not None:
            item['teacher_emb'] = tch.teacher_vector(self.teacher, int(self.teacher_row0[i]) + k)
        return item

class ScapeSegmentDataset(Dataset):
    """Розмічені 5 с сегменти саундскейпів для тренування."""

    def __init__(self, seg: pd.DataFrame, scape_dir: str | Path, species: list[str],
                 teacher: tch.TeacherPart | None = None):
        self.scape_dir = Path(scape_dir)
        idx = {s: i for i, s in enumerate(species)}
        self.n_cls = len(species)
        self.files = seg['filename'].tolist()
        self.slots = seg['slot'].astype(int).tolist()
        self.labels = [[idx[s] for s in labels] for labels in seg['labels']]
        self.teacher = teacher
        self.teacher_row0 = None
        if teacher is not None:
            self.teacher_row0 = first_rows(teacher, self.files)
            steps = {teacher.step[f] for f in self.files}
            if steps != {audio.WIN}:
                raise ValueError(f'teacher soundscape windows have steps {sorted(steps)}, expected {audio.WIN}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        wav = audio.read_segment(self.scape_dir / self.files[i], self.slots[i] * audio.WIN, pad_mode='zero')
        target = torch.zeros(self.n_cls)
        target[self.labels[i]] = 1.0
        item = {'wav': torch.from_numpy(wav), 'target': target, 'mask': torch.ones(self.n_cls)}
        if self.teacher is not None:
            item['teacher_emb'] = tch.teacher_vector(self.teacher, int(self.teacher_row0[i]) + self.slots[i])
        return item

class UnlabeledScapeDataset(Dataset):
    """Нерозмічені саундскейпи, випадкове вікно файлу, ціль - ембедінг вчителя."""

    def __init__(self, files: list[str], scape_dir: str | Path, species: list[str], teacher: tch.TeacherPart):
        self.scape_dir = Path(scape_dir)
        self.n_cls = len(species)
        self.files = list(files)
        self.teacher = teacher
        self.teacher_row0 = first_rows(teacher, self.files)
        n_win = {teacher.n_windows[f] for f in self.files}
        steps = {teacher.step[f] for f in self.files}
        if n_win != {audio.N_SCAPE_WIN} or steps != {audio.WIN}:
            raise ValueError(f'teacher soundscape windows: counts {sorted(n_win)}, steps {sorted(steps)}; '
                             f'expected {audio.N_SCAPE_WIN} windows with step {audio.WIN}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        k = int(torch.randint(0, audio.N_SCAPE_WIN, (1,))) 
        wav = audio.read_segment(self.scape_dir / self.files[i], k * audio.WIN, pad_mode='zero')
        return {'wav': torch.from_numpy(wav), 'target': torch.zeros(self.n_cls),
                'mask': torch.zeros(self.n_cls),
                'teacher_emb': tch.teacher_vector(self.teacher, int(self.teacher_row0[i]) + k)}

class ScapeFileDataset(Dataset):
    """Цілі саундскейпи для валідації та інференсу: 12 вікон звуку і назва файлу."""

    def __init__(self, files: list[str], scape_dir: str | Path):
        self.scape_dir = Path(scape_dir)
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        wav = audio.soundscape_windows(self.scape_dir / self.files[i])
        return torch.from_numpy(wav), Path(self.files[i]).stem

def collate_files(batch):
    """Склеює вікна батчу файлів і дає row_id у форматі сабміту."""
    wavs = torch.cat([w for w, _ in batch])
    row_ids = [f'{stem}_{(k + 1) * audio.WIN_SEC}' for _, stem in batch for k in range(audio.N_SCAPE_WIN)]
    return wavs, row_ids

def build_fold(fold: int | None, root: str | Path, folds: pd.DataFrame, seg: pd.DataFrame,
               ta_table: pd.DataFrame, species: list[str],
               max_train_audio: int | None = None, seed: int = 0, scape_repeat: int = 1,
               grid_hop: int | None = None, teacher_dir: str | Path | None = None,
               unlabeled: bool = False, bg_prob: float = 0.0, bg_dir: str | Path | None = None,
               bg_quiet_quantile: float = 0.5, bg_snr_db: tuple[float, float] = (0.0, 20.0)
               ) -> tuple[ConcatDataset, ScapeFileDataset | None]:
    """Збирає train і val для одного фолду, fold=None - усі дані без валідації."""
    root = Path(root)
    scape_dir = root / 'train_soundscapes'
    fold_of = folds.set_index('filename')['fold']
    labeled = set(fold_of.index)
    if fold is None:
        train_files, val_files = labeled, []
    else:
        train_files = set(fold_of.index[fold_of != fold])
        val_files = sorted(fold_of.index[fold_of == fold])

    ta = ta_table if max_train_audio is None else ta_table.sample(n=min(max_train_audio, len(ta_table)), random_state=seed)
    if scape_repeat < 1:
        raise ValueError(f'scape_repeat must be >= 1, got {scape_repeat}')
    ta_teacher = sc_teacher = None
    if teacher_dir is not None:
        ta_teacher = tch.load_part(teacher_dir, 'train_audio')
        sc_teacher = tch.load_part(teacher_dir, 'scapes')
    scape_ds = ScapeSegmentDataset(seg[seg['filename'].isin(train_files)], scape_dir, species, teacher=sc_teacher)
    val_groups = set() if fold is None else set(folds.loc[folds['fold'] == fold, 'group'])
    background = None
    if bg_prob > 0:
        if bg_dir is None:
            raise ValueError('bg_prob > 0 needs bg_dir (Perch scapes scores pick quiet background windows)')
        bg_files = unlabeled_files(scape_dir, labeled, val_groups)
        background = BackgroundPool(bg_files, scape_dir, bg_dir, bg_quiet_quantile, bg_snr_db)
    ta_ds = TrainAudioDataset(ta, root / 'train_audio', species, grid_hop=grid_hop, teacher=ta_teacher, background=background, bg_prob=bg_prob)
    parts = [ta_ds] + [scape_ds] * scape_repeat
    if unlabeled:
        if sc_teacher is None:
            raise ValueError('unlabeled soundscapes need teacher_dir: the teacher is their only target')
        unl_files = unlabeled_files(scape_dir, labeled, val_groups)
        parts.append(UnlabeledScapeDataset(unl_files, scape_dir, species, sc_teacher))
    train_ds = ConcatDataset(parts)
    val_ds = ScapeFileDataset(val_files, scape_dir) if val_files else None
    return train_ds, val_ds

def main():
    ap = argparse.ArgumentParser(description='Build train_audio_lengths.csv from the audio files')
    ap.add_argument('--root', required=True, help='competition data folder')
    ap.add_argument('--out', default=LENGTHS_CSV)
    a = ap.parse_args()
    lengths = build_lengths_from_audio(Path(a.root) / 'train_audio', a.out)
    print(f'saved {len(lengths)} files to {a.out}')

if __name__ == '__main__':
    main()
