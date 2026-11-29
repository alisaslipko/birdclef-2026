"""Готові ембедінги вчителя для дистиляції; читаються з диска по рядках."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PARTS = {'train_audio': 'win', 'scapes': 'slot'}

_OPEN: dict[str, np.ndarray] = {} #відкриті масиви ембедінгів у цьому процесі

@dataclass
class TeacherPart:
    """Ембедінги однієї частини даних і де в масиві починається кожен файл."""
    emb_path: Path
    first_row: dict[str, int]
    n_windows: dict[str, int]
    step: dict[str, int]         
    dim: int

def load_part(teacher_dir: str | Path, part: str) -> TeacherPart:
    """Читає індекс частини і перевіряє, що вікна кожного файлу йдуть поспіль з рівним кроком."""
    if part not in PARTS:
        raise ValueError(f'unknown part {part!r}, expected one of {list(PARTS)}')
    teacher_dir = Path(teacher_dir)
    idx = pd.read_csv(teacher_dir / f'{part}_index.csv')
    emb_path = teacher_dir / f'{part}_emb.npy'
    emb = np.load(emb_path, mmap_mode='r')
    if len(emb) != len(idx):
        raise ValueError(f'{part}: {len(emb)} embeddings but {len(idx)} index rows')

    k = idx[PARTS[part]].to_numpy()
    rows = np.arange(len(idx))
    first = idx.groupby('filename', sort=False).head(1)
    first_row = dict(zip(first['filename'], first.index))
    if not np.array_equal(rows - idx['filename'].map(first_row).to_numpy(), k):
        raise ValueError(f'{part}: windows of a file are not consecutive 0..n-1 in the index')
    n_windows = idx.groupby('filename', sort=False).size().to_dict()
    step = idx.groupby('filename', sort=False)['start'].agg(lambda s: int(s.iloc[1] - s.iloc[0]) if len(s) > 1 else 0)
    if not np.array_equal(idx['start'].to_numpy(), k * idx['filename'].map(step).to_numpy()):
        raise ValueError(f'{part}: window starts are not k * step')
    return TeacherPart(emb_path=emb_path, first_row=first_row, n_windows=n_windows, step=step.to_dict(), dim=int(emb.shape[1]))

def teacher_vector(part: TeacherPart, row: int) -> torch.Tensor:
    """Вектор вчителя з рядка row."""
    key = str(part.emb_path)
    if key not in _OPEN:
        _OPEN[key] = np.load(part.emb_path, mmap_mode='r')
    return torch.from_numpy(np.asarray(_OPEN[key][row], dtype=np.float32))
