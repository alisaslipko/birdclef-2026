"""
Читання аудіо з .ogg.
Вікно читається прямо з файлу, не декодуючи його весь.
Короткі записи доповнюємо: train_audio повтором, саундскейпи нулями.
"""

from pathlib import Path
import numpy as np
import soundfile as sf

SR = 32000
WIN_SEC = 5
WIN = SR * WIN_SEC
SCAPE_SEC = 60
N_SCAPE_WIN = SCAPE_SEC // WIN_SEC

def audio_info(path: str | Path) -> tuple[int, int, int]:
    """Довжина, кількість каналів і частота файлу (без декодування)"""
    info = sf.info(str(path))
    return info.frames, info.channels, info.samplerate

def read_audio(path: str | Path, start: int = 0, frames: int = -1) -> np.ndarray:
    """Читає весь файл або frames відліків від start."""
    x, sr = sf.read(str(path), start=start, frames=frames, dtype='float32', always_2d=False)
    if sr != SR:
        raise ValueError(f'{path}: sample rate {sr} != {SR}')
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x

def pad_to(x: np.ndarray, n: int = WIN, mode: str = 'repeat') -> np.ndarray:
    """Обрізає або доповнює сигнал до n відліків (повтором або нулями)"""
    if len(x) >= n:
        return x[:n]
    if mode == 'repeat' and len(x) > 0:
        return np.tile(x, int(np.ceil(n / len(x))))[:n]
    return np.pad(x, (0, n - len(x)))

def read_segment(path: str | Path, start: int, n: int = WIN, pad_mode: str = 'repeat') -> np.ndarray:
    return pad_to(read_audio(path, start, n), n, pad_mode)

def random_window(path: str | Path, rng: np.random.Generator, n: int = WIN, pad_mode: str = 'repeat', n_frames: int | None = None) -> np.ndarray:
    frames = n_frames if n_frames is not None else audio_info(path)[0]
    start = int(rng.integers(0, frames - n + 1)) if frames > n else 0
    return read_segment(path, start, n, pad_mode)

def soundscape_windows(path: str | Path, pad_mode: str = 'zero') -> np.ndarray:
    """Ріже 60 с саундскейп на 12 вікон по 5 с. Вікно i відповідає row_id, що закінчується на (i+1)*5 с."""
    x = pad_to(read_audio(path), N_SCAPE_WIN * WIN, pad_mode)
    return x.reshape(N_SCAPE_WIN, WIN)