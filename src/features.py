"""
Лог-мел-спектрограма, рахується всередині моделі.
Кожну спектрограму нормалізуємо окремо.
"""

from dataclasses import dataclass, asdict
import torch
import torchaudio

@dataclass(frozen=True)
class MelConfig:
    sample_rate: int = 32000
    n_fft: int = 2048
    hop_length: int = 320
    n_mels: int = 128
    f_min: float = 50.0
    f_max: float = 16000.0
    top_db: float = 80.0

class MelFrontend(torch.nn.Module):
    """Нормалізована лог-мел-спектрограма з хвилі, форма (B, 1, n_mels, frames)"""

    def __init__(self, cfg: MelConfig = MelConfig(), normalize: bool = True):
        super().__init__()
        self.cfg = cfg
        self.normalize = normalize
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=cfg.sample_rate, n_fft=cfg.n_fft, hop_length=cfg.hop_length, n_mels=cfg.n_mels, f_min=cfg.f_min, f_max=cfg.f_max, power=2.0)
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype='power', top_db=cfg.top_db)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        #4D, щоб top_db рахувався для кожного прикладу, а не для всього батча
        x = self.to_db(self.mel(wav).unsqueeze(1))
        if self.normalize:
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) / (std + 1e-6)
        return x

    def describe(self) -> dict:
        d = asdict(self.cfg)
        d['frames_per_5s'] = 5 * self.cfg.sample_rate // self.cfg.hop_length + 1
        d['normalize'] = self.normalize
        return d
