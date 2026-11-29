"""
Модель: мел-спектрограма, CNN, часовий блок і голова на 234 види.
Блоки вибираються з конфігу: temporal - none або gru, pooling - mean або attention, spec_augment - так або ні.
Крім логітів forward повертає emb - вектор вікна з CNN до часового блоку; дистиляція по ньому рахується в train.py.
"""

import timm
import torch
from torch import nn
from torchaudio.transforms import FrequencyMasking, TimeMasking
from features import MelConfig, MelFrontend

TEMPORAL_BLOCKS = ('none', 'gru')
POOLINGS = ('mean', 'attention')
SPEC_FREQ_MASK = 16 #мел-смуг
SPEC_TIME_MASK = 50 #кадрів (0.5 с)
SPEC_N_MASKS = 2

class TemporalGRU(nn.Module):
    """Двонаправлений GRU по часу із залишковим з'єднанням, на старті пропускає вхід без змін."""

    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.up = nn.Linear(2 * hidden, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)                    
        y, _ = self.gru(self.norm(x))
        return (x + self.up(y)).transpose(1, 2)

def build_temporal(name: str, dim: int, gru_hidden: int) -> nn.Module:
    """Часовий блок за назвою з конфігу."""
    if name == 'none':
        return nn.Identity()                    
    if name == 'gru':
        return TemporalGRU(dim, gru_hidden)
    raise ValueError(f'unknown temporal block {name!r}, expected one of {TEMPORAL_BLOCKS}')

class AudioClassifier(nn.Module):
    def __init__(self, n_classes: int = 234, backbone: str = 'efficientnet_b0',
                 pretrained: bool = True, pooling: str = 'mean', drop_rate: float = 0.2,
                 temporal: str = 'none', gru_hidden: int = 256, spec_augment: bool = False,
                 mel_cfg: MelConfig = MelConfig()):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f'unknown pooling {pooling!r}, expected one of {POOLINGS}')
        self.pooling = pooling
        self.amp = False
        self.frontend = MelFrontend(mel_cfg)             
        self.spec_augment = (nn.Sequential(*[FrequencyMasking(SPEC_FREQ_MASK, iid_masks=True) for _ in range(SPEC_N_MASKS)],
                                           *[TimeMasking(SPEC_TIME_MASK, iid_masks=True) for _ in range(SPEC_N_MASKS)])
                             if spec_augment else None)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=1, num_classes=0, global_pool='')
        n_feat = self.backbone.num_features
        self.temporal = build_temporal(temporal, n_feat, gru_hidden)
        self.dropout = nn.Dropout(drop_rate)
        if pooling == 'mean':
            self.head = nn.Linear(n_feat, n_classes)
        else:
            self.att = nn.Conv1d(n_feat, n_classes, kernel_size=1)
            self.cla = nn.Conv1d(n_feat, n_classes, kernel_size=1)

    def forward(self, wav: torch.Tensor) -> dict:
        """Логіти, emb і time_feats. ознаки CNN до часового блоку."""
        dev = wav.device.type
        with torch.autocast(device_type=dev, enabled=False):
            spec = self.frontend(wav.float())            
            if self.spec_augment is not None and self.training:
                spec = self.spec_augment(spec)
        with torch.autocast(device_type=dev, enabled=self.amp and dev == 'cuda'):
            fmap = self.backbone(spec)                    
            time_feats = fmap.mean(dim=2)                   
            emb = time_feats.mean(dim=2)           
            x = self.temporal(time_feats)
            logits = self._head(x)
        return {'logits': logits, 'emb': emb, 'time_feats': time_feats}

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        """Логіти з ознак по часу."""
        if self.pooling == 'mean':
            return self.head(self.dropout(x.mean(dim=2)))
        x = self.dropout(x)
        att = torch.softmax(torch.tanh(self.att(x)), dim=-1)   
        return (att * self.cla(x)).sum(dim=-1)                

    def param_groups(self, lr: float, head_lr_mult: float = 10.0, weight_decay: float = 1e-2) -> list[dict]:
        """Групи параметрів для AdamW: CNN і часовий блок з lr, голова з lr * head_lr_mult."""
        backbone = list(self.backbone.parameters())
        temporal = list(self.temporal.parameters())
        ids = {id(p) for p in backbone + temporal}
        head = [p for p in self.parameters() if id(p) not in ids]
        groups = [{'params': backbone, 'lr': lr, 'weight_decay': weight_decay}]
        if temporal:                                      
            groups.append({'params': temporal, 'lr': lr, 'weight_decay': weight_decay})
        groups.append({'params': head, 'lr': lr * head_lr_mult, 'weight_decay': weight_decay})
        return groups
