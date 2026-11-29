"""Тренування одного фолду або моделі на всіх даних (fold=None).
Втрата: BCE з маскою; якщо distill_weight > 0, ще й дистиляція до ембедінгів вчителя (Perch).
Результати: <out_dir>/<run_name>/fold<k> або /all: config.json, log.csv, last.pt, oof.csv.
"""

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
import dataset as ds
import folds as fmod
import metrics
from model import AudioClassifier
from inference import predict_files

@dataclass
class TrainConfig:
    run_name: str = 'baseline'
    fold: int | None = 0
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    head_lr_mult: float = 10.0
    weight_decay: float = 1e-2
    warmup_epochs: float = 1.0
    backbone: str = 'efficientnet_b0'
    pretrained: bool = True
    pooling: str = 'mean' #mean або attention
    temporal: str = 'none' #none або gru
    gru_hidden: int = 256
    drop_rate: float = 0.2
    scape_repeat: int = 1  #оверсемплінг сегментів саундскейпів, k повторів за епоху
    grid_hop: int | None = None #крок сітки вікон train_audio у відліках, None - будь-яке місце
    label_weight: float = 1.0 #вага BCE
    distill_weight: float = 0.0
    teacher_dir: str | None = None
    unlabeled: bool = False #додати нерозмічені саундскейпи (лише дистиляція)
    bg_prob: float = 0.0 #імовірність підмішати фон
    bg_dir: str | None = None #бали Perch саундскейпів для вибору фону
    bg_quiet_quantile: float = 0.5
    bg_snr_db: tuple = (0.0, 20.0) #діапазон SNR, дБ
    spec_augment: bool = False
    ema_decay: float | None = None
    init_checkpoint: str | None = None
    amp: bool = True
    multi_gpu: bool = False
    num_workers: int = 4
    val_batch_files: int = 4
    seed: int = 42
    max_train_audio: int | None = None #для локальної перевірки
    max_steps_per_epoch: int | None = None
    log_every: int = 50 

@dataclass
class Paths:
    data_root: Path #дані змагання (train_audio, train_soundscapes, csv)
    folds_csv: Path
    lengths_csv: Path
    out_dir: Path

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """BCE без замаскованих видів."""
    loss = F.binary_cross_entropy_with_logits(logits.float(), target, reduction='none')
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)

def distill_loss(student_emb: torch.Tensor, teacher_emb: torch.Tensor, proj: torch.nn.Module) -> torch.Tensor:
    """Косинусна відстань між вектором учня і ембедінгом вчителя."""
    pred = proj(student_emb.float())
    return (1.0 - F.cosine_similarity(pred, teacher_emb.float(), dim=1)).mean()

def warmup_cosine(optimizer, total_steps: int, warmup_steps: int):
    """Розклад lr: лінійний розігрів, далі косинусне спадання до 0."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)

def validate(model: torch.nn.Module, val_ds: ds.ScapeFileDataset, seg_val: pd.DataFrame, species: list[str], main_species: set[str], device: torch.device, batch_files: int) -> tuple[dict, pd.DataFrame]:
    """Передбачення на val-фолді і числа для логу (val_loss, main/full AUC)."""
    oof = predict_files(model, val_ds, species, device, batch_files)
    sc = metrics.quick_scores(oof, seg_val, main_species)
    return {'val_loss': metrics.bce_loss(oof, seg_val), 'val_main_auc': sc['main_auc'], 'val_full_auc': sc['full_auc'], 'val_n_main': sc['n_main']}, oof

def check_config(cfg: TrainConfig):
    """Перевіряє несумісні поля конфігу."""
    distill = cfg.distill_weight > 0
    if distill and cfg.teacher_dir is None:
        raise ValueError('distill_weight > 0 needs teacher_dir (teacher embeddings)')
    if cfg.unlabeled and not distill:
        raise ValueError('unlabeled=True needs distillation (distill_weight > 0): the teacher is their only target')
    if cfg.label_weight == 0 and not distill:
        raise ValueError('label_weight=0 needs distillation (distill_weight > 0): otherwise nothing to learn')

def prepare_data(cfg: TrainConfig, paths: Paths, distill: bool) -> dict:
    """Датасети фолду і дані для валідації."""
    species = ds.species_list(paths.data_root)
    seg = fmod.load_segments(Path(paths.data_root) / fmod.LABELS_CSV)
    folds = pd.read_csv(paths.folds_csv)
    lengths = pd.read_csv(paths.lengths_csv)
    ta_table = ds.train_audio_table(paths.data_root, lengths)
    train_ds, val_ds = ds.build_fold(cfg.fold, paths.data_root, folds, seg, ta_table, species,
                                     max_train_audio=cfg.max_train_audio, seed=cfg.seed,
                                     scape_repeat=cfg.scape_repeat, grid_hop=cfg.grid_hop,
                                     teacher_dir=cfg.teacher_dir if distill else None,
                                     unlabeled=cfg.unlabeled, bg_prob=cfg.bg_prob, bg_dir=cfg.bg_dir,
                                     bg_quiet_quantile=cfg.bg_quiet_quantile, bg_snr_db=tuple(cfg.bg_snr_db))
    n_ta = len(train_ds.datasets[0])
    n_unl = len(train_ds.datasets[-1]) if cfg.unlabeled else 0  
    n_seg = len(train_ds) - n_ta - n_unl
    print(f'train: {n_ta} train_audio + {n_seg} soundscape segments (x{cfg.scape_repeat}) '
          f'+ {n_unl} unlabeled soundscapes, labeled soundscape share {n_seg / len(train_ds):.1%}, '
          f'unlabeled share {n_unl / len(train_ds):.1%}')
    if cfg.bg_prob > 0:
        print(f'background: {len(train_ds.datasets[0].background)} quiet windows, p={cfg.bg_prob}, snr {cfg.bg_snr_db} dB')
    main_species = metrics.main_species_set(seg, folds, fmod.load_train_species(paths.data_root))
    seg_val = seg[seg['filename'].isin(val_ds.files)] if val_ds is not None else None
    return {'species': species, 'train_ds': train_ds, 'val_ds': val_ds, 'main_species': main_species, 'seg_val': seg_val}

def build_training(cfg: TrainConfig, n_classes: int, teacher_dim: int | None, steps_per_epoch: int, device: torch.device, use_amp: bool) -> dict:
    """Модель, проєкція для дистиляції, оптимізатор, розклад lr, scaler і EMA."""
    model = AudioClassifier(n_classes=n_classes, backbone=cfg.backbone, pretrained=cfg.pretrained,
                            pooling=cfg.pooling, drop_rate=cfg.drop_rate,
                            temporal=cfg.temporal, gru_hidden=cfg.gru_hidden,
                            spec_augment=cfg.spec_augment).to(device)
    if cfg.init_checkpoint:
        state = torch.load(cfg.init_checkpoint, map_location='cpu')
        missing, unexpected = model.load_state_dict(state['model'], strict=False)
        print(f'init from {cfg.init_checkpoint} | missing {len(missing)} | unexpected {len(unexpected)}')
    model.amp = use_amp
    groups = model.param_groups(cfg.lr, cfg.head_lr_mult, cfg.weight_decay)
    proj = None
    if teacher_dim is not None:
        proj = torch.nn.Linear(model.backbone.num_features, teacher_dim).to(device)
        groups.append({'params': list(proj.parameters()), 'lr': cfg.lr * cfg.head_lr_mult, 'weight_decay': cfg.weight_decay})
    optimizer = torch.optim.AdamW(groups)
    scheduler = warmup_cosine(optimizer, cfg.epochs * steps_per_epoch, int(cfg.warmup_epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    ema = None
    if cfg.ema_decay is not None:
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True)
    return {'model': model, 'proj': proj, 'optimizer': optimizer, 'scheduler': scheduler, 'scaler': scaler, 'ema': ema}

def load_checkpoint(ckpt_path: Path, tr: dict) -> int:
    """Відновлює перерваний запуск з last.pt. Повертає номер наступної епохи."""
    state = torch.load(ckpt_path, map_location='cpu')
    tr['model'].load_state_dict(state['model'])
    if tr['proj'] is not None:
        tr['proj'].load_state_dict(state['distill_proj'])
    if tr['ema'] is not None:
        tr['ema'].load_state_dict(state['ema'])
    tr['optimizer'].load_state_dict(state['optimizer'])
    tr['scheduler'].load_state_dict(state['scheduler'])
    tr['scaler'].load_state_dict(state['scaler'])
    return state['epoch'] + 1

def save_checkpoint(ckpt_path: Path, tr: dict, epoch: int, cfg: TrainConfig, species: list[str]):
    """Зберігає last.pt: ваги, стан оптимізатора й розкладу, конфіг."""
    state = {'model': tr['model'].state_dict(), 'optimizer': tr['optimizer'].state_dict(),
             'scheduler': tr['scheduler'].state_dict(), 'scaler': tr['scaler'].state_dict(),
             'epoch': epoch, 'config': asdict(cfg), 'species': species}
    if tr['proj'] is not None:                                
        state['distill_proj'] = tr['proj'].state_dict()
    if tr['ema'] is not None:                                 
        state['ema'] = tr['ema'].state_dict()
    torch.save(state, ckpt_path)

def train_one_epoch(net: torch.nn.Module, tr: dict, loader: DataLoader, cfg: TrainConfig, epoch: int, steps_per_epoch: int, device: torch.device) -> dict:
    """Одна епоха тренування. Повертає рядок логу з втратами і часом."""
    proj, ema, optimizer = tr['proj'], tr['ema'], tr['optimizer']
    net.train()
    if proj is not None:
        proj.train()
    t0, n = time.perf_counter(), 0
    sums = {'loss': 0.0, 'bce': 0.0, 'distill': 0.0}          
    # data_wait-час очікування батчу від DataLoader, compute-час кроку тренування
    data_wait, compute, t_prev = 0.0, 0.0, time.perf_counter()
    for step, batch in enumerate(loader):
        if step >= steps_per_epoch:
            break
        t_got = time.perf_counter()
        data_wait += t_got - t_prev
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = net(batch['wav'])                              
        bce = masked_bce(out['logits'], batch['target'], batch['mask'])
        loss = cfg.label_weight * bce                        
        if proj is not None:
            dist = distill_loss(out['emb'], batch['teacher_emb'], proj)
            loss = loss + cfg.distill_weight * dist
            sums['distill'] += dist.item()
        optimizer.zero_grad(set_to_none=True)
        tr['scaler'].scale(loss).backward()
        tr['scaler'].step(optimizer)
        tr['scaler'].update()
        tr['scheduler'].step()
        if ema is not None:
            ema.update_parameters(tr['model'])
        sums['loss'] += loss.item()                          
        sums['bce'] += bce.item()
        n += 1
        t_prev = time.perf_counter()
        compute += t_prev - t_got
        if cfg.log_every and (step + 1) % cfg.log_every == 0:
            done = step + 1
            parts = f' (bce {sums["bce"] / n:.4f}, distill {sums["distill"] / n:.4f})' if proj is not None else ''
            print(f'  epoch {epoch} step {done}/{steps_per_epoch} | loss {sums["loss"] / n:.4f}{parts} | '
                  f'{done * cfg.batch_size / (t_prev - t0):.0f} items/s | '
                  f'data wait {data_wait / (t_prev - t0):.0%} of time', flush=True)
    train_time = time.perf_counter() - t0

    row = {'epoch': epoch, 'train_loss': sums['loss'] / max(1, n)}
    if proj is not None:                                      
        row.update({'train_bce': sums['bce'] / max(1, n), 'train_distill': sums['distill'] / max(1, n)})
    row.update({'train_time_s': round(train_time, 1), 'data_wait_s': round(data_wait, 1), 'compute_s': round(compute, 1), 'lr_backbone': optimizer.param_groups[0]['lr']})
    return row

def run(cfg: TrainConfig, paths: Paths, resume: bool = True) -> Path:
    """Тренує один фолд (або всі дані) і зберігає результати. Повертає папку запуску."""
    check_config(cfg)
    distill = cfg.distill_weight > 0
    set_seed(cfg.seed + (cfg.fold or 0))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = cfg.amp and device.type == 'cuda'
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    n_gpus = torch.cuda.device_count() if (device.type == 'cuda' and cfg.multi_gpu) else 1
    run_dir = Path(paths.out_dir) / cfg.run_name / ('all' if cfg.fold is None else f'fold{cfg.fold}')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'config.json').write_text(json.dumps(asdict(cfg), indent=2))

    data = prepare_data(cfg, paths, distill)
    species, train_ds, val_ds = data['species'], data['train_ds'], data['val_ds']
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.num_workers, pin_memory=device.type == 'cuda',
                        persistent_workers=cfg.num_workers > 0)
    steps_per_epoch = len(loader) if cfg.max_steps_per_epoch is None else min(len(loader), cfg.max_steps_per_epoch)

    teacher_dim = train_ds.datasets[0].teacher.dim if distill else None
    tr = build_training(cfg, len(species), teacher_dim, steps_per_epoch, device, use_amp)

    start_epoch, log_rows = 0, []
    ckpt_path = run_dir / 'last.pt'
    if resume and ckpt_path.exists():                      
        start_epoch = load_checkpoint(ckpt_path, tr)
        log_rows = pd.read_csv(run_dir / 'log.csv').to_dict('records') if (run_dir / 'log.csv').exists() else []
        print(f'resumed from epoch {start_epoch}')

    net = torch.nn.DataParallel(tr['model']) if n_gpus > 1 else tr['model']

    print(f'device {device} x{n_gpus} | train items {len(train_ds)} | steps/epoch {steps_per_epoch} | '
          f'val files {0 if val_ds is None else len(val_ds)} | main species {len(data["main_species"])}')

    for epoch in range(start_epoch, cfg.epochs):
        row = train_one_epoch(net, tr, loader, cfg, epoch, steps_per_epoch, device)
        if val_ds is not None:
            t1 = time.perf_counter()
            val_args = (val_ds, data['seg_val'], species, data['main_species'], device, cfg.val_batch_files)
            scores, oof = validate(net, *val_args)
            row.update(scores)
            oof.to_csv(run_dir / 'oof.csv', index=False)     
            if tr['ema'] is not None:                         
                scores_ema, oof_ema = validate(tr['ema'], *val_args)
                row.update({f'{k}_ema': v for k, v in scores_ema.items() if k != 'val_n_main'})
                oof_ema.to_csv(run_dir / 'oof_ema.csv', index=False)
            row['val_time_s'] = round(time.perf_counter() - t1, 1)
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(run_dir / 'log.csv', index=False)
        save_checkpoint(ckpt_path, tr, epoch, cfg, species)
        print(' | '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()))

    return run_dir

def collect_oof(run_root: str | Path, paths: Paths) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Збирає oof.csv усіх фолдів запуску і рахує повну метрику."""
    run_root = Path(run_root)
    parts = sorted(run_root.glob('fold*/oof.csv'))
    oof = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    seg = fmod.load_segments(Path(paths.data_root) / fmod.LABELS_CSV)
    folds = pd.read_csv(paths.folds_csv)
    train_species = fmod.load_train_species(paths.data_root)
    if len(parts) < folds['fold'].nunique():
        main_species = metrics.main_species_set(seg, folds, train_species)
        summary = {}
        for p in parts:
            k = int(p.parent.name.replace('fold', ''))
            files = set(folds.loc[folds['fold'] == k, 'filename'])
            summary[f'fold{k}'] = metrics.quick_scores(pd.read_csv(p), seg[seg['filename'].isin(files)], main_species)
        return summary, None, oof
    tax = pd.read_csv(Path(paths.data_root) / 'taxonomy.csv')
    summary, per_class = metrics.evaluate(oof, seg, folds, train_species, tax)
    return summary, per_class, oof

def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description='Train the audio classifier on BirdCLEF+ 2026')
    ap.add_argument('--data-root', required=True, help='competition data folder')
    ap.add_argument('--out-dir', default='runs')
    ap.add_argument('--folds', nargs='+', default=['0', '1', '2', '3', '4'], help="fold numbers or 'all' for one model on all data")
    ap.add_argument('--config', help='JSON file with TrainConfig fields')
    ap.add_argument('--folds-csv', default=str(root / 'folds.csv'))
    ap.add_argument('--lengths-csv', default=str(root / 'train_audio_lengths.csv'))
    a = ap.parse_args()

    fields = json.loads(Path(a.config).read_text(encoding='utf-8')) if a.config else {}
    fields.pop('fold', None)
    paths = Paths(data_root=Path(a.data_root), folds_csv=Path(a.folds_csv),
                  lengths_csv=Path(a.lengths_csv), out_dir=Path(a.out_dir))
    folds = [None] if a.folds == ['all'] else [int(f) for f in a.folds]
    for k in folds:
        run(TrainConfig(fold=k, **fields), paths)
    if None not in folds:
        summary, per_class, _ = collect_oof(Path(a.out_dir) / TrainConfig(**fields).run_name, paths)
        print(metrics.format_summary(summary) if per_class is not None else summary)

if __name__ == '__main__':
    main()
