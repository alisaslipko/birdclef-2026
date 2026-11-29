"""
Ділить розмічені саундскейпи на фолди для крос-валідації.
Група=сайт+доба від 12:00 до 12:00 (у коді night), тож записи однієї ночі не розрізаються опівночі. Уся група йде в один фолд.
Першими розкладаються групи з найрідкіснішими видами.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from audio import WIN_SEC

SCAPE_RE = r'_S(\d+)_(\d{8})_(\d{6})'
NIGHT_SHIFT_H = 12
LABELS_CSV = 'train_soundscapes_labels.csv'
TRAIN_CSV = 'train.csv'
SPECIES_WEIGHT = 10

def to_sec(x) -> float:
    """Час HH:MM:SS або число в секундах."""
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    return sum(float(v) * 60 ** i for i, v in enumerate(reversed(str(x).split(':'))))

def parse_labels(s: str) -> list[str]:
    return sorted({x.strip() for x in s.split(';') if x.strip()})

def load_segments(labels_csv: str | Path) -> pd.DataFrame:
    """Розмічені 5 с сегменти: filename, slot (0..11), labels (список видів)."""
    seg = pd.read_csv(labels_csv).drop_duplicates().reset_index(drop=True)
    seg['slot'] = (seg['start'].map(to_sec) // WIN_SEC).astype(int)
    seg['labels'] = seg['primary_label'].fillna('').astype(str).map(parse_labels)
    if seg.duplicated(['filename', 'slot']).any():
        raise ValueError('several label rows for the same (filename, slot)')
    return seg[['filename', 'slot', 'labels']]

def load_train_species(root: str | Path) -> set[str]:
    return set(pd.read_csv(Path(root) / TRAIN_CSV)['primary_label'].astype(str))

def file_groups(filenames) -> pd.DataFrame:
    """Сайт, доба і група для кожного файлу саундскейпу (з імені файлу)."""
    s = pd.Series(sorted(set(filenames)), name='filename')
    m = s.str.extract(SCAPE_RE)
    if m.isna().any().any():
        bad = s[m.isna().any(axis=1)].tolist()
        raise ValueError(f'cannot parse site/date/time from: {bad[:5]}')
    start = pd.to_datetime(m[1] + m[2], format='%Y%m%d%H%M%S')
    night = (start - pd.Timedelta(hours=NIGHT_SHIFT_H)).dt.strftime('%Y-%m-%d')
    site = 'S' + m[0]
    return pd.DataFrame({'filename': s, 'site': site, 'night': night, 'group': site + '_' + night})

def positives(seg: pd.DataFrame, group_of: pd.Series) -> pd.DataFrame:
    """Пари (сегмент, вид) з групою файлу."""
    pos = seg.assign(group=seg['filename'].map(group_of)).explode('labels')
    return pos.dropna(subset=['labels']).rename(columns={'labels': 'sp'})

def assign_folds(seg: pd.DataFrame, groups: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Розкладає групи по фолдах, додає колонку fold."""
    group_of = groups.set_index('filename')['group']
    pos = positives(seg, group_of)

    sp_of_group = pos.groupby('group')['sp'].apply(set)
    seg_of_group = seg['filename'].map(group_of).value_counts()
    rarity = pos.groupby('sp')['group'].nunique() #у скількох групах є вид

    #порядок: спершу групи з найрідкіснішим видом, потім більші, потім випадково
    rng = np.random.default_rng(seed)
    all_groups = sorted(groups['group'].unique())
    tie = dict(zip(all_groups, rng.random(len(all_groups))))

    def order_key(g):
        sps = sp_of_group.get(g, set())
        rarest = min((rarity[s] for s in sps), default=np.inf)
        return (rarest, -seg_of_group.get(g, 0), tie[g])

    target = seg_of_group.sum() / n_folds
    fold_sp = [dict() for _ in range(n_folds)] #скільки груп виду у фолді
    fold_seg = np.zeros(n_folds)
    fold_of_group = {}

    for g in sorted(all_groups, key=order_key):
        sps = sp_of_group.get(g, set())
        #штраф яка частка груп цих видів уже у фолді (рідкісні важать більше) + наскільки фолд заповнений
        species = [sum(fold_sp[f].get(s, 0) / rarity[s] for s in sps) for f in range(n_folds)]
        cost = [SPECIES_WEIGHT * species[f] + fold_seg[f] / target for f in range(n_folds)]
        f = int(np.argmin(cost))
        fold_of_group[g] = f
        fold_seg[f] += seg_of_group.get(g, 0)
        for s in sps:
            fold_sp[f][s] = fold_sp[f].get(s, 0) + 1

    return groups.assign(fold=groups['group'].map(fold_of_group).astype(int))

def make_folds(root: str | Path, n_folds: int = 5, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читає мітки й будує фолди. Повертає folds і розмічені сегменти."""
    seg = load_segments(Path(root) / LABELS_CSV)
    folds = assign_folds(seg, file_groups(seg['filename']), n_folds, seed)
    return folds, seg

def species_stats(seg: pd.DataFrame, folds: pd.DataFrame, train_species: set[str]) -> pd.DataFrame:
    """Статистика по видах: у скількох групах і фолдах є вид. Вид йде в main metric якщо є в train_audio або хоча б у 2 фолдах"""
    pos = positives(seg, folds.set_index('filename')['group'])
    pos['fold'] = pos['filename'].map(folds.set_index('filename')['fold'])
    st = pos.groupby('sp').agg(groups=('group', 'nunique'), folds=('fold', 'nunique'), segments=('slot', 'size'))
    st['in_train_audio'] = st.index.isin(train_species)
    st['main_metric'] = st['in_train_audio'] | (st['folds'] >= 2)
    return st.sort_values(['main_metric', 'folds', 'groups'])

def fold_report(seg: pd.DataFrame, folds: pd.DataFrame, train_species: set[str]) -> tuple[pd.DataFrame, dict]:
    """Таблиця по фолдах і перевірки розбиття."""
    d = seg.merge(folds, on='filename')
    pos = d.explode('labels').dropna(subset=['labels'])
    per_fold = d.groupby('fold').agg(groups=('group', 'nunique'), files=('filename', 'nunique'), segments=('slot', 'size'))
    per_fold['positives'] = pos.groupby('fold').size()
    per_fold['species'] = pos.groupby('fold')['labels'].nunique()
    #S22 - 38 з 66 файлів. перевірка, що він є в кожному фолді
    per_fold['S22_files'] = d[d['site'] == 'S22'].groupby('fold')['filename'].nunique()
    per_fold = per_fold.fillna(0).astype(int)

    st = species_stats(seg, folds, train_species)
    multi = st['groups'] >= 2
    no_ta = ~st['in_train_audio']
    checks = {
        'species with positives': len(st),
        'with train_audio': int((~no_ta).sum()),
        'soundscape-only (no train_audio)': int(no_ta.sum()),
        'soundscape-only in >=2 groups': int((no_ta & multi).sum()),
        'of them split over >=2 folds': int((no_ta & multi & (st['folds'] >= 2)).sum()),
        'soundscape-only in 1 group (not learnable in CV)': int((no_ta & ~multi).sum()),
        'main metric species': int(st['main_metric'].sum()),
        'groups split across folds (must be 0)': int((folds.groupby('group')['fold'].nunique() > 1).sum()),
    }
    return per_fold, checks

def main():
    ap = argparse.ArgumentParser(description='Build CV folds for labeled soundscapes')
    ap.add_argument('--root', required=True, help='competition data folder')
    ap.add_argument('--out', default='folds.csv')
    ap.add_argument('--n-folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()

    folds, seg = make_folds(a.root, a.n_folds, a.seed)
    folds.to_csv(a.out, index=False)
    per_fold, checks = fold_report(seg, folds, load_train_species(a.root))
    print(per_fold.to_string(), '\n')
    for k, v in checks.items():
        print(f'{k}: {v}')
    print(f'\nsaved {len(folds)} files to {a.out}')

if __name__ == '__main__':
    main()
