"""Extract only BAMultiShapes inputs from a trusted standalone or nested archive."""
import argparse, hashlib, zipfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('archive', type=Path)
p.add_argument('--out', type=Path, default=Path('upstream'))
a = p.parse_args()
mask_prefix = 'local_explanations/PGExplainer/BAMultiShapes/GCN/'
checkpoint = 'trained_models/BAMultiShapes.pt'
with zipfile.ZipFile(a.archive) as archive:
    selected = {}
    for member in archive.infolist():
        parts = Path(member.filename).parts
        if member.is_dir() or not parts or '__MACOSX' in parts or '..' in parts or member.filename.startswith('/'):
            continue
        for i, part in enumerate(parts):
            if part not in ('local_explanations', 'trained_models'):
                continue
            rel = '/'.join(parts[i:])
            if rel == checkpoint or (rel.startswith(mask_prefix) and rel.endswith('.pkl')):
                if rel in selected:
                    raise ValueError(f'Duplicate input: {rel}')
                selected[rel] = member
            break
    if checkpoint not in selected:
        raise ValueError('Missing BAMultiShapes checkpoint')
    for split, expected in [('TRAIN', 800), ('VAL', 100), ('TEST', 100)]:
        count = sum(rel.startswith(mask_prefix + split + '/') for rel in selected)
        if count != expected:
            raise ValueError(f'{split}: expected {expected} masks, found {count}')
        print(f'{split}: {count} masks')
    for rel, member in selected.items():
        dest = a.out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read(member))
    print(f'Extracted {len(selected)} files into {a.out}')
    print('Checkpoint SHA256:', hashlib.sha256((a.out / checkpoint).read_bytes()).hexdigest())
