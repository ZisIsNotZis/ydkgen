"""Generate a pinned, independently checked 2026.10 TCG YDK on CPU (local inputs only)."""
from argparse import ArgumentParser
from collections import defaultdict
from io import BytesIO
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tarfile
import tempfile

from inputs import EXTRA, REPO, SOURCE, TOKEN, WEIGHT_SHA, WEIGHT_SIZE, metadata, overlay, parse, replace
import validate as independent


def canonical(card, db):
    seen = set()
    while card in db and db[card][1]:
        if card in seen:
            raise ValueError('cycle in card alias metadata')
        seen.add(card)
        card = db[card][1]
    return card


class Pool:
    """Group capacities with a filter that preserves a possible exact completion."""
    def __init__(self, ids, db, rules, main, extra):
        self.need = [main, extra]
        self.options = []
        self.caps = defaultdict(lambda: 3)
        self.masks = defaultdict(int)
        for card, cap in rules.items():
            group = canonical(card, db)
            self.caps[group] = min(self.caps[group], cap)
        for token, card in enumerate(ids[1:], start=1):
            scope, _, kind = db[card]
            if scope not in (2, 3) or kind & TOKEN or not kind & 7:
                continue
            group = canonical(card, db)
            if not self.caps[group]:
                continue
            pile = int(bool(kind & EXTRA))
            self.options.append((token, group, pile))
            self.masks[group] |= 1 << pile
        # A group can fill any one seat per available copy, not one seat in each pile.
        self.left = {g: self.caps[g] for g in self.masks}
        self.room = [sum(self.left[g] for g, mask in self.masks.items() if mask & (1 << p)) for p in range(2)]
        self.total = sum(self.left.values())
        if any(n > r for n, r in zip(self.need, self.room)) or sum(self.need) > self.total:
            raise ValueError('no deck for requested quotas within the pinned vocabulary and limits')

    def choices(self):
        for token, group, pile in self.options:
            if not self.need[pile] or not self.left[group]:
                continue
            m = self.masks[group]
            if all(self.room[p] - bool(m & (1 << p)) >= self.need[p] - (p == pile) for p in range(2)):
                yield token, group, pile

    def take(self, group, pile):
        self.need[pile] -= 1
        self.left[group] -= 1
        m = self.masks[group]
        for p in range(2):
            self.room[p] -= bool(m & (1 << p))


def infer(work, paths, weight, ids, caps, pool, scripts):
    src = work/'source'
    src.mkdir()
    archive = subprocess.check_output(['git', '-C', str(REPO), 'archive', SOURCE, 'dat.py', 'dataset.py', 'model.py', 'module.py', 'util.py'], timeout=10)
    with tarfile.open(fileobj=BytesIO(archive), mode='r:') as tar:
        tar.extractall(src, filter='data')
    overlay(paths['base'], paths['delta'], src/'cards.cdb')
    # Copy the mapping only to scratch: the original dataset module rewrites it.
    (src/'model.i').write_bytes(paths['index'].read_bytes())
    (src/'lflist.conf').write_bytes(paths['rules'].read_bytes())
    (src/'script').symlink_to(scripts, target_is_directory=True)
    (src/'model0.pth').symlink_to(weight)
    replace(src/'dat.py', "LFS = {int(i): int(j)for i in open('lflist.conf').read().split(\n    '!')[1].split('\\n')if '-' in i for i, j in [i.split()[:2]]}",
            "LFS = {}\nfor line in open('lflist.conf', encoding='utf-8-sig'):\n    line = line.strip()\n    if line and not line.startswith(('#', '!')):\n        card, limit = map(int, line.split()[:2])\n        LFS[card] = limit")
    replace(src/'dat.py','(*map(float, (setcode & 0xfff, setcode >> 16 & 0xfff,\n         setcode >> 32 & 0xfff, setcode >> 48 & 0xfff)), 475)',
            '(*(float(code) for shift in (0,16,32,48) if (code := (setcode >> shift) & 0xfff) <= 475), 475)')
    replace(src/'dataset.py', 'device=DECK[0].device', 'device=DECK[0].device if DECK else "cpu"')
    replace(src/'model.py', 'torch.GradScaler()', 'torch.GradScaler(device="cpu", enabled=False)')
    replace(src/'model.py', "torch.load(name+'.pth')", "torch.load(name+'.pth', map_location='cpu', weights_only=True)")
    replace(src/'model.py', 'except FileNotFoundError as _:\n        print(_)', 'except FileNotFoundError:\n        raise')
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', TORCH_FORCE_WEIGHTS_ONLY_LOAD='1')
    here = Path.cwd()
    os.chdir(src)
    sys.path.insert(0, str(src))
    try:
        import torch
        from dataset import CARD, LFS, MAP_
        from model import modelOptScaler
        torch.set_num_threads(4)
        if tuple(MAP_.tolist()) != ids or tuple(CARD.shape) != (len(ids), 19) or LFS != caps:
            raise ValueError('checkpoint feature/index/list contract mismatch')
        model = modelOptScaler('cpu', 'model0')[0].eval()
        print('Fixed Model 0 loaded on CPU; generating deck…', flush=True)
        chosen = ([], [], [])
        counts = torch.zeros(len(ids))
        # Token 0 is only model context for the first score; never an output card.
        prefix = [0]
        size = sum(pool.need)
        with torch.inference_mode():
            for _ in range(size):
                deck = torch.tensor(prefix, dtype=torch.long)
                feature = torch.cat((CARD[deck], deck[:, None]), dim=1).unsqueeze(0)
                logits = model(feature)[0, -1]
                if not torch.isfinite(logits).all():
                    raise ValueError('non-finite checkpoint scores')
                # Same Mode 0 residual probability as eval.py; monotonic log is unnecessary for greedy ranking.
                scores = (logits.softmax(0) - counts/size).clamp_min_(1e-9)
                eligible = list(pool.choices())
                if not eligible:
                    raise ValueError('no legal model-scored continuation')
                token, group, pile = eligible[int(scores[[t for t, _, _ in eligible]].argmax())]
                chosen[pile].append(ids[token])
                pool.take(group, pile)
                counts[token] += 1
                if prefix == [0]:
                    prefix = []
                prefix.append(token)
        return chosen
    finally:
        sys.path.pop(0)
        os.chdir(here)


def generate(a):
    if not 40 <= a.main <= 60 or not 0 <= a.extra <= 15:
        raise ValueError('impossible 2026.10 TCG quotas: Main 40–60 and Extra 0–15 required')
    out = a.output.parent.resolve()/a.output.name
    if out.exists() or out.is_symlink():
        raise ValueError(f'will not overwrite: {out}')
    if not out.parent.is_dir():
        raise ValueError('output parent directory must already exist')
    portable = a.edopro_dir.resolve()
    scripts = portable/'script/official'
    if not scripts.is_dir():
        raise ValueError('--edopro-dir must point to a compatible portable EDOPro installation')
    ps = independent.sources(a.assets, portable/'expansions/cards.cdb')
    weight = independent.verified((a.assets/'model0.pth').resolve(), WEIGHT_SHA)
    if weight.stat().st_size != WEIGHT_SIZE:
        raise ValueError('wrong weight size')
    ids = struct.unpack('<9912i', ps['index'].read_bytes())
    if ids[0] or len(set(ids)) != 9912 or any(not 0 < c < 1_000_000_000 for c in ids[1:]):
        raise ValueError('invalid checkpoint vocabulary')
    db = metadata(ps['base']) | metadata(ps['delta'])
    if set(ids[1:]) - db.keys():
        raise ValueError('pinned CDB does not cover the vocabulary')
    rule_bytes = ps['rules'].read_bytes()
    caps = parse(rule_bytes)
    pool = Pool(ids, db, caps, a.main, a.extra)
    cards, limits = independent.snapshot(ps)
    with tempfile.TemporaryDirectory(prefix='.ydkgen-', dir=out.parent) as d:
        work = Path(d)
        deck = infer(work, ps, weight, ids, caps, pool, scripts)
        if tuple(map(len, deck)) != (a.main, a.extra, 0):
            raise ValueError('failed to satisfy exact requested quotas')
        ydk = work/'model0.ydk'
        ydk.write_text(''.join(label+'\n'+''.join(f'{c}\n' for c in pile)
                               for label, pile in zip(('#main','#extra','!side'), deck)), encoding='ascii', newline='\n')
        saved = independent.read_ydk(ydk)
        flags = independent.issues(saved, cards, limits)
        if flags or saved != deck:
            raise ValueError(f'independent legality/readback failed: {sorted(flags)}')
        main, extra, side = map(len, saved)
        print(f'2026.10 TCG independent PASS (Main/Extra/Side: {main}/{extra}/{side})', flush=True)
        if a.editor:
            from editor import verify
            saved_hash = verify(work, portable, ps, ydk, saved, lambda sections: independent.issues(sections, cards, limits))
            if a.details:
                print(f'Editor readback SHA-256: {saved_hash}', flush=True)
        if a.details:
            print(f'Generated YDK SHA-256: {independent.digest(ydk)}', flush=True)
        os.link(ydk, out)  # Publish the whole verified file atomically, without overwrite.
        print(f'local output: {out}', flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--assets', required=True, type=Path, help='directory of user-supplied pinned inputs')
    p.add_argument('--edopro-dir', required=True, type=Path, help='portable Linux EDOPro root (data required even without GUI)')
    p.add_argument('--output', required=True, type=Path, help='fresh .ydk path in an existing writable directory')
    p.add_argument('--details', action='store_true', help='show generated and optional editor readback SHA-256')
    p.add_argument('--main', type=int, default=40)
    p.add_argument('--extra', type=int, default=15)
    p.add_argument('--editor', action='store_true', help='also require isolated native Deck Editor Save As and independent recheck')
    a = p.parse_args()
    if a.output.suffix.lower() != '.ydk':
        p.error('--output must end in .ydk')
    try:
        generate(a)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, sqlite3.Error) as err:
        p.exit(1, f'generation failed: {err}\n')


if __name__ == '__main__':
    main()
