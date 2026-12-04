"""Independent YDK check for the pinned 2026.10 TCG snapshot; no Torch or generator imports."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import hashlib
from pathlib import Path
import re
import sqlite3


# Verify original pinned files, not the candidate's merged inference database.
FILES = {
    'base': ('cards.cdb', 'c49a077285e1d999f32056cb65303b75e311e859b4486c48f41772a193069225'),
    'delta': ('cards.delta.cdb', '1b54770006717a3094cf5ab05af731d9e31ec2fbec512a9ed283e7cb6e155ad0'),
    'rules': ('0TCG.lflist.conf', '24a78cae14a067b41b1aa669011ae725e4a7c0bacfbcdf6aba5bf9dfcced128c'),
    'index': ('model.i', '95f51855b0b503fa808d20d21452502aae2f65198ab86e2b9496753a3b0dc019'),
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verified(path, sha):
    if not path.is_file():
        raise ValueError(f'missing pinned input: {path}')
    if digest(path) != sha:
        raise ValueError(f'wrong SHA-256: {path}')
    return path


def sources(assets, base):
    return {key: verified((base if key == 'base' else assets / name).resolve(), sha)
            for key, (name, sha) in FILES.items()}


def snapshot(paths):
    cards = {}
    for key in ('base', 'delta'):
        with closing(sqlite3.connect(paths[key].as_uri() + '?immutable=1&mode=ro', uri=True)) as db:
            for card, alias, scope, kind in db.execute('SELECT d.id, d.alias, d.ot, d.type FROM datas AS d INNER JOIN texts AS t ON t.id = d.id'):
                cards[card] = (alias, scope, kind)
    rules = {}
    sections = []
    for line in paths['rules'].read_text(encoding='utf-8-sig').splitlines():
        parts = line.split()
        if not parts or parts[0].startswith('#'):
            continue
        if line.strip().startswith('!'):
            sections.append(line.strip()[1:])
            continue
        card, maximum = map(int, parts[:2])
        if card <= 0 or maximum not in range(4) or card in rules:
            raise ValueError('invalid rule record')
        rules[card] = maximum
    if sections != ['2026.10 TCG'] or Counter(rules.values()) != {0: 158, 1: 94, 2: 7}:
        raise ValueError('invalid selected list')
    return cards, rules


def read_ydk(path):
    lists = ([], [], [])
    current = -1
    headings = ('#main', '#extra', '!side')
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line or (current == -1 and line.startswith('#created by ')):
            continue
        if current < 2 and line == headings[current + 1]:
            current += 1
        elif current >= 0 and re.fullmatch('[1-9][0-9]{0,8}', line):
            lists[current].append(int(line))
        else:
            raise ValueError('malformed YDK')
    if current != 2:
        raise ValueError('missing YDK section')
    return lists


def issues(lists, cards, limits):
    errors = set()
    main, extra, side = lists
    if not 40 <= len(main) <= 60:
        errors.add('main-size')
    if len(extra) > 15:
        errors.add('extra-size')
    if len(side) > 15:
        errors.add('side-size')
    counts = Counter()
    checks = []
    for section, pile in enumerate(lists):
        for card in pile:
            if card not in cards:
                errors.add('unknown-card')
                continue
            _, scope, kind = cards[card]
            if scope not in {2, 3} or kind & (1 << 14) or not kind & 7:
                errors.add('tcg-scope')
            is_extra = any(kind & (1 << bit) for bit in (6, 13, 23, 26))
            if section == 0 and is_extra or section == 1 and not is_extra:
                errors.add('wrong-section')
            trail = [card]
            while trail[-1] in cards and (alias := cards[trail[-1]][0]):
                if alias in trail:
                    errors.add('alias-cycle')
                    break
                trail.append(alias)
            counts[trail[-1]] += 1
            checks.append(trail)
    if any(n > 3 for n in counts.values()):
        errors.add('alias-copy-limit')
    if any(counts[trail[-1]] > min(limits.get(code, 3) for code in trail) for trail in checks):
        errors.add('tcg-ban-limit')
    return errors


def controls(deck, cards, limits):
    main, extra, side = deck
    forbidden = next((card for card, limit in limits.items() if limit == 0 and card in cards and cards[card][1] in (2, 3)), None)
    ocg = next((card for card, (_, scope, _) in cards.items() if scope == 1), None)
    if not extra or not forbidden or not ocg:
        raise ValueError('self-test requires a valid deck with an Extra section and the pinned rule/card records')
    cases = (
        ('short Main', (main[:39], extra, side), 'main-size'),
        ('extra overflow', (main, (extra*16)[:16], side), 'extra-size'),
        ('wrong sections', (main[1:]+extra[:1], extra[1:]+main[:1], side), 'wrong-section'),
        ('alias overflow across Main and Side', (main, extra, [main[0]]*3), 'alias-copy-limit'),
        ('forbidden card', (main, extra, [forbidden]), 'tcg-ban-limit'),
        ('OCG-only card', (main, extra, [ocg]), 'tcg-scope'),
    )
    for name, mutated, expected in cases:
        if expected not in issues(mutated, cards, limits):
            raise ValueError(f'self-test did not detect {name}')
        print(f'Self-test PASS: detected {name} ({expected})')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--assets', required=True, type=Path, help='directory of pinned local inputs')
    p.add_argument('--base-cdb', required=True, type=Path, help='pinned EDOPro expansions/cards.cdb')
    p.add_argument('--deck', required=True, type=Path, help='YDK to read; never modified')
    p.add_argument('--self-test', action='store_true', help='also test six in-memory corruptions of a passing YDK with an Extra Deck')
    a = p.parse_args()
    try:
        ps = sources(a.assets, a.base_cdb)
        sections = read_ydk(a.deck)
        cards, limits = snapshot(ps)
        flags = issues(sections, cards, limits)
        print(f'2026.10 TCG {tuple(map(len, sections))}: {sorted(flags) if flags else "PASS"}')
        if a.self_test and not flags:
            controls(sections, cards, limits)
    except (OSError, ValueError, sqlite3.Error) as err:
        p.exit(1, f'check failed: {err}\n')
    return int(bool(flags))


if __name__ == '__main__':
    raise SystemExit(main())
