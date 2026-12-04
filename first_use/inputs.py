"""Read-only data access and scratch preparation for the fixed Model 0 snapshot."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import re
import sqlite3

SOURCE = '70d2de36ceff4bf729e77ed46c57ff52f4ab86bd'
REPO = Path(__file__).resolve().parents[1]
WEIGHT_SIZE = 78_983_142
WEIGHT_SHA = 'd3882a056eae9c0b10fdf6a2c62c4c240cb86d1bdb7b9caf618016949711048d'
EXTRA = 0x4802040
TOKEN = 0x4000


def parse(raw):
    caps, names = {}, []
    for line in raw.decode('utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('!'):
            names.append(line[1:])
            continue
        m = re.fullmatch(r'([1-9][0-9]*)\s+([0123])(?:\s+.*)?', line)
        if m is None:
            raise ValueError('unexpected rule record')
        card, limit = map(int, m.groups())
        if card in caps:
            raise ValueError('duplicate rule')
        caps[card] = limit
    if names != ['2026.10 TCG'] or Counter(caps.values()) != {0: 158, 1: 94, 2: 7}:
        raise ValueError('wrong selected rules')
    return caps


def metadata(path):
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
        return {i: (o, a, t) for i, o, a, t in db.execute('SELECT datas.id,ot,alias,type FROM datas JOIN texts ON datas.id=texts.id')}


def overlay(base, delta, output):
    output.write_bytes(base.read_bytes())
    with closing(sqlite3.connect(output.as_uri(), uri=True)) as db, db:
        db.execute('ATTACH DATABASE ? AS delta', (delta.as_uri()+'?mode=ro&immutable=1',))
        for table in ('datas', 'texts'):
            columns = [col[1] for col in db.execute(f'PRAGMA main.table_info({table})')]
            dcols = {col[1] for col in db.execute(f'PRAGMA delta.table_info({table})')}
            if not set(columns) <= dcols:
                raise ValueError('CDB schema changed')
            fields = ','.join('"'+col+'"' for col in columns)
            db.execute(f'INSERT OR REPLACE INTO main.{table}({fields}) SELECT {fields} FROM delta.{table}')
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise ValueError('invalid CDB overlay')


def replace(path, old_text, new_text):
    text = path.read_text()
    if text.count(old_text) != 1:
        raise ValueError(f'non-unique isolated patch: {path.name}')
    path.write_text(text.replace(old_text, new_text))
