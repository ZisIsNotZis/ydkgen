import numpy as np
import torch
from glob import glob
from dat import CARDS, LFS
RETRAIN = False
try:
    MAP_ = np.fromfile('model.i', 'i')
    MAP = {j: i for i, j in enumerate(MAP_.tolist())}
except FileNotFoundError as _:
    print(_)
    RETRAIN = True
    MAP = {0: 0}
DECK = [
    torch.tensor(i, dtype=torch.short)
    for i in glob('deck/**/*.ydk', recursive=True, include_hidden=True)
    for i in [[
        MAP.setdefault(CARDS[int(i)][-1], len(MAP))
        for i in open(i).read().split('!')[0].split()
        if i.isdigit() and int(i) in (RETRAIN and CARDS or MAP)
    ]]
    if len(i) >= 40
]
CARD = torch.tensor([CARDS[i][:-3]for i in MAP],
                    dtype=torch.uint64, device=DECK[0].device).view(torch.int64)
np.array(list(MAP), 'i').tofile('model.i')
EX = torch.tensor([CARDS[i][-2]for i in MAP], dtype=torch.bool)
NOTEX = ~EX
LF = torch.tensor([LFS.get(i, 3 if i else 255)for i in MAP], dtype=torch.uint8)
NAME = np.array([CARDS[i][-3]for i in MAP], 'U12')
