import torch
from dataset import MAP, CARD, EX, LF, NOTEX, MAP_, NAME
from model import modelOptScaler
from cachemodule import CacheSeq, CacheRes, CacheAt
from module import Res, At
FILE = 'model0'  # Will auto load {FILE}.pth and save to deck/{FILE}.ydk
DEV = 'cpu'      # Cpu is fast enough, usually don't need cuda
MODE = 0         # Trained Mode. Must correspond to mode used when training
NUM = 55         # Number of cards in deck
BEAM = 256       # Number of beams in beam search. Tune lower if you feel slow

model = modelOptScaler(DEV, FILE)[0].requires_grad_(False).eval()
# Enable cache optimization
model.__class__ = CacheSeq
for i in model.modules():
    if isinstance(i, Res):
        i.__class__ = CacheRes  # type: ignore
    elif isinstance(i, At):
        i.__class__ = CacheAt  # type: ignore
print(model)
deck = torch.tensor([[
    MAP[99989863],
    MAP[99989863],
    MAP[99989863]
]], dtype=torch.int)
p = torch.zeros(1)
ex = EX[deck].sum(1)
cache = ()
while deck.size(1) < NUM:
    q, cache = model(torch.cat((CARD[deck], deck[:, :, None]), 2), cache)
    q = q[:, -1].log_softmax(1)
    x = torch.zeros(len(deck), len(MAP), dtype=torch.int).scatter_add_(
        1, deck, torch.ones((), dtype=torch.int).expand_as(deck))
    if MODE == 0:
        # Mode 0 predicts full deck distribtion regardless of existing tokens. So we must subtract existing cards
        (q.exp_().sub_(x/55.)).clip_(1e-9).log_()
    p = p[:, None]+q
    p[:, 0] = -9e9
    p[x == LF] = -9e9
    p[(ex == 15).nonzero()[:, None], EX] = -9e9
    p[(ex == deck.size(1)-40).nonzero()[:, None], NOTEX] = -9e9
    i, j = torch.unravel_index(p.flatten().argsort()[-BEAM:], p.shape)
    deck = torch.cat([deck[i], j[:, None]], 1)
    p = p[i, j]
    for j in cache[2:-1]:
        j[1] = j[1][i]
    print(*NAME[deck[0]])
print(*MAP_[deck[0]], sep='\n', file=open('deck/'+FILE+'.ydk', 'w'))
