import torch
from model import modelOptScaler
from torch.nn.functional import one_hot
from dataset import DECK, CARD, MAP
from tqdm import tqdm
FILE = 'model0'     # Will auto load from/save to {FILE}.pth
DEV = 'cuda'        # Set to `cpu` if no gpu
AMP = torch.float16  # Set to `torch.float32` if DEV=cpu
DIM = 256           # Model dimension
LAYER = 5           # Model layer
HDIM = 16           # Model head dimension
MLP = 4/3           # Mlp scale-up factor
DROP = .1           # Dropout rate
LR = .0007          # Learning rate
WD = 1e-4           # Weight decay
BS = 16             # Batch size
EPOCH = 1000        # Number of save
ITER = 20000        # Number of iter per save
MODE = 0            # 0=predict full deck distribution (softmax) at every token
# 1=predict remaining deck distribution (softmax) at every token
# 2=predict remaining card logits (any one is fine, uses logsumexp to sum up probabilities) at every token

DECK = [i.to(DEV)for i in DECK]
CARD = CARD.to(DEV)
model, opt, scaler = modelOptScaler(DEV, FILE, DIM, LAYER, HDIM, MLP, DROP, LR, WD)
print(model)
model = torch.compile(model)
for n in range(EPOCH):
    L = 0
    for _ in tqdm(range(ITER)):
        opt.zero_grad()
        a = [DECK[i]for i in torch.randint(len(DECK), [BS])]
        x = torch.stack([torch.constant_pad_nd(
            i, (0, max(map(len, a))-len(i)))for i in a])
        x = x.gather(1, torch.randint(
            256, x.shape, dtype=torch.uint8, device=x.device).argsort())
        x = torch.cat([CARD[x.int()], x[:, :, None]], 2)
        p = one_hot(x[:, :, -1], len(MAP)).float()
        cump = p[:, 1:].flip(1).cumsum_(1).flip(1)
        cumask = cump.sign().log_()
        cumask[cumask.all(2), 0] = 0
        cump[~cump.any(2), 0] = 1
        cump /= -cump.numel()*cump.sum(2, True)
        p = p.sum(1)
        p /= -p.numel()*p.sum(1, True)
        with torch.autocast(torch.device(DEV).type, AMP):
            y = model(x).log_softmax(2)
        l = y.mean(1).ravel()@p.ravel(), y[:, :-1].ravel()@cump.ravel(), -(y[:, :-1]+cumask).logsumexp(2).mean()
        scaler.scale(l[MODE]).backward()
        scaler.step(opt)
        scaler.update()
        L += torch.stack([i.data for i in l]).float()
    print(L)
    torch.save((model._orig_mod.state_dict(), opt.state_dict(), scaler.state_dict()), FILE+'.pth')  # type: ignore
