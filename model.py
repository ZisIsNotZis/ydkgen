import torch
from torch.nn import Dropout, LayerNorm, Linear
from module import REnCoder, At, Swiglu, Res, Sequential
from dataset import MAP


def modelOptScaler(dev: str, name='model', dim=256, layer=5, hdim=16, swiglu=4/3, drop=.1, lr=.0007, wd=1e-4) -> tuple[Sequential, torch.optim.Optimizer, torch.GradScaler]:
    model = Sequential(
        REnCoder(dim, 7, 640, 27, 8, len(MAP), drop=drop),
        Dropout(drop),
        *(Res(
            LayerNorm(dim),
            At(hdim, dim),
            Swiglu(dim, int(dim*swiglu)//8*8),
            Dropout(drop),
        )for _ in range(layer)),
        Linear(dim, len(MAP))
    ).to(dev)
    opt = torch.optim.AdamW((
        {'params': [i for i in model.parameters()if i.squeeze().ndim > 1],
            'weight_decay': wd},
        {'params': [i for i in model.parameters(
        )if i.squeeze().ndim < 2], 'weight_decay': 0}
    ), lr)
    scaler = torch.GradScaler()
    try:
        model_, opt_, scaler_ = torch.load(name+'.pth')
        model.load_state_dict(model_)
        opt.load_state_dict(opt_)
        scaler.load_state_dict(scaler_)
    except FileNotFoundError as _:
        print(_)
    return model, opt, scaler
