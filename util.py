import torch
from typing import Iterable


def dropint(x: torch.Tensor, p: float, train: bool) -> torch.Tensor:
    return x*(torch.randint(256, x.shape, dtype=torch.uint8, device=x.device) > int(256*p))if train else x


def pack(*a: tuple[int | float, ...]) -> Iterable[int]:
    x = 1
    for i in a:
        x <<= int(i[-1])
        for j in i[:-1]:
            x |= j if isinstance(j, int)else 1 << int(j)-1 if j else 0
    while x > 1:
        yield x & 0xffffffffffffffff
        x >>= 64
