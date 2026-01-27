from itertools import zip_longest
import torch
from torch.nn import Sequential, Linear
from torch.nn.functional import scaled_dot_product_attention
from torch.nn.attention.bias import causal_lower_right


class CacheSeq(Sequential):
    """
    Sequential with cache support.

    If any child returns (y, cache), it would return (y, [cache|None...]).
    If caches=[cache|None...] is passed, they would be routed to corresponding children.
    """

    def forward(self, input: torch.Tensor, caches=[]) -> torch.Tensor | tuple[torch.Tensor, list]:
        cache_ = []
        for self, cache in zip_longest(self, caches):
            out: torch.Tensor | tuple[torch.Tensor, object] = self(input, *()if cache is None else (cache,))
            if isinstance(out, tuple):
                input = out[0]
                cache_.append(out[1])
            else:
                input = out
                cache_.append(None)
        return input if all(i is None for i in cache_)else (input, cache_)


class CacheRes(CacheSeq):
    """
    Residual with cache support.
    """

    def forward(self, input: torch.Tensor, caches=[]) -> torch.Tensor | tuple[torch.Tensor, list]:
        y = super().forward(input, caches)
        return (y[0]+input, y[1]) if isinstance(y, tuple) else y+input


class CacheAt(Linear):
    """
    Minimal multihead attention with cache support without any head remapping.
    i.e. There must be some kind of linear (equivalent) directly before and after this.

    At(Hc, H*Hc)([...,L,H*Hc], [...,Lcache,H*Hc]) -> ([...,L,H*Hc], [...,Lcache,H*Hc])
    """

    def forward(self, input: torch.Tensor, cache: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore
        input = input.unflatten(-1, (-1, self.in_features)).transpose(-3, -2)
        input = scaled_dot_product_attention(
            input[..., 0 if cache is None else cache.size(
                -2):, :]@self.weight.unflatten(0, (-1, self.in_features)).mT,
            input,
            input,
            causal_lower_right(input.size(-2)-(0 if cache is None else cache.size(-2)), input.size(-2))
        ).transpose(-3, -2).flatten(-2)
        if cache is not None:
            input = torch.cat([cache, input], -2)
        return input, input.data
