import torch
from torch.nn import Sequential, Linear, Module, EmbeddingBag, Embedding, Dropout
from torch.nn.functional import scaled_dot_product_attention, silu
from util import dropint


class Res(Sequential):
    """
    Residual.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input)+input


class At(Linear):
    """
    A minimal multihead attention without any head remapping.
    i.e. There must be some kind of linear (equivalent) directly before and after this.

    At(Hc, H*Hc)([...,L,H*Hc]) -> [...,L,H*Hc]
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        input = input.unflatten(-1, (-1, self.in_features)).transpose(-3, -2)
        return scaled_dot_product_attention(
            input@self.weight.unflatten(0, (-1, self.in_features)).mT,
            input,
            input,
            is_causal=True,
        ).transpose(-3, -2).flatten(-2)


class Swiglu(Linear):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, 2*out_features)
        self._ = Linear(out_features, in_features)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        input, _ = super().forward(input).chunk(2, -1)
        return self._(input*silu(_))


class REnCoder(Module):
    """
    RECord EnCoder. Input shape [..., #linear_feature + #binary_feature//64(encoded in int64) + #class_feature] dtype int64
    """

    def __init__(self, out_features: int, lin_in_feat: int, bin_feat_int64_enc: int, *cls_in_feat: int, drop=.1):
        super().__init__()
        self.lin = Linear(lin_in_feat, out_features)
        self.bin = EmbeddingBag(bin_feat_int64_enc, out_features, scale_grad_by_freq=True, mode='sum')
        self.emb = Sequential(
            *(Embedding(i, out_features, 0, scale_grad_by_freq=True)for i in cls_in_feat))
        self.drop = Dropout(drop)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        inputs: tuple[torch.Tensor, ...] = input.split(
            (self.lin.in_features, self.bin.num_embeddings//64, len(self.emb)), -1)
        return self.lin(self.drop(inputs[0].to(self.lin.weight.dtype))) + self.bin(
            (_ := dropint((inputs[1][..., None] & 1 << torch.arange(64, device=inputs[0].device)).flatten(
                0, -3).flatten(1), self.drop.p, self.training).nonzero())[:, 1],
            torch.zeros(1+inputs[0].shape[:-1].numel(), dtype=torch.int, device=inputs[0].device).scatter_add_(
                0,
                _[:, 0]+1,
                torch.ones(1, dtype=torch.int,
                           device=inputs[0].device).expand(len(_))
            )[:-1].cumsum_(0)
        ).unflatten(0, inputs[0].shape[:-1]) + sum((i(dropint(inputs[..., 0], self.drop.p, self.training))for i, inputs in zip(self.emb, inputs[2:])))
