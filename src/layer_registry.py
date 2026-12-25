import torch.nn as nn
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention

if __package__:
    from .modules import LinearizedConv2d, LinearizedVIT, MemEffAttention, MLP, RNNAtt, ConvNextPatchMLP
else:
    from modules import LinearizedConv2d, LinearizedVIT, MemEffAttention, MLP, RNNAtt, ConvNextPatchMLP

REPLACERS = {
    nn.Conv2d: (LinearizedConv2d, ConvNextPatchMLP),
    nn.Linear: LinearizedVIT,
    MemEffAttention: MLP,
    GPT2Attention: RNNAtt
}