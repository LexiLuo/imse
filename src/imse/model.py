"""DLRM model matching the doc spec:
embedding_dim=64, bottom_mlp=[512,256,64], top_mlp=[512,256,1].
"""
import torch
import torch.nn as nn

from .data import N_DENSE, N_SPARSE


def mlp(sizes, out_act=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class DLRM(nn.Module):
    def __init__(self, vocab, emb_dim=64, bottom=(512, 256, 64), top=(512, 256, 1)):
        super().__init__()
        assert bottom[-1] == emb_dim, "bottom MLP output must equal emb_dim for interaction"
        self.emb_dim = emb_dim
        self.n_sparse = N_SPARSE
        self.embs = nn.ModuleList([nn.Embedding(vocab, emb_dim) for _ in range(N_SPARSE)])
        for e in self.embs:
            nn.init.normal_(e.weight, 0, 0.01)
        self.bottom = mlp([N_DENSE, *bottom])
        n_feat = N_SPARSE + 1
        n_inter = n_feat * (n_feat - 1) // 2
        top_in = n_inter + emb_dim
        self.top = mlp([top_in, *top])

    def forward(self, dense, sparse):
        x = self.bottom(dense)                      # (B, emb_dim)
        embs = [x] + [self.embs[j](sparse[:, j]) for j in range(self.n_sparse)]
        T = torch.stack(embs, dim=1)                # (B, n_feat, emb_dim)
        Z = torch.bmm(T, T.transpose(1, 2))         # (B, n_feat, n_feat)
        idx = torch.triu_indices(T.size(1), T.size(1), offset=1, device=dense.device)
        inter = Z[:, idx[0], idx[1]]                # (B, n_inter)
        out = self.top(torch.cat([x, inter], dim=1))
        return out.squeeze(-1)                       # logits
