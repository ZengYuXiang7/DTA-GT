"""
dta-gt-wo-gin: 消融 - 去掉 GIN 风格的特征聚合

与 dta-gt-full 的区别：
  - 去掉 GINMlp（GIN风格的MLP层，在MoE-Graph FFN中曾有使用）
  - 简化为标准的 token 变换

消融目的：验证 GIN 风格的邻居聚合机制对特征表示的贡献

注：此消融主要验证图卷积部分的贡献，MoE-FFN本身已经做了类似的邻居聚合
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.registry import register_model
from typing import Optional
from torch import Tensor
from timm.layers import to_2tuple

from models.dta_gt_utils import (
    preprocess_adj,
    build_structural_bias,
    apply_structural_bias,
)


# ============================================================
# 公共工具
# ============================================================


def make_activation(act_layer: str) -> nn.Module:
    act = act_layer.lower()
    if act == "relu":
        return nn.ReLU()
    elif act == "leaky_relu":
        return nn.LeakyReLU()
    else:
        raise ValueError(f"Unsupported activation: {act_layer}")


# ============================================================
# 注意力层（与 dta-gt-full 相同）
# ============================================================


class MultiHeadAttention(nn.Module):
    """带结构感知偏置的多头注意力"""

    def __init__(self, dim: int, n_head: int, dropout: float = 0.0, has_cls: bool = False):
        super().__init__()
        assert dim % n_head == 0
        self.n_head = n_head
        self.has_cls = has_cls
        self.head_size = dim // n_head
        self.scale = math.sqrt(self.head_size)

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def _compute_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, L, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, L, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, L, self.n_head, self.head_size).transpose(1, 2)
        return q, k, v

    def _build_bias(self, adj: Tensor, reachability: Optional[Tensor]) -> Tensor:
        return build_structural_bias(adj, reachability, self.n_head, self.has_cls)

    def forward(
        self, x: Tensor, adj: Tensor, reachability: Optional[Tensor] = None
    ) -> Tensor:
        B, L, C = x.shape
        q, k, v = self._compute_qkv(x)
        score = torch.matmul(q, k.mT) / self.scale

        adj = preprocess_adj(adj, L)
        pe = self._build_bias(adj, reachability)
        score = apply_structural_bias(score, pe, L, adj.device)

        attn = F.softmax(score, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, L, C)
        return self.resid_dropout(self.proj(out))


# ============================================================
# FFN 层（简化版：去掉GIN风格的邻居聚合）
# ============================================================


class SimpleMoEGraphFFN(nn.Module):
    """
    【消融版】简化的 MoE-FFN，去掉 GIN 风格的邻居聚合。

    与 BatchedMoEGraphFFN 的区别：
      - 三个专家不再区分 self/in/out
      - 每个专家只做标准的 FFN 变换（无 GIN 的邻接矩阵加权）
      - 通过门控选择不同的变换路径
    """

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        out_features: Optional[int] = None,
        act_layer: str = "relu",
        drop: float = 0.0,
        gate_hidden_ratio: float = 0.5,
        temperature: float = 1.0,
        has_cls: bool = True,
    ):
        super().__init__()
        self.has_cls = has_cls
        in_features = dim
        out_features = out_features or in_features
        hidden_features = int(mlp_ratio * in_features)
        p1, p2 = to_2tuple(drop)

        # 三个专家，只是不同的变换（不使用邻接矩阵）
        self.expert1 = nn.Sequential(
            nn.Linear(in_features, hidden_features, bias=False),
            make_activation(act_layer),
            nn.Linear(hidden_features, out_features, bias=False),
        )
        self.expert2 = nn.Sequential(
            nn.Linear(in_features, hidden_features, bias=False),
            make_activation(act_layer),
            nn.Linear(hidden_features, out_features, bias=False),
        )
        self.expert3 = nn.Sequential(
            nn.Linear(in_features, hidden_features, bias=False),
            make_activation(act_layer),
            nn.Linear(hidden_features, out_features, bias=False),
        )

        # 门控网络
        gate_hidden = int(in_features * gate_hidden_ratio)
        if gate_hidden_ratio > 0:
            self.gate = nn.Sequential(
                nn.Linear(in_features, gate_hidden, bias=False),
                nn.GELU(),
                nn.Linear(gate_hidden, 3, bias=False),
            )
        else:
            self.gate = nn.Linear(in_features, 3, bias=False)

        self.temperature = float(temperature)
        self.drop1 = nn.Dropout(p1)
        self.drop2 = nn.Dropout(p2)

    def forward(self, x: Tensor, adj: Tensor) -> tuple[Tensor, Tensor]:
        """
        【消融】专家直接对 x 变换，不使用 adj
        """
        # 三个专家的输出（无邻居聚合）
        e1 = self.expert1(x)
        e2 = self.expert2(x)
        e3 = self.expert3(x)

        # 软门控加权
        w = F.softmax(self.gate(x) / self.temperature, dim=-1)
        out = w[..., 0:1] * e1 + w[..., 1:2] * e2 + w[..., 2:3] * e3

        out = self.drop1(out)
        out = self.drop2(out)

        routing_penalty = (w * (w + 1e-8).log()).sum(dim=-1).mean()
        return out, routing_penalty


class GraphTransformerLayer(nn.Module):
    """Pre-norm Transformer 层（使用简化 MoE-FFN）"""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        mlp_ratio: float,
        dropout: float,
        activation: str = "relu",
        has_cls: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout, has_cls)
        # 【消融】使用简化的 MoE-FFN（无 GIN 聚合）
        self.ffn = SimpleMoEGraphFFN(
            d_model, mlp_ratio=mlp_ratio, act_layer=activation, drop=dropout
        )

    def forward(
        self, x: Tensor, adj: Tensor, reachability: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        x = x + self.self_attn(self.norm1(x), adj, reachability)
        ffn_out, penalty = self.ffn(self.norm2(x), adj)
        x = x + ffn_out
        return x, penalty


class TransformerEncoder(nn.Module):
    """多层 GraphTransformerEncoder"""

    def __init__(
        self,
        d_model: int,
        d_ff_ratio: float,
        gcn_layers: int,
        n_head: int = 4,
        activation: str = "relu",
        has_cls: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GraphTransformerLayer(
                    d_model=d_model,
                    n_head=n_head,
                    mlp_ratio=d_ff_ratio,
                    dropout=0.1,
                    activation=activation,
                    has_cls=has_cls,
                )
                for _ in range(gcn_layers)
            ]
        )

    def forward(
        self, x: Tensor, adj: Tensor, reachability: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        adj = preprocess_adj(adj, x.size(1))
        penalties = []
        for layer in self.layers:
            x, penalty = layer(x, adj, reachability)
            penalties.append(penalty)
        aux_loss = torch.stack(penalties).mean()
        return x, aux_loss


# ============================================================
# 主模型
# ============================================================


@register_model("dta-gt-wo-gin")
class Net(nn.Module):
    """
    Graph Transformer（消融版：去掉 GIN 风格的邻居聚合）

    与 dta-gt-full 的区别：
      - MoE-FFN 不再使用邻接矩阵进行入/出邻居的区分聚合
      - 专家变换只基于节点自身特征，不使用图结构信息
      - 保留门控机制的选择性
    """

    NUM_OPS = 32
    NUM_DEGREE = 32
    NUM_DEPTH_NASBENCH = 32

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dataset = config.dataset

        self.d_model = int(getattr(config, "d_model", 192))
        self.dropout = float(getattr(config, "dropout", 0.1))
        self.gcn_layers = int(getattr(config, "gcn_layers", 2))
        self.graph_readout = str(getattr(config, "graph_readout", "cls"))
        self.d_ff_ratio = float(getattr(config, "d_ff_ratio", 4))
        self.graph_n_head = int(getattr(config, "graph_n_head", 6))
        self.act_layer = str(getattr(config, "act_layer", "relu"))
        self.use_aux_loss = bool(getattr(config, "use_aux_loss", False))
        self.pe_k = int(getattr(config, "pe_k", 5))

        self._build_embedding_layers()

        # PE 编码器（保留）
        from models.ablation.dta_gt_full import MagLapEncoder
        pe_hidden = min(self.d_model, 128)
        self.ml_encoder = MagLapEncoder(
            k=self.pe_k,
            hidden_dim=pe_hidden,
            output_dim=self.d_model,
        )

        self.encoder = TransformerEncoder(
            self.d_model,
            self.d_ff_ratio,
            self.gcn_layers,
            self.graph_n_head,
            self.act_layer,
            has_cls=self.graph_readout == "cls",
        )

        self.post_norm = nn.LayerNorm(self.d_model)
        if self.graph_readout == "att":
            self.att_pool = nn.Linear(self.d_model, 1)
        self.predictor = nn.Linear(self.d_model, 1)

        self._init_weights()

    def _build_embedding_layers(self):
        if self.graph_readout == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        else:
            self.cls_token = None

        depth_dim = self.NUM_DEPTH_NASBENCH

        self.op_embed = nn.Linear(self.NUM_OPS, self.d_model)
        self.in_degree_embed = nn.Linear(self.NUM_DEGREE, self.d_model)
        self.out_degree_embed = nn.Linear(self.NUM_DEGREE, self.d_model)
        self.depth_embed = nn.Linear(depth_dim, self.d_model)
        self.rev_depth_embed = nn.Linear(depth_dim, self.d_model)
        self.embed_proj = nn.Linear(5 * self.d_model, self.d_model)

    def _init_weights(self):
        self.apply(self._init_module_weights)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    @staticmethod
    def _init_module_weights(m: nn.Module):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Embedding):
            nn.init.constant_(m.weight, 0.02)

    def get_data(self, sample, static_feature):
        return (
            sample["ops"],
            sample["code_adj"],
            sample["in_degree"],
            sample["out_degree"],
            sample["op_fwd_depth"],
            sample["op_rev_depth"],
            sample["reachability"],
        )

    def _embed_features(self, ops: Tensor, in_degree: Tensor, out_degree: Tensor, fwd_depth: Tensor, rev_depth: Tensor):

        ops_onehot = F.one_hot(ops.long(), num_classes=self.NUM_OPS).float()
        in_deg_onehot = F.one_hot(in_degree.long(), num_classes=self.NUM_DEGREE).float()
        out_deg_onehot = F.one_hot(
            out_degree.long(), num_classes=self.NUM_DEGREE
        ).float()
        NUM_DEPTH = self.NUM_DEPTH_NASBENCH
        depth_onehot = F.one_hot(fwd_depth, num_classes=NUM_DEPTH).float()
        rev_depth_onehot = F.one_hot(rev_depth, num_classes=NUM_DEPTH).float()

        ops_enc = self.op_embed(ops_onehot)
        in_enc = self.in_degree_embed(in_deg_onehot)
        out_enc = self.out_degree_embed(out_deg_onehot)
        dep_enc = self.depth_embed(depth_onehot)
        rev_dep_enc = self.rev_depth_embed(rev_depth_onehot)

        node_features = torch.cat([ops_enc, in_enc, out_enc, dep_enc, rev_dep_enc], dim=-1)
        node_embedding = self.embed_proj(node_features)
        return node_embedding

    def _add_pe(self, x: Tensor, sample) -> Tensor:
        pe = self.ml_encoder(sample["dir_pe_ml"][..., :self.pe_k, :])
        return x + pe

    def _add_cls_token(
        self, x: Tensor, adj: Tensor, reachability: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.graph_readout != "cls":
            return x, adj, reachability

        B, L = x.size(0), adj.size(1)
        new_adj = torch.ones(B, L + 1, L + 1, device=adj.device)
        new_adj[:, 1:, 1:] = adj

        new_reach = torch.ones(B, L + 1, L + 1, device=reachability.device)
        new_reach[:, 1:, 1:] = reachability

        cls_token = self.cls_token.expand(B, 1, self.d_model)
        return torch.cat([cls_token, x], dim=1), new_adj, new_reach

    def _readout(self, x: Tensor) -> Tensor:
        if self.graph_readout == "cls":
            return x[:, 0, :]
        elif self.graph_readout == "att":
            w = torch.softmax(self.att_pool(x).squeeze(-1), dim=1).unsqueeze(-1)
            return (x * w).sum(dim=1)
        else:
            raise ValueError(f"Unsupported graph_readout: {self.graph_readout}")

    def forward(self, sample, static_feature) -> tuple[Tensor, Tensor]:
        ops, adj, in_degree, out_degree, fwd_depth, rev_depth, reachability = self.get_data(sample, static_feature)

        x = self._embed_features(ops, in_degree, out_degree, fwd_depth, rev_depth)
        x = self._add_pe(x, sample)
        x, adj, reachability = self._add_cls_token(x, adj, reachability)
        x, aux_loss = self.encoder(x, adj, reachability)
        x = self.post_norm(x)

        graph_feat = self._readout(x)
        predict = self.predictor(graph_feat)
        if getattr(self.config, "predict_target", None) != "latency":
            predict = predict + 0.5
        return predict, aux_loss if self.use_aux_loss else 0
