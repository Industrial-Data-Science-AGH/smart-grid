"""Edge-Biased Graph Transformer encoder for dynamic Grid2Op busbar graphs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class GraphEncoderConfig:
    """Configuration for :class:`GridGraphEncoder`."""

    node_in_dim: int = 18
    edge_in_dim: int = 14
    d_model: int = 128
    latent_dim: int = 64
    n_heads: int = 4
    n_layers: int = 3
    n_pool_queries: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.0


class EdgeBiasedGraphTransformerLayer(nn.Module):
    """Pre-LN Graph Transformer layer with edge-biased attention and local edge message passing.

    Combines:
    1. Global multi-head self-attention biased by pairwise edge features (captures
       long-range AC power flow redistribution across the entire grid).
    2. Explicit edge-gated local aggregation over connected transmission lines and
       substation sibling busbars (sharp inductive bias for local Kirchhoff flows).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_edge: int,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.edge_bias = nn.Linear(d_edge, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)

        # Local edge-gated message passing branch
        self.edge_msg = nn.Linear(d_edge, d_model)
        self.edge_gate = nn.Linear(d_model + d_edge, d_model)
        self.local_scale = nn.Parameter(torch.full((d_model,), 0.1))

        self.dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        hidden_dim = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_emb: torch.Tensor,
        edge_mask: torch.Tensor,
        node_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            h: Node embeddings ``(B, N, d_model)``.
            edge_emb: Pairwise edge embeddings ``(B, N, N, d_edge)``.
            edge_mask: Boolean adjacency mask ``(B, N, N)`` marking physical lines
                and sibling busbar connections (excluding padding).
            node_mask: Optional boolean mask ``(B, N)`` where ``True`` = valid node.
            return_attn: If ``True``, also return attention weights ``(B, H, N, N)``.
        """
        bsz, n_nodes, _ = h.shape
        h_norm = self.norm1(h)

        # 1. Global edge-biased multi-head self-attention
        qkv = self.qkv(h_norm).reshape(bsz, n_nodes, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        # Inject pairwise edge features as additive attention bias
        e_bias = self.edge_bias(edge_emb).permute(0, 3, 1, 2)  # (B, H, N, N)
        attn_logits = attn_logits + e_bias

        if node_mask is not None:
            key_mask = ~node_mask[:, None, None, :]  # (B, 1, 1, N)
            attn_logits = attn_logits.masked_fill(key_mask, torch.finfo(attn_logits.dtype).min)

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights_drop = self.dropout(attn_weights)

        global_out = torch.matmul(attn_weights_drop, v)  # (B, H, N, Dh)
        global_out = global_out.transpose(1, 2).reshape(bsz, n_nodes, self.d_model)
        global_out = self.out_proj(global_out)

        # 2. Local edge-gated message passing along physical lines + sibling busbars
        # Gather neighbor embeddings weighted by edge gates on active edges
        edge_f = edge_mask.to(h_norm.dtype).unsqueeze(-1)  # (B, N, N, 1)
        # Pairwise conditioning of neighbor h_j with edge_emb_{i,j}
        h_j = h_norm.unsqueeze(1).expand(-1, n_nodes, -1, -1)  # (B, N, N, D)
        gate = torch.sigmoid(self.edge_gate(torch.cat([h_j, edge_emb], dim=-1)))
        msgs = gate * (h_j + self.edge_msg(edge_emb)) * edge_f
        deg = edge_f.sum(dim=2).clamp_min(1.0)  # (B, N, 1)
        local_out = (msgs.sum(dim=2) / deg) * self.local_scale

        h = h + self.dropout(global_out) + local_out
        h = h + self.ffn(self.norm2(h))

        if node_mask is not None:
            h = h * node_mask.to(h.dtype).unsqueeze(-1)

        return h, (attn_weights if return_attn else None)


class GridGraphEncoder(nn.Module):
    """Encodes a dynamic busbar graph ``(X, E, masks)`` into node and global latents.

    Note: The final global projection to ``z`` intentionally has NO LayerNorm so
    that :class:`~core.agents.graph_jepa.sigreg.SIGRegLoss` can shape ``z``
    freely into an isotropic Gaussian N(0, I) rather than a fixed-radius sphere.
    """

    def __init__(self, cfg: GraphEncoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or GraphEncoderConfig()
        d = self.cfg.d_model

        self.node_in = nn.Sequential(
            nn.Linear(self.cfg.node_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(self.cfg.edge_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.layers = nn.ModuleList(
            [
                EdgeBiasedGraphTransformerLayer(
                    d_model=d,
                    n_heads=self.cfg.n_heads,
                    d_edge=d,
                    mlp_ratio=self.cfg.mlp_ratio,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.node_out_norm = nn.LayerNorm(d)

        # Multi-query learned attention pooling (captures distinct regional/corridor modes) + mean pool
        self.n_pool_queries = self.cfg.n_pool_queries
        self.pool_queries = nn.Parameter(torch.randn(1, self.n_pool_queries, d) * 0.02)
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=d,
            num_heads=self.cfg.n_heads,
            dropout=self.cfg.dropout,
            batch_first=True,
        )
        # LeWorldModel-style projector: hidden BatchNorm removes the large static grid mean
        # shared across all states of the same power grid, while the final linear layer stays
        # unnormalized so SIGReg can freely shape z into an isotropic Gaussian N(0, I).
        proj_in_dim = (self.n_pool_queries + 1) * d
        proj_hidden = max(2 * d, self.cfg.latent_dim * 2)
        self.global_proj = nn.Sequential(
            nn.Linear(proj_in_dim, proj_hidden, bias=False),
            nn.BatchNorm1d(proj_hidden),
            nn.GELU(),
            nn.Linear(proj_hidden, self.cfg.latent_dim),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_mask: torch.Tensor,
        node_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        """Encode a batch of busbar graphs.

        Args:
            node_features: ``(B, N, node_in_dim)``
            edge_features: ``(B, N, N, edge_in_dim)``
            edge_mask: ``(B, N, N)`` boolean mask of active physical/sibling edges.
            node_mask: Optional ``(B, N)`` boolean mask of non-padding nodes.
            return_attn: If ``True``, returns per-layer attention maps for analysis/RAL.

        Returns:
            ``(node_latents, global_latent, attn_maps)`` where:
            - ``node_latents``: ``(B, N, d_model)``
            - ``global_latent``: ``(B, latent_dim)``
            - ``attn_maps``: list of ``(B, H, N, N)`` tensors if ``return_attn`` else ``None``.
        """
        h = self.node_in(node_features)
        e = self.edge_in(edge_features)

        # Zero out embeddings on non-existent edges so padding never leaks
        e = e * edge_mask.to(e.dtype).unsqueeze(-1)
        if node_mask is not None:
            h = h * node_mask.to(h.dtype).unsqueeze(-1)

        attn_maps: list[torch.Tensor] | None = [] if return_attn else None
        for layer in self.layers:
            h, attn = layer(h, e, edge_mask, node_mask=node_mask, return_attn=return_attn)
            if return_attn and attn is not None and attn_maps is not None:
                attn_maps.append(attn)

        node_latents = self.node_out_norm(h)

        # Multi-query attention pooling + masked mean pooling -> global latent z
        bsz = node_latents.shape[0]
        queries = self.pool_queries.expand(bsz, -1, -1)
        key_padding_mask = (~node_mask) if node_mask is not None else None
        pooled_attn, _ = self.pool_attn(
            queries,
            node_latents,
            node_latents,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        pooled_attn = pooled_attn.reshape(bsz, -1)  # (B, n_pool_queries * d)

        if node_mask is not None:
            mask_f = node_mask.to(node_latents.dtype).unsqueeze(-1)
            pooled_mean = (node_latents * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        else:
            pooled_mean = node_latents.mean(dim=1)

        global_latent = self.global_proj(torch.cat([pooled_attn, pooled_mean], dim=-1))
        return node_latents, global_latent, attn_maps
