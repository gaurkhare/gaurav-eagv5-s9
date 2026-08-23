"""
A small decoder-only transformer, pre-norm + RMSNorm + SwiGLU + causal
multi-head attention, matching the block described in the Session 9 lesson
(Section 2):

    x <- x + attention(norm(x))
    x <- x + ffn(norm(x))

Deliberately small (toy vocab, small D) so gradient checks, memory
measurement and training all run in seconds on CPU -- the mechanisms being
demonstrated (shift, masking, perplexity anchor, tied-vs-untied, chunked CE,
MTP) do not depend on scale.
"""
from __future__ import annotations
import numpy as np
from src import nn


def init_params(vocab_size, d_model, num_heads, d_ff, num_layers, tie_head, seed=0):
    rng = np.random.default_rng(seed)

    def small(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float64)

    params = {"W_embed": small(vocab_size, d_model)}
    blocks = []
    for _ in range(num_layers):
        blocks.append({
            "attn_norm_g": np.ones(d_model),
            "W_q": small(d_model, d_model),
            "W_k": small(d_model, d_model),
            "W_v": small(d_model, d_model),
            "W_o": small(d_model, d_model),
            "ffn_norm_g": np.ones(d_model),
            "W_gate": small(d_model, d_ff),
            "W_up": small(d_model, d_ff),
            "W_down": small(d_ff, d_model),
        })
    params["blocks"] = blocks
    params["final_norm_g"] = np.ones(d_model)

    if tie_head:
        params["W_head"] = params["W_embed"]  # same array, tied
    else:
        params["W_head"] = small(vocab_size, d_model)

    params["W_head2"] = small(vocab_size, d_model)  # MTP head, always untied

    meta = dict(vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
                d_ff=d_ff, num_layers=num_layers, tie_head=tie_head)
    return params, meta


def count_params(params, meta):
    """Return (tied_total, untied_total) parameter counts for the *head only*,
    and the full-model totals for both configurations, so the comparison in
    Part 1 item 6 is apples-to-apples."""
    V, D = meta["vocab_size"], meta["d_model"]
    head_tied = 0  # tied head adds no new parameters beyond the embedding
    head_untied = V * D

    def block_params(b):
        return sum(np.prod(w.shape) for w in [
            b["W_q"], b["W_k"], b["W_v"], b["W_o"],
            b["W_gate"], b["W_up"], b["W_down"],
        ]) + b["attn_norm_g"].size + b["ffn_norm_g"].size

    trunk = int(sum(block_params(b) for b in params["blocks"]))
    embed = V * D
    final_norm = params["final_norm_g"].size

    total_tied = embed + trunk + final_norm + head_tied
    total_untied = embed + trunk + final_norm + head_untied
    return dict(
        embed_params=int(embed), trunk_params=int(trunk),
        head_params_tied=int(head_tied), head_params_untied=int(head_untied),
        total_tied=int(total_tied), total_untied=int(total_untied),
    )


def forward_trunk(tokens, params, meta):
    """tokens: [B,T] -> hidden: [B,T,D]. Returns hidden + full cache list."""
    h, c_embed = nn.embedding_forward(tokens, params["W_embed"])
    block_caches = []
    for b in params["blocks"]:
        normed1, c_n1 = nn.rmsnorm_forward(h, b["attn_norm_g"])
        attn_out, c_attn = nn.causal_attention_forward(
            normed1, b["W_q"], b["W_k"], b["W_v"], b["W_o"], meta["num_heads"])
        h = h + attn_out
        residual1_cache = None  # addition backward is identity, nothing to store

        normed2, c_n2 = nn.rmsnorm_forward(h, b["ffn_norm_g"])
        ffn_out, c_ffn = nn.swiglu_ffn_forward(normed2, b["W_gate"], b["W_up"], b["W_down"])
        h = h + ffn_out

        block_caches.append(dict(c_n1=c_n1, c_attn=c_attn, c_n2=c_n2, c_ffn=c_ffn))
    h_final, c_final_norm = nn.rmsnorm_forward(h, params["final_norm_g"])
    cache = dict(c_embed=c_embed, block_caches=block_caches, c_final_norm=c_final_norm,
                 tokens=tokens)
    return h_final, cache


def backward_trunk(d_hfinal, cache, params, meta):
    grads = {"blocks": [dict() for _ in params["blocks"]]}
    dh, g_fn = nn.rmsnorm_backward(d_hfinal, cache["c_final_norm"])
    grads["final_norm_g"] = g_fn["g"]

    for i in reversed(range(len(params["blocks"]))):
        bc = cache["block_caches"][i]
        # backward through: h = h_pre_ffn + ffn(norm2(h_pre_ffn))
        d_ffn_out = dh  # gradient flows to both the residual and the branch
        d_normed2, g_ffn = nn.swiglu_ffn_backward(d_ffn_out, bc["c_ffn"])
        d_h_pre_ffn_from_branch, g_n2 = nn.rmsnorm_backward(d_normed2, bc["c_n2"])
        dh_pre_ffn = dh + d_h_pre_ffn_from_branch  # residual: identity + branch

        # backward through: h_pre_ffn = h_pre_attn + attn(norm1(h_pre_attn))
        d_attn_out = dh_pre_ffn
        d_normed1, g_attn = nn.causal_attention_backward(d_attn_out, bc["c_attn"])
        d_h_pre_attn_from_branch, g_n1 = nn.rmsnorm_backward(d_normed1, bc["c_n1"])
        dh = dh_pre_ffn + d_h_pre_attn_from_branch

        grads["blocks"][i] = {
            "attn_norm_g": g_n1["g"], **g_attn,
            "ffn_norm_g": g_n2["g"], **g_ffn,
        }

    g_embed = nn.embedding_backward(dh, cache["c_embed"])
    grads["W_embed_from_trunk"] = g_embed["W_embed"]
    return grads
