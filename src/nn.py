"""
Hand-written forward/backward layers. NumPy only, no autodiff framework.

Every function follows the same contract:
    forward(...)              -> (output, cache)
    backward(d_output, cache) -> grads_dict, d_inputs...

Shapes use the convention from the Session 9 lesson: B = batch, T = sequence
length, D = d_model, H = num heads, Dh = head_dim (D = H * Dh), V = vocab.
"""
from __future__ import annotations
import numpy as np

EPS = 1e-6


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------
def embedding_forward(tokens: np.ndarray, W_embed: np.ndarray):
    """tokens: [B,T] int64. W_embed: [V,D]. -> h0: [B,T,D]"""
    h0 = W_embed[tokens]  # gather
    cache = {"tokens": tokens, "V": W_embed.shape[0]}
    return h0, cache


def embedding_backward(d_h0: np.ndarray, cache):
    """Scatter-add gradient back into the embedding rows that were read."""
    tokens, V = cache["tokens"], cache["V"]
    D = d_h0.shape[-1]
    dW = np.zeros((V, D), dtype=d_h0.dtype)
    np.add.at(dW, tokens, d_h0)
    return {"W_embed": dW}


# --------------------------------------------------------------------------
# RMSNorm
# --------------------------------------------------------------------------
def rmsnorm_forward(x: np.ndarray, g: np.ndarray):
    """x: [..., D], g: [D]. y = x / rms(x) * g"""
    ms = np.mean(x * x, axis=-1, keepdims=True)  # [...,1]
    rms = np.sqrt(ms + EPS)
    x_norm = x / rms
    y = x_norm * g
    cache = {"x": x, "g": g, "rms": rms, "x_norm": x_norm}
    return y, cache


def rmsnorm_backward(dy: np.ndarray, cache):
    x, g, rms, x_norm = cache["x"], cache["g"], cache["rms"], cache["x_norm"]
    D = x.shape[-1]
    dg = np.sum(dy * x_norm, axis=tuple(range(dy.ndim - 1)))
    dx_norm = dy * g
    # d/dx of (x / rms(x)): rms depends on x too.
    # x_norm = x * rms^{-1}; d(rms^{-1})/dx_j = -x_j / (D * rms^3)
    # dx_i = dx_norm_i / rms - (x_i / (D * rms^3)) * sum_j(dx_norm_j * x_j)
    dot = np.sum(dx_norm * x, axis=-1, keepdims=True)
    dx = dx_norm / rms - x * dot / (D * rms ** 3)
    return dx, {"g": dg}


# --------------------------------------------------------------------------
# Linear (no bias, matches modern decoder-only convention)
# --------------------------------------------------------------------------
def linear_forward(x: np.ndarray, W: np.ndarray):
    """x: [...,Din], W: [Din,Dout] -> y: [...,Dout]"""
    y = x @ W
    cache = {"x": x, "W": W}
    return y, cache


def linear_backward(dy: np.ndarray, cache):
    x, W = cache["x"], cache["W"]
    flat_x = x.reshape(-1, x.shape[-1])
    flat_dy = dy.reshape(-1, dy.shape[-1])
    dW = flat_x.T @ flat_dy
    dx = dy @ W.T
    return dx, {"W": dW}


# --------------------------------------------------------------------------
# SiLU
# --------------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def silu_forward(x: np.ndarray):
    s = sigmoid(x)
    y = x * s
    return y, {"x": x, "s": s}


def silu_backward(dy: np.ndarray, cache):
    x, s = cache["x"], cache["s"]
    # d/dx [x*sigmoid(x)] = sigmoid(x) + x*sigmoid(x)*(1-sigmoid(x))
    dx = dy * (s + x * s * (1 - s))
    return dx


# --------------------------------------------------------------------------
# SwiGLU FFN: down( silu(gate(h)) * up(h) )
# --------------------------------------------------------------------------
def swiglu_ffn_forward(x, W_gate, W_up, W_down):
    gate_pre, c_gate = linear_forward(x, W_gate)
    up_out, c_up = linear_forward(x, W_up)
    act, c_silu = silu_forward(gate_pre)
    hidden = act * up_out
    out, c_down = linear_forward(hidden, W_down)
    cache = dict(c_gate=c_gate, c_up=c_up, c_silu=c_silu, c_down=c_down,
                 act=act, up_out=up_out)
    return out, cache


def swiglu_ffn_backward(dout, cache):
    d_hidden, g_down = linear_backward(dout, cache["c_down"])
    act, up_out = cache["act"], cache["up_out"]
    d_act = d_hidden * up_out
    d_up_out = d_hidden * act
    d_gate_pre = silu_backward(d_act, cache["c_silu"])
    dx1, g_gate = linear_backward(d_gate_pre, cache["c_gate"])
    dx2, g_up = linear_backward(d_up_out, cache["c_up"])
    dx = dx1 + dx2
    grads = {"W_gate": g_gate["W"], "W_up": g_up["W"], "W_down": g_down["W"]}
    return dx, grads


# --------------------------------------------------------------------------
# Causal multi-head self-attention
# --------------------------------------------------------------------------
def softmax_forward(z, axis=-1, mask_add=None):
    if mask_add is not None:
        z = z + mask_add
    z = z - np.max(z, axis=axis, keepdims=True)
    ez = np.exp(z)
    p = ez / np.sum(ez, axis=axis, keepdims=True)
    return p


def causal_attention_forward(x, W_q, W_k, W_v, W_o, num_heads):
    B, T, D = x.shape
    Dh = D // num_heads
    q, c_q = linear_forward(x, W_q)
    k, c_k = linear_forward(x, W_k)
    v, c_v = linear_forward(x, W_v)

    def split_heads(t):
        return t.reshape(B, T, num_heads, Dh).transpose(0, 2, 1, 3)  # [B,H,T,Dh]

    qh, kh, vh = split_heads(q), split_heads(k), split_heads(v)
    scale = 1.0 / np.sqrt(Dh)
    scores = np.einsum("bhtd,bhsd->bhts", qh, kh) * scale  # [B,H,T,T]
    causal_bias = np.triu(np.full((T, T), -1e9), k=1)  # future positions blocked
    p = softmax_forward(scores, axis=-1, mask_add=causal_bias)  # [B,H,T,T]
    out_h = np.einsum("bhts,bhsd->bhtd", p, vh)  # [B,H,T,Dh]
    out = out_h.transpose(0, 2, 1, 3).reshape(B, T, D)
    o, c_o = linear_forward(out, W_o)

    cache = dict(c_q=c_q, c_k=c_k, c_v=c_v, c_o=c_o, p=p, qh=qh, kh=kh, vh=vh,
                 B=B, T=T, D=D, num_heads=num_heads, Dh=Dh, scale=scale)
    return o, cache


def causal_attention_backward(do, cache):
    B, T, D, H, Dh = cache["B"], cache["T"], cache["D"], cache["num_heads"], cache["Dh"]
    p, qh, kh, vh, scale = cache["p"], cache["qh"], cache["kh"], cache["vh"], cache["scale"]

    d_out, g_o = linear_backward(do, cache["c_o"])
    d_out_h = d_out.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)  # [B,H,T,Dh]

    d_p = np.einsum("bhtd,bhsd->bhts", d_out_h, vh)  # [B,H,T,T]
    d_vh = np.einsum("bhts,bhtd->bhsd", p, d_out_h)  # [B,H,T,Dh]

    # softmax backward: dz_i = p_i * (d_p_i - sum_j p_j d_p_j)
    row_dot = np.sum(p * d_p, axis=-1, keepdims=True)
    d_scores = p * (d_p - row_dot) * scale

    d_qh = np.einsum("bhts,bhsd->bhtd", d_scores, kh)
    d_kh = np.einsum("bhts,bhtd->bhsd", d_scores, qh)

    def merge_heads(t):
        return t.transpose(0, 2, 1, 3).reshape(B, T, D)

    dq, dk, dv = merge_heads(d_qh), merge_heads(d_kh), merge_heads(d_vh)

    dx_q, g_q = linear_backward(dq, cache["c_q"])
    dx_k, g_k = linear_backward(dk, cache["c_k"])
    dx_v, g_v = linear_backward(dv, cache["c_v"])
    dx = dx_q + dx_k + dx_v

    grads = {"W_q": g_q["W"], "W_k": g_k["W"], "W_v": g_v["W"], "W_o": g_o["W"]}
    return dx, grads
