"""
Finite-difference gradient checks for every hand-written layer in nn.py.

This is run before anything else is trusted. If a backward pass here is
wrong, every number downstream (loss, perplexity, the MTP comparison) is
built on sand. Central difference, relative error reported per tensor.
"""
from __future__ import annotations
import numpy as np
from src import nn

rng = np.random.default_rng(0)


def rel_err(a, b):
    return np.max(np.abs(a - b) / (np.abs(a) + np.abs(b) + 1e-8))


def numerical_grad(f, x, eps=1e-5):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        fp = f()
        x[idx] = orig - eps
        fm = f()
        x[idx] = orig
        grad[idx] = (fp - fm) / (2 * eps)
    return grad


def scalar_loss(y, upstream):
    """Turns an arbitrary-shape output into a scalar via a fixed random
    upstream gradient direction, so d(loss)/dy = upstream exactly."""
    return np.sum(y * upstream)


def check_rmsnorm():
    B, T, D = 2, 3, 6
    x = rng.standard_normal((B, T, D))
    g = rng.standard_normal((D,))
    upstream = rng.standard_normal((B, T, D))

    y, cache = nn.rmsnorm_forward(x, g)
    dx, grads = nn.rmsnorm_backward(upstream, cache)

    def f_x():
        y2, _ = nn.rmsnorm_forward(x, g)
        return scalar_loss(y2, upstream)

    def f_g():
        y2, _ = nn.rmsnorm_forward(x, g)
        return scalar_loss(y2, upstream)

    num_dx = numerical_grad(f_x, x)
    num_dg = numerical_grad(f_g, g)
    print(f"  rmsnorm  dx rel_err={rel_err(dx, num_dx):.2e}  dg rel_err={rel_err(grads['g'], num_dg):.2e}")
    assert rel_err(dx, num_dx) < 1e-4
    assert rel_err(grads["g"], num_dg) < 1e-4


def check_linear():
    B, T, Din, Dout = 2, 3, 5, 4
    x = rng.standard_normal((B, T, Din))
    W = rng.standard_normal((Din, Dout))
    upstream = rng.standard_normal((B, T, Dout))

    y, cache = nn.linear_forward(x, W)
    dx, grads = nn.linear_backward(upstream, cache)

    def f_x():
        y2, _ = nn.linear_forward(x, W)
        return scalar_loss(y2, upstream)

    def f_w():
        y2, _ = nn.linear_forward(x, W)
        return scalar_loss(y2, upstream)

    num_dx = numerical_grad(f_x, x)
    num_dw = numerical_grad(f_w, W)
    print(f"  linear   dx rel_err={rel_err(dx, num_dx):.2e}  dW rel_err={rel_err(grads['W'], num_dw):.2e}")
    assert rel_err(dx, num_dx) < 1e-4
    assert rel_err(grads["W"], num_dw) < 1e-4


def check_swiglu():
    B, T, D, Dff = 2, 3, 6, 8
    x = rng.standard_normal((B, T, D))
    W_gate = rng.standard_normal((D, Dff)) * 0.3
    W_up = rng.standard_normal((D, Dff)) * 0.3
    W_down = rng.standard_normal((Dff, D)) * 0.3
    upstream = rng.standard_normal((B, T, D))

    out, cache = nn.swiglu_ffn_forward(x, W_gate, W_up, W_down)
    dx, grads = nn.swiglu_ffn_backward(upstream, cache)

    def f_x():
        o2, _ = nn.swiglu_ffn_forward(x, W_gate, W_up, W_down)
        return scalar_loss(o2, upstream)

    def f_wg():
        o2, _ = nn.swiglu_ffn_forward(x, W_gate, W_up, W_down)
        return scalar_loss(o2, upstream)

    num_dx = numerical_grad(f_x, x)
    num_dwg = numerical_grad(f_wg, W_gate)
    print(f"  swiglu   dx rel_err={rel_err(dx, num_dx):.2e}  dW_gate rel_err={rel_err(grads['W_gate'], num_dwg):.2e}")
    assert rel_err(dx, num_dx) < 1e-4
    assert rel_err(grads["W_gate"], num_dwg) < 1e-4


def check_attention():
    B, T, D, H = 2, 4, 8, 2
    x = rng.standard_normal((B, T, D)) * 0.5
    W_q = rng.standard_normal((D, D)) * 0.3
    W_k = rng.standard_normal((D, D)) * 0.3
    W_v = rng.standard_normal((D, D)) * 0.3
    W_o = rng.standard_normal((D, D)) * 0.3
    upstream = rng.standard_normal((B, T, D))

    out, cache = nn.causal_attention_forward(x, W_q, W_k, W_v, W_o, H)
    dx, grads = nn.causal_attention_backward(upstream, cache)

    def f_x():
        o2, _ = nn.causal_attention_forward(x, W_q, W_k, W_v, W_o, H)
        return scalar_loss(o2, upstream)

    def f_wq():
        o2, _ = nn.causal_attention_forward(x, W_q, W_k, W_v, W_o, H)
        return scalar_loss(o2, upstream)

    num_dx = numerical_grad(f_x, x)
    num_dwq = numerical_grad(f_wq, W_q)
    print(f"  attn     dx rel_err={rel_err(dx, num_dx):.2e}  dW_q rel_err={rel_err(grads['W_q'], num_dwq):.2e}")
    assert rel_err(dx, num_dx) < 1e-4
    assert rel_err(grads["W_q"], num_dwq) < 1e-4


def check_causal_mask_respected():
    """Confirm attention output at position t does not change if we alter
    tokens strictly after t -- i.e. the causal mask actually blocks the
    future, not just approximately."""
    B, T, D, H = 1, 5, 8, 2
    x = rng.standard_normal((B, T, D))
    W_q = rng.standard_normal((D, D)) * 0.3
    W_k = rng.standard_normal((D, D)) * 0.3
    W_v = rng.standard_normal((D, D)) * 0.3
    W_o = rng.standard_normal((D, D)) * 0.3

    out1, _ = nn.causal_attention_forward(x, W_q, W_k, W_v, W_o, H)
    x2 = x.copy()
    x2[:, 3:, :] = rng.standard_normal(x2[:, 3:, :].shape)  # corrupt future
    out2, _ = nn.causal_attention_forward(x2, W_q, W_k, W_v, W_o, H)
    diff_past = np.max(np.abs(out1[:, :3] - out2[:, :3]))
    print(f"  causal-mask leakage into positions <3 after corrupting future: {diff_past:.2e}")
    assert diff_past < 1e-10


def check_full_trunk():
    """The residual bookkeeping in model.py (dh = dh + d_from_branch, twice
    per block) is exactly the kind of place an off-by-one or a dropped term
    hides. Check the whole trunk end to end, gradient w.r.t. one weight
    matrix buried inside block 0, plus the embedding table."""
    from src import model as model_mod

    vocab_size, d_model, num_heads, d_ff, num_layers = 9, 8, 2, 12, 2
    params, meta = model_mod.init_params(
        vocab_size, d_model, num_heads, d_ff, num_layers, tie_head=False, seed=1)
    B, T = 2, 4
    tokens = rng.integers(0, vocab_size, size=(B, T))
    upstream = rng.standard_normal((B, T, d_model))

    h_final, cache = model_mod.forward_trunk(tokens, params, meta)
    grads = model_mod.backward_trunk(upstream, cache, params, meta)

    def loss_fn():
        h2, _ = model_mod.forward_trunk(tokens, params, meta)
        return scalar_loss(h2, upstream)

    # Weight buried two levels deep: block 0's W_q, and block 1's W_down.
    W_q0 = params["blocks"][0]["W_q"]
    num_dwq0 = numerical_grad(loss_fn, W_q0)
    print(f"  trunk    block0.W_q   rel_err={rel_err(grads['blocks'][0]['W_q'], num_dwq0):.2e}")
    assert rel_err(grads["blocks"][0]["W_q"], num_dwq0) < 1e-4

    W_down1 = params["blocks"][1]["W_down"]
    num_dwdown1 = numerical_grad(loss_fn, W_down1)
    print(f"  trunk    block1.W_down rel_err={rel_err(grads['blocks'][1]['W_down'], num_dwdown1):.2e}")
    assert rel_err(grads["blocks"][1]["W_down"], num_dwdown1) < 1e-4

    num_dwembed = numerical_grad(loss_fn, params["W_embed"])
    print(f"  trunk    W_embed      rel_err={rel_err(grads['W_embed_from_trunk'], num_dwembed):.2e}")
    assert rel_err(grads["W_embed_from_trunk"], num_dwembed) < 1e-4


def check_cross_entropy():
    from src import losses

    B, Tm1, V = 2, 5, 7
    logits = rng.standard_normal((B, Tm1, V))
    target_ids = rng.integers(0, V, size=(B, Tm1))
    valid = rng.random((B, Tm1)) > 0.3

    loss, count, dlogits = losses.cross_entropy_naive(logits, target_ids, valid)

    def f_logits():
        l2, _, _ = losses.cross_entropy_naive(logits, target_ids, valid)
        return l2

    num_dlogits = numerical_grad(f_logits, logits)
    print(f"  xent     dlogits rel_err={rel_err(dlogits, num_dlogits):.2e}  (loss={loss:.4f}, count={count})")
    assert rel_err(dlogits, num_dlogits) < 1e-4


def check_chunked_matches_naive():
    from src import losses

    B, Tm1, D, V = 2, 9, 6, 11
    hidden = rng.standard_normal((B, Tm1, D)) * 0.5
    W_head = rng.standard_normal((V, D)) * 0.3
    target_ids = rng.integers(0, V, size=(B, Tm1))
    valid = rng.random((B, Tm1)) > 0.2

    logits = hidden @ W_head.T
    loss_naive, count_naive, dlogits_naive = losses.cross_entropy_naive(logits, target_ids, valid)
    dhidden_naive = dlogits_naive @ W_head
    dW_naive = dlogits_naive.reshape(-1, V).T @ hidden.reshape(-1, D)

    for chunk_size in (1, 3, 4, Tm1):
        loss_chunked, dhidden_chunked, dW_chunked = losses.cross_entropy_chunked(
            hidden, W_head, target_ids, valid, chunk_size)
        loss_diff = abs(loss_naive - loss_chunked)
        dh_err = rel_err(dhidden_naive, dhidden_chunked)
        dw_err = rel_err(dW_naive, dW_chunked)
        print(f"  chunked(size={chunk_size})  |loss diff|={loss_diff:.2e}  dhidden rel_err={dh_err:.2e}  dW rel_err={dw_err:.2e}")
        assert loss_diff < 1e-10
        assert dh_err < 1e-8
        assert dw_err < 1e-8


if __name__ == "__main__":
    print("Gradient checks (finite difference vs. hand-written backward):")
    check_rmsnorm()
    check_linear()
    check_swiglu()
    check_attention()
    check_causal_mask_respected()
    check_full_trunk()
    check_cross_entropy()
    check_chunked_matches_naive()
    print("All gradient checks passed.")
