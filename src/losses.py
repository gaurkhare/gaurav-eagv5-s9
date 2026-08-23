"""
The loss harness itself -- this module is the direct answer to Part 1 of the
Session 9 assignment.

Design note on masking: padding-mask and document-boundary-mask are
implemented as ONE mechanism, not two. A target position is "valid" iff
(a) both the input and target position are real (non-pad) tokens, and
(b) the input and target position belong to the same document. Padding is
just the degenerate case of a document boundary between real content and
filler. Treating them as the same mask is what makes the boundary-masking
demonstration (item 4) a true ablation of item 3's mechanism, not a new one.
"""
from __future__ import annotations
import tracemalloc
import numpy as np
from src import nn


def build_shift_and_valid_mask(tokens, pad_mask, doc_id):
    """tokens,pad_mask,doc_id: [B,T]. Returns input_ids, target_ids,
    valid[B,T-1] (bool) for the standard next-token shift."""
    input_ids = tokens[:, :-1]
    target_ids = tokens[:, 1:]
    valid = (
        pad_mask[:, :-1] & pad_mask[:, 1:] &
        (doc_id[:, :-1] == doc_id[:, 1:])
    )
    return input_ids, target_ids, valid


def cross_entropy_naive(logits, target_ids, valid):
    """logits: [B,Tm1,V]. target_ids,valid: [B,Tm1].
    Numerically-stable: L = -z_y + logsumexp(z).
    Returns (mean_loss, contributing_count, dlogits)."""
    B, Tm1, V = logits.shape
    z = logits - np.max(logits, axis=-1, keepdims=True)
    logsumexp = np.log(np.sum(np.exp(z), axis=-1)) + np.max(logits, axis=-1)
    z_y = np.take_along_axis(logits, target_ids[..., None], axis=-1)[..., 0]
    per_pos_loss = -z_y + logsumexp  # [B,Tm1]

    valid_f = valid.astype(logits.dtype)
    count = valid_f.sum()
    count = max(count, 1.0)
    mean_loss = float((per_pos_loss * valid_f).sum() / count)

    p = nn.softmax_forward(logits, axis=-1)
    onehot = np.zeros_like(logits)
    np.put_along_axis(onehot, target_ids[..., None], 1.0, axis=-1)
    dlogits = (p - onehot) * valid_f[..., None] / count

    return mean_loss, int(valid.sum()), dlogits


def perplexity(mean_loss: float) -> float:
    return float(np.exp(mean_loss))


def cross_entropy_chunked(hidden, W_head, target_ids, valid, chunk_size):
    """hidden: [B,Tm1,D] (already shifted to align with target_ids/valid).
    Computes the identical loss as cross_entropy_naive but never
    materialises the full [B,Tm1,V] logits tensor -- only one chunk's worth
    at a time, matching lesson Section 10 approach #3.
    Returns (mean_loss, dhidden, dW_head)."""
    B, Tm1, D = hidden.shape
    V = W_head.shape[0]
    total_loss_sum = 0.0
    total_count = 0
    dhidden = np.zeros_like(hidden)
    dW_head = np.zeros_like(W_head)

    for start in range(0, Tm1, chunk_size):
        end = min(start + chunk_size, Tm1)
        h_chunk = hidden[:, start:end, :]                      # [B,c,D]
        tgt_chunk = target_ids[:, start:end]                    # [B,c]
        valid_chunk = valid[:, start:end]                       # [B,c]

        logits_chunk = h_chunk @ W_head.T                        # [B,c,V] -- the only
                                                                  # tensor of size V ever
                                                                  # alive at once
        z = logits_chunk - np.max(logits_chunk, axis=-1, keepdims=True)
        logsumexp = np.log(np.sum(np.exp(z), axis=-1)) + np.max(logits_chunk, axis=-1)
        z_y = np.take_along_axis(logits_chunk, tgt_chunk[..., None], axis=-1)[..., 0]
        per_pos_loss = -z_y + logsumexp

        valid_f = valid_chunk.astype(hidden.dtype)
        c = valid_f.sum()
        total_loss_sum += float((per_pos_loss * valid_f).sum())
        total_count += int(valid_chunk.sum())

        p = nn.softmax_forward(logits_chunk, axis=-1)
        onehot = np.zeros_like(logits_chunk)
        np.put_along_axis(onehot, tgt_chunk[..., None], 1.0, axis=-1)
        dlogits_chunk = (p - onehot) * valid_f[..., None]  # scaled by global count below

        dhidden[:, start:end, :] = dlogits_chunk @ W_head
        dW_head += dlogits_chunk.reshape(-1, V).T @ h_chunk.reshape(-1, D)
        # logits_chunk, z, p, onehot, dlogits_chunk go out of scope here --
        # the next iteration's chunk is the only [*, c, V] tensor alive.

    count = max(total_count, 1)
    mean_loss = total_loss_sum / count
    dhidden /= count
    dW_head /= count
    return mean_loss, dhidden, dW_head


def measure_peak_bytes(fn):
    """Run fn() under tracemalloc, return (result, peak_bytes_during_call).
    tracemalloc is stopped/restarted so each measurement is isolated."""
    tracemalloc.stop()
    tracemalloc.start()
    result = fn()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak
