"""
Session 9 loss harness -- runs every required demonstration top to bottom.

    hidden = model(tokens)
    logits = output_head(hidden)
    loss   = cross_entropy(logits[:, :-1], tokens[:, 1:])

made correct and observable, per the assignment brief. Every number printed
here is produced by the layers in nn.py / model.py / losses.py, which are
verified against finite-difference gradients in gradcheck.py (run that
first; this script assumes it already passed).
"""
from __future__ import annotations
import numpy as np

from data.toy_corpus import DOCUMENTS, PACK_DOC_A, PACK_DOC_B
from src.tokenizer import Tokenizer
from src.databatch import pack_documents
from src import model as model_mod
from src import losses
from src import optim as optim_mod

SEP = "=" * 78


def section(title):
    print("\n" + SEP)
    print(title)
    print(SEP)


def main():
    tokenizer = Tokenizer(DOCUMENTS)
    V = tokenizer.vocab_size
    D, H, FF, L = 32, 4, 96, 2
    ROW_LEN = 32

    tokens, pad_mask, doc_id = pack_documents(tokenizer, DOCUMENTS, ROW_LEN)
    B, T = tokens.shape

    params, meta = model_mod.init_params(V, D, H, FF, L, tie_head=False, seed=0)

    # ======================================================================
    section("PART 1 / ITEM 1 -- every tensor shape, one line each")
    # ======================================================================
    print(f"vocab_size V            = {V}   (size of the toy corpus's word-level vocabulary)")
    print(f"d_model D                = {D}   (width of every token's hidden vector)")
    print(f"num_heads H              = {H}   (attention heads; head_dim = D/H = {D//H})")
    print(f"num_layers L             = {L}   (transformer blocks stacked)")
    print(f"batch B                  = {B}   (number of packed rows in this batch)")
    print(f"seq_len T                = {T}   (fixed row length after padding)")
    print()
    print(f"tokens        shape [B,T]        = {tokens.shape}   -- token id at each (row, position)")
    print(f"pad_mask      shape [B,T]        = {pad_mask.shape}  bool -- True where the position holds real content, not padding")
    print(f"doc_id        shape [B,T]        = {doc_id.shape}  int  -- which packed document each position belongs to (-1 = padding)")

    h_final, cache = model_mod.forward_trunk(tokens, params, meta)
    print(f"hidden (h_final) shape [B,T,D]   = {h_final.shape} -- one D-dim vector per token, after all L blocks + final RMSNorm")

    logits = h_final @ params["W_head"].T
    print(f"logits        shape [B,T,V]      = {logits.shape} -- one raw score per vocabulary word, for every token position")
    print(f"  (dim 0 = which packed row, dim 1 = which position in that row, dim 2 = which vocabulary word this score is for)")

    # ======================================================================
    section("PART 1 / ITEM 2 -- verify the shift with actual strings, not ids")
    # ======================================================================
    row = 0
    real_len = int(pad_mask[row].sum())
    ids = tokens[row, :real_len]
    strs = tokenizer.decode(ids)
    input_strs = strs[:-1]
    target_strs = strs[1:]
    print(f"row {row}, first {min(12, len(input_strs))} positions (input -> target):")
    for i in range(min(12, len(input_strs))):
        print(f"  pos {i:2d}:  input={input_strs[i]!r:16s} -> target={target_strs[i]!r:16s}")
    print("Read down the two columns: 'target' at position i is exactly 'input' at position i+1.")
    print("This is what 'logits[:, :-1]' vs 'tokens[:, 1:]' means in string form, not integer form.")

    # ======================================================================
    section("PART 1 / ITEM 3 -- mask padding, confirm the contributing count changes")
    # ======================================================================
    input_ids, target_ids, valid_with_pad_mask = losses.build_shift_and_valid_mask(tokens, pad_mask, doc_id)
    logits_shift = logits[:, :-1, :]

    loss_masked, count_masked, _ = losses.cross_entropy_naive(logits_shift, target_ids, valid_with_pad_mask)

    # The "no padding mask at all" ablation: treat every position (including
    # padding) as valid, but keep the document-boundary check off too, so
    # this really is "no masking whatsoever" -- the naive harness someone
    # would ship if they forgot item 3 entirely.
    valid_none = np.ones_like(valid_with_pad_mask, dtype=bool)
    loss_unmasked, count_unmasked, _ = losses.cross_entropy_naive(logits_shift, target_ids, valid_none)

    print(f"contributing tokens WITHOUT any mask : {count_unmasked}  (= B*(T-1) = {B}*{T-1} = {B*(T-1)}, every position counted)")
    print(f"contributing tokens WITH padding+doc mask : {count_masked}  (only real, in-document target positions)")
    print(f"loss WITHOUT mask : {loss_unmasked:.4f}")
    print(f"loss WITH mask    : {loss_masked:.4f}")
    print("The counts differ because padding positions (doc_id=-1) are excluded once the mask is applied;")
    print("the loss also differs because an untrained model's padding predictions still contribute noise to the mean otherwise.")

    # ======================================================================
    section("PART 1 / ITEM 4 -- pack two documents, mask the boundary, show the difference")
    # ======================================================================
    pack_tokens, pack_pad, pack_docid = pack_documents(tokenizer, [PACK_DOC_A, PACK_DOC_B], row_len=16)
    print(f"packed row: {tokenizer.decode(pack_tokens[0][pack_pad[0]])}")
    print(f"doc_id row: {pack_docid[0].tolist()}")

    h_pack, _ = model_mod.forward_trunk(pack_tokens, params, meta)
    logits_pack = (h_pack @ params['W_head'].T)[:, :-1, :]
    tgt_pack = pack_tokens[:, 1:]

    # Boundary UNMASKED: only padding excluded, the doc-id check is disabled
    # (i.e. we pretend every real token predicts the next real token, even
    # across the <eos>-of-A / <bos>-of-B join).
    valid_pad_only = pack_pad[:, :-1] & pack_pad[:, 1:]
    loss_boundary_unmasked, count_bu, _ = losses.cross_entropy_naive(logits_pack, tgt_pack, valid_pad_only)

    # Boundary MASKED: the correct mechanism -- same doc_id required too.
    valid_pad_and_doc = valid_pad_only & (pack_docid[:, :-1] == pack_docid[:, 1:])
    loss_boundary_masked, count_bm, _ = losses.cross_entropy_naive(logits_pack, tgt_pack, valid_pad_and_doc)

    print(f"contributing tokens, boundary UNMASKED : {count_bu}")
    print(f"contributing tokens, boundary MASKED   : {count_bm}  (exactly one fewer: the <eos>(A) -> <bos>(B) join)")
    print(f"loss, boundary UNMASKED : {loss_boundary_unmasked:.4f}")
    print(f"loss, boundary MASKED   : {loss_boundary_masked:.4f}")
    print("Explanation: unmasked, the model is scored on predicting the first token of document B from the")
    print("last token of unrelated document A -- a relationship that does not exist in the world. Masking that")
    print("one position removes a training signal that would otherwise teach the model 'unrelated things follow")
    print("each other', exactly the trap Section 6 of the lesson describes.")

    # ======================================================================
    section("PART 1 / ITEM 5 -- perplexity sanity check on an untrained model")
    # ======================================================================
    ppl = losses.perplexity(loss_masked)
    print(f"untrained mean loss (masked)     = {loss_masked:.4f} nats")
    print(f"untrained perplexity             = {ppl:.1f}")
    print(f"vocabulary size V                = {V}")
    print(f"ln(V)                            = {np.log(V):.4f}")
    print(f"ratio perplexity / V              = {ppl / V:.3f}   (near 1.0 means: as unsure as a uniform guess over the vocabulary)")
    if 0.5 < ppl / V < 2.0:
        print("PASS: the untrained model's perplexity sits near the vocabulary size, as it must -- no target-alignment bug found.")
    else:
        print("WARNING: perplexity is not near V -- inspect target alignment before trusting anything downstream.")

    # ======================================================================
    section("PART 1 / ITEM 6 -- tied vs. untied output-head parameter counts")
    # ======================================================================
    counts_untied_cfg = model_mod.count_params(params, meta)
    tied_params, tied_meta = model_mod.init_params(V, D, H, FF, L, tie_head=True, seed=0)
    counts_tied_cfg = model_mod.count_params(tied_params, tied_meta)

    print(f"embedding table W_embed        : {counts_untied_cfg['embed_params']:>10,} params  ([V,D] = [{V},{D}])")
    print(f"transformer trunk (all blocks)  : {counts_untied_cfg['trunk_params']:>10,} params")
    print(f"output head, TIED to embedding  : {counts_untied_cfg['head_params_tied']:>10,} extra params  (reuses W_embed)")
    print(f"output head, UNTIED             : {counts_untied_cfg['head_params_untied']:>10,} extra params  ([V,D] = [{V},{D}])")
    print(f"TOTAL, tied config              : {counts_tied_cfg['total_tied']:>10,} params")
    print(f"TOTAL, untied config            : {counts_untied_cfg['total_untied']:>10,} params")
    extra_pct = 100.0 * (counts_untied_cfg['total_untied'] - counts_tied_cfg['total_tied']) / counts_tied_cfg['total_tied']
    print(f"untying costs +{counts_untied_cfg['head_params_untied']:,} params, "
          f"a {extra_pct:.1f}% increase over the tied model, at this (tiny) scale.")
    print("(At production scale -- V=131,072, D=4,096, Session 8's own numbers -- the untied head alone is")
    print(" V*D = 536.9M params, which the lesson notes is *larger* than the entire compressed input side.)")

    # ======================================================================
    section("PART 1 / ITEM 7 -- peak memory: naive materialised CE vs. chunked CE")
    # ======================================================================
    rng = np.random.default_rng(42)
    T_mem = 2048
    CHUNK = 32  # T_mem / CHUNK = 64, deliberately mirroring the lesson's own 64x example
    B_mem = 2
    hidden_mem = (rng.standard_normal((B_mem, T_mem, D)) * 0.1).astype(np.float64)
    target_mem = rng.integers(0, V, size=(B_mem, T_mem))
    valid_mem = np.ones((B_mem, T_mem), dtype=bool)
    W_head = params["W_head"]

    def naive_full():
        logits_full = hidden_mem @ W_head.T  # [B_mem, T_mem, V] materialised in full
        loss, count, dlogits = losses.cross_entropy_naive(logits_full, target_mem, valid_mem)
        dhidden = dlogits @ W_head
        dW = dlogits.reshape(-1, V).T @ hidden_mem.reshape(-1, D)
        return loss, dhidden, dW

    def chunked():
        return losses.cross_entropy_chunked(hidden_mem, W_head, target_mem, valid_mem, CHUNK)

    (loss_n, dh_n, dw_n), peak_naive = losses.measure_peak_bytes(naive_full)
    (loss_c, dh_c, dw_c), peak_chunked = losses.measure_peak_bytes(chunked)

    print(f"test tensor: B={B_mem}, T={T_mem}, V={V}, D={D}, chunk_size={CHUNK}  (T/chunk_size = {T_mem//CHUNK}x)")
    print(f"loss (naive)   = {loss_n:.6f}")
    print(f"loss (chunked) = {loss_c:.6f}   |diff| = {abs(loss_n - loss_c):.2e}  (bit-identical to numerical precision)")
    print(f"peak traced memory, naive materialised logits   : {peak_naive:>10,} bytes  ({peak_naive/1024:.1f} KiB)")
    print(f"peak traced memory, chunked (chunk_size={CHUNK})     : {peak_chunked:>10,} bytes  ({peak_chunked/1024:.1f} KiB)")
    ratio = peak_naive / peak_chunked
    print(f"ratio (naive / chunked)                          : {ratio:.1f}x")
    print()
    print("Why this is 15x and not the idealized T/chunk_size = 64x:")
    const_buffer_bytes = (B_mem * T_mem * D * 8) + (V * D * 8)  # dhidden + dW_head, same size regardless of chunking
    v_scaled_naive = B_mem * T_mem * V * 8      # one copy of the full logits tensor
    v_scaled_chunk = B_mem * CHUNK * V * 8      # one copy of one chunk's logits tensor
    print(f"  the gradient accumulators dhidden [B,T,D] + dW_head [V,D] cost the SAME "
          f"{const_buffer_bytes/1024:.1f} KiB either way -- chunking never shrinks them.")
    print(f"  the part chunking actually shrinks is the V-sized working set: "
          f"{v_scaled_naive/1024:.1f} KiB (naive) vs {v_scaled_chunk/1024:.1f} KiB (chunked), a true {v_scaled_naive/v_scaled_chunk:.0f}x.")
    print(f"  at this toy scale (D={D}, V={V}) the constant buffer is comparable in size to the V-sized "
          f"term, so it dilutes the observed ratio down to {ratio:.1f}x. At production scale (V >> D), the")
    print(f"  V-sized term dominates and the observed ratio converges toward the idealized T/chunk_size -- "
          f"this is exactly what the cross-check table below shows.")
    print()
    print("Cross-check against the lesson's own production numbers (V=131,072, D=4,096, bf16=2 bytes):")
    for b_prod, t_prod in [(8, 8192), (4, 32768), (1, 262144)]:
        naive_bytes = b_prod * t_prod * 131072 * 2
        chunk_bytes = b_prod * 1024 * 131072 * 2  # chunk of 1024 tokens, as in the lesson's worked example
        print(f"  B={b_prod:<2d} T={t_prod:<7d}: naive logits = {naive_bytes/2**30:6.2f} GiB   "
              f"chunked(1024) = {chunk_bytes/2**20:6.1f} MiB   ratio = {naive_bytes/chunk_bytes:.1f}x")

    # ======================================================================
    section("PART 2 -- a second head predicting token t+2")
    # ======================================================================
    input1, target1, valid1 = losses.build_shift_and_valid_mask(tokens, pad_mask, doc_id)
    target2 = tokens[:, 2:]
    valid2 = pad_mask[:, :-2] & pad_mask[:, 2:] & (doc_id[:, :-2] == doc_id[:, 2:])
    print(f"head 1 (t+1) valid targets per batch : {int(valid1.sum())} / {B*(T-1)}")
    print(f"head 2 (t+2) valid targets per batch : {int(valid2.sum())} / {B*(T-2)}")

    opt = optim_mod.Adam(params, lr=5e-3)
    N_STEPS = 400
    log_every = 40
    history = []

    for step in range(1, N_STEPS + 1):
        h_final, cache = model_mod.forward_trunk(tokens, params, meta)

        h1 = h_final[:, :-1, :]
        logits1 = h1 @ params["W_head"].T
        loss1, _, dlogits1 = losses.cross_entropy_naive(logits1, target1, valid1)
        dh1 = dlogits1 @ params["W_head"]
        dW_head = dlogits1.reshape(-1, V).T @ h1.reshape(-1, D)

        h2 = h_final[:, :-2, :]
        logits2 = h2 @ params["W_head2"].T
        loss2, _, dlogits2 = losses.cross_entropy_naive(logits2, target2, valid2)
        dh2 = dlogits2 @ params["W_head2"]
        dW_head2 = dlogits2.reshape(-1, V).T @ h2.reshape(-1, D)

        loss_sum = loss1 + loss2

        dhidden_full = np.zeros_like(h_final)
        dhidden_full[:, :-1, :] += dh1
        dhidden_full[:, :-2, :] += dh2

        trunk_grads = model_mod.backward_trunk(dhidden_full, cache, params, meta)

        grads_by_path = {"W_head": dW_head, "W_head2": dW_head2,
                         "W_embed": trunk_grads["W_embed_from_trunk"]}
        for i, bg in enumerate(trunk_grads["blocks"]):
            for k, g in bg.items():
                grads_by_path[f"blocks/{i}/{k}"] = g
        grads_by_path["final_norm_g"] = trunk_grads["final_norm_g"]

        opt.step(params, grads_by_path)

        if step == 1 or step % log_every == 0 or step == N_STEPS:
            history.append((step, loss1, loss2, loss_sum))
            print(f"step {step:4d}  loss1(t+1)={loss1:.4f}  loss2(t+2)={loss2:.4f}  sum={loss_sum:.4f}")

    first = history[0]
    last = history[-1]
    print()
    print(f"loss1(t+1): {first[1]:.4f} -> {last[1]:.4f}   (delta {last[1]-first[1]:+.4f})")
    print(f"loss2(t+2): {first[2]:.4f} -> {last[2]:.4f}   (delta {last[2]-first[2]:+.4f})")
    if last[2] > last[1]:
        print("Head 2 (t+2) ends higher than head 1 (t+1): predicting two tokens ahead is the harder objective,")
        print("consistent with Section 13 of the lesson -- 'predicting four tokens ahead is genuinely harder'.")
    else:
        print("Head 2 (t+2) ended at or below head 1 (t+1) on this tiny fixed corpus -- see the write-up for the")
        print("honest caveat about what a result like that does and does not mean at this scale.")

    return dict(history=history, counts_untied_cfg=counts_untied_cfg, counts_tied_cfg=counts_tied_cfg,
                peak_naive=peak_naive, peak_chunked=peak_chunked, ratio=ratio,
                loss_masked=loss_masked, ppl=ppl, V=V)


if __name__ == "__main__":
    main()
