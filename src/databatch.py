"""Pack variable-length documents into fixed-length rows, tracking which
document each token belongs to (doc_id) so document boundaries can be
identified and masked."""
from __future__ import annotations
import numpy as np


def pack_documents(tokenizer, doc_texts, row_len):
    """Greedily fills each row with whole documents (bos+ids+eos), moving to
    a new row when the next document would overflow. Returns:
        tokens   [B,row_len] int64  (pad_id where empty)
        pad_mask [B,row_len] bool   (True = real token)
        doc_id   [B,row_len] int64  (-1 for padding; otherwise a globally
                                      unique id per document instance, so
                                      identical documents packed twice still
                                      get distinct ids)
    """
    encoded = [tokenizer.encode(t) for t in doc_texts]
    rows_tokens, rows_docid = [], []
    cur_tokens, cur_docid = [], []
    next_doc_id = 0
    for ids in encoded:
        if len(cur_tokens) + len(ids) > row_len and cur_tokens:
            rows_tokens.append(cur_tokens)
            rows_docid.append(cur_docid)
            cur_tokens, cur_docid = [], []
        cur_tokens.extend(ids)
        cur_docid.extend([next_doc_id] * len(ids))
        next_doc_id += 1
    if cur_tokens:
        rows_tokens.append(cur_tokens)
        rows_docid.append(cur_docid)

    B = len(rows_tokens)
    tokens = np.full((B, row_len), tokenizer.pad_id, dtype=np.int64)
    pad_mask = np.zeros((B, row_len), dtype=bool)
    doc_id = np.full((B, row_len), -1, dtype=np.int64)
    for i, (ts, ds) in enumerate(zip(rows_tokens, rows_docid)):
        L = len(ts)
        tokens[i, :L] = ts
        pad_mask[i, :L] = True
        doc_id[i, :L] = ds
    return tokens, pad_mask, doc_id
