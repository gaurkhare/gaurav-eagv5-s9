"""Hand-written Adam, operating on the nested param dict from model.py."""
from __future__ import annotations
import numpy as np


def _leaves(d, prefix=""):
    """Yield (path, array) for every leaf array in the nested params dict."""
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _leaves(v, prefix + k + "/")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _leaves(v, prefix + str(i) + "/")
    else:
        yield prefix.rstrip("/"), d


def _get(d, path):
    parts = path.split("/")
    cur = d
    for p in parts:
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    return cur


def _set(d, path, value):
    parts = path.split("/")
    cur = d
    for p in parts[:-1]:
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


class Adam:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}
        for path, arr in _leaves(params):
            self.m[path] = np.zeros_like(arr)
            self.v[path] = np.zeros_like(arr)

    def step(self, params, grads_by_path: dict):
        """grads_by_path: {path: gradient_array}. Any leaf not present is
        left unchanged (e.g. tied-head sharing means only one path exists)."""
        self.t += 1
        for path, g in grads_by_path.items():
            if g is None:
                continue
            m = self.b1 * self.m[path] + (1 - self.b1) * g
            v = self.b2 * self.v[path] + (1 - self.b2) * (g * g)
            self.m[path], self.v[path] = m, v
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            cur = _get(params, path)
            _set(params, path, cur - update)
