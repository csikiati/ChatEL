"""How the Olvasó reads its own four hidden quantities (charge, steadiness, contact, effort), using only what the
engine itself has: its felt channels (y: six body feelings, the felt act and how bad it feels), the felt channels its
current reading of itself expects (belief over patterns × each pattern's mean felt vector), and how its own body
looks to it (the 'me' part of its outside).

Until Dec 2026 ChatEL took this reading from the engine's `hm` table instead. The engine calls that table the
"observer's record … the entity never uses it"; it is a running average of the TRUE hidden state, so every result
built on it relayed the experimenter's view (see reports/findings-20261208-architecture.md).

The map from those engine-own quantities to the four numbers is linear, fitted once offline (`python -m chatel
fitread`) on runs with random pushes, and checked on held-out seeds. Its held-out R² is the honest ceiling for any
claim that the Olvasó reads itself. The fit uses the true hidden state as the target, as any calibration does, but
the reading at run time sees only the engine-own inputs."""
import copy
import glob
import json
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "selfread.json")
NAMES = ["charge", "steadiness", "contact", "effort"]
SMOOTH = 0.1          # felt channels are noisy (sd 0.08 a tick): a short running average


def features(e, r, prev=None):
    """Engine-own inputs after one tick. prev: the smoothed part from the tick before (or None)."""
    y = np.asarray(r["y"], dtype=float)
    x = np.asarray(r["x"], dtype=float)
    me = x[16:18]                                   # how its own body looks to it (it sees itself)
    raw = np.concatenate([y, me])
    sm = raw.copy() if prev is None else prev + SMOOTH * (raw - prev)
    nx = len(x)
    b = np.asarray(e.belief if e.belief is not None else [], dtype=float)
    if len(b) and len(e.mu) >= len(b):
        expect = b @ e.mu[:len(b), nx:nx + len(y)]  # the felt channels its reading of itself expects
    else:
        expect = np.zeros(len(y))
    return sm, np.concatenate([[1.0], sm, expect])


class SelfRead:
    def __init__(self, path=WEIGHTS):
        self.W = None
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.W = np.asarray(json.load(f)["W"], dtype=float)

    def read(self, f):
        if self.W is None or self.W.shape[0] != len(f):
            raise RuntimeError("no fitted self-reading: run  python -m chatel fitread")
        return [float(min(1.0, max(0.0, v))) for v in f @ self.W]


def _collect(seed, script, rng, every=3):
    """Read a script with random secret pushes; return engine-own features and the true hidden state."""
    from .compare import load_script
    from .llm import Echo
    from .reader import Reader
    meta, turns = load_script(script)
    rd = Reader(seed, "en", 240)
    rd.s12.trace = []
    echo = Echo()
    for i, u in enumerate(turns):
        at = i * meta["gap"]
        if rng.random() < 0.6:                        # a push, of any of the four, either way
            k = rng.randrange(4)
            rd.e.h[k] = min(1.0, max(0.0, rd.e.h[k] + rng.choice([-1, 1]) * rng.uniform(0.15, 0.45)))
        rd.read(u, "you", at)
        rd.read(echo.chat([dict(role="user", content=u)], seed=i), "self", at + 5)
    X = np.array([f for f, _ in rd.s12.trace[::every]])
    Y = np.array([h for _, h in rd.s12.trace[::every]])
    return X, Y


def fit(seeds_train=(101, 102, 103, 104, 105, 106), seeds_test=(107, 108, 109), ridge=1e-2, out=WEIGHTS, scripts=None):
    scripts = scripts or sorted(glob.glob(os.path.join(HERE, "..", "examples", "scripts", "*.txt")))
    def data(seeds):
        Xs, Ys, G = [], [], []
        for s in seeds:
            rng = random.Random(1000 + s)
            for sc in scripts:
                X, Y = _collect(s, sc, rng)
                Xs.append(X)
                Ys.append(Y)
                G += [len(Xs)] * len(X)
        return np.vstack(Xs), np.vstack(Ys), np.array(G)
    Xtr, Ytr, _ = data(seeds_train)
    Xte, Yte, Gte = data(seeds_test)
    reg = ridge * np.eye(Xtr.shape[1])
    reg[0, 0] = 0.0
    W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
    P = np.clip(Xte @ W, 0, 1)
    def _r2(y, p):
        return round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3)
    r2 = {n: _r2(Yte[:, i], P[:, i]) for i, n in enumerate(NAMES)}
    # within one Olvasó: each run's own mean taken out. Every Olvasó has its own body (its own felt wiring), so the
    # level it reads can be off while the changes are right; the bridge only uses changes against its own usual.
    def _dm(A):
        A = A.copy()
        for g in np.unique(Gte):
            A[Gte == g] -= A[Gte == g].mean(axis=0)
        return A
    Yd, Pd = _dm(Yte), _dm(P)
    r2_within = {n: _r2(Yd[:, i], Pd[:, i]) for i, n in enumerate(NAMES)}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(W=W.round(6).tolist(), r2_held_out=r2, r2_held_out_within_run=r2_within, n_train=len(Xtr), n_test=len(Xte),
                       seeds_train=list(seeds_train), seeds_test=list(seeds_test),
                       inputs="1, smoothed y (8), smoothed own-body look (2), belief-expected y (8)"), f, indent=1)
    return r2, r2_within, len(Xtr), len(Xte)
