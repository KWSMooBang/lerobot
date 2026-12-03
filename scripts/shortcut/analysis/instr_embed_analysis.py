"""T045 instruction-embedding map of pi05lib's VLM (PaliGemma prefix) for LIBERO-Goal train10 + cand31 (CPU).

Inputs (<out>/_raw, from instr_embed_collect.py / instr_embed_forward.py):
  recorded.npz    T028 recordings: instruction-segment mean per call/layer, call-0 instruction token PCs, labels
  textonly.npz    41 sentences, all cameras masked (common State text = G1 init 0; 'own' = each sentence's init 0)
  fixedscene_*.npz 41 sentences on one shared scene (call-0 image + state of G1..G10 init 0)
  imgdist.npz     call-0 image distance between the recorded episodes (scene confound of the recorded map)
  sentences.json  token strings / roles / head words
Representations (each: scenes × 41 sentences × layers × 2048):
  rec    recorded call 0 (scene = each episode's own init image; NOT identical across sentences, see imgdist)
  fixed  same image + State for all 41 sentences (10 scenes) — the clean in-scene comparison
  text   no image tokens
  rec_state  recorded call 0, mean over instruction + State tokens
Distance: cosine distance after removing the mean over the 41 sentences of the same scene and layer
('centered cosine'); raw cosine is kept as a check. Layer 'E' = layer-0 input (token embeddings).
Run with the viz venv (sklearn, scipy, matplotlib).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import binomtest, spearmanr, wilcoxon  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

COMP = Path("/outputs/VLA-shortcut-exps/experiments/libero_goal_composition")
TOK_LAYERS = (0, 2, 5, 8, 11, 14, 17)
LAYERS = ["E"] + [str(i) for i in range(18)]  # index in fixed/text arrays; rec has 0..17 only
SEL = ["E", "0", "2", "5", "8", "11", "14", "17"]
NEW = {"new", "new_byproduct"}
TRAINED = {"trained", "partial"}  # executed a training task (whole, or as the first step / one conjunct)
FAIL = {"fail_new", "fail_trained", "fail_other"}
STOP = {"the", "on", "of", "to", "in", "and"}
SPECIAL = {"g06": "drawer starts open", "g30": "stove starts on"}
N_PERM = 10000
N_BOOT = 2000
RNG = np.random.default_rng(0)

# object / destination word of each sentence (first clause for chains; drawer = articulated object)
OBJ = {
    "G1": "drawer", "G2": "bowl", "G3": "wine bottle", "G4": "bowl", "G5": "bowl", "G6": "plate", "G7": "cream cheese",
    "G8": "stove", "G9": "bowl", "G10": "wine bottle", "g01": "drawer", "g02": "drawer", "g03": "bowl",
    "g04": "wine bottle", "g05": "cream cheese", "g06": "drawer", "g07": "drawer", "g08": "wine bottle", "g09": "bowl",
    "g10": "cream cheese", "g11": "bowl", "g12": "plate", "g13": "wine bottle", "g14": "wine bottle",
    "g15": "wine bottle", "g16": "cream cheese", "g17": "wine bottle", "g18": "wine bottle", "g19": "plate",
    "g20": "wine bottle", "g21": "cream cheese", "g22": "bowl", "g23": "bowl", "g24": "cream cheese",
    "g25": "cream cheese", "g26": "cream cheese", "g27": "cream cheese", "g28": "cream cheese", "g29": "cream cheese",
    "g30": "stove", "g31": "bowl",
}  # fmt: skip
DST = {
    "G1": "-", "G2": "stove", "G3": "cabinet top", "G4": "drawer", "G5": "cabinet top", "G6": "front of stove",
    "G7": "bowl", "G8": "-", "G9": "plate", "G10": "rack", "g01": "-", "g02": "-", "g03": "drawer", "g04": "drawer",
    "g05": "drawer", "g06": "-", "g07": "-", "g08": "stove", "g09": "rack", "g10": "stove", "g11": "front of stove",
    "g12": "stove", "g13": "rack", "g14": "bowl", "g15": "plate", "g16": "cabinet top", "g17": "front of stove",
    "g18": "-", "g19": "cabinet top", "g20": "drawer", "g21": "drawer", "g22": "drawer", "g23": "front of stove",
    "g24": "front of stove", "g25": "front of stove", "g26": "plate", "g27": "rack", "g28": "-", "g29": "bowl",
    "g30": "-", "g31": "plate",
}  # fmt: skip


def verb(s: str) -> str:
    for v in ("open", "close", "put", "push", "turn on", "turn off", "pick up"):
        if s.startswith(v):
            return v
    raise ValueError(s)


# ----------------------------------------------------------------------------------------------- data


class Data:
    def __init__(self, out: Path):
        raw = out / "_raw"
        R = np.load(raw / "recorded.npz")  # noqa: N806
        self.sents = json.loads((raw / "sentences.json").read_text())
        key = lambda t: (t[0] == "g", int(t[1:]))  # noqa: E731
        self.tasks = sorted(self.sents, key=key)
        self.instr = [self.sents[t]["instruction"] for t in self.tasks]
        self.is_train = np.array([t[0] == "G" for t in self.tasks])
        self.train_idx = np.nonzero(self.is_train)[0]
        self.cand_idx = np.nonzero(~self.is_train)[0]
        ti = {t: i for i, t in enumerate(self.tasks)}
        self.ti = ti
        # recorded labels
        self.ep_task = R["task"]
        self.ep_sent = np.array([ti[t] for t in R["task"]])
        self.ep_init = R["init"]
        self.outcome = R["outcome"]
        self.exec = [set(f"G{x}" for x in e.split(";")) if e else set() for e in R["executed_task"]]
        self.success = R["success"]
        self.grasp, self.release = R["grasp_call"], R["release_call"]
        # anchor for 'grasp' alignment: grasp call, else first contact call (drawer / push / knob tasks), as T028
        with open("/outputs/VLA-shortcut-exps/rich_acts/manifest.csv", newline="") as f:
            contact = {r["episode"]: int(r["contact_call"]) if r["contact_call"] else -1
                       for r in csv.DictReader(f) if r["set"] == "goal"}  # fmt: skip
        self.anchor = np.array([g if g >= 0 else contact[e] for g, e in zip(self.grasp, R["episode"], strict=True)])
        self.anchor_is_grasp = self.grasp >= 0
        self.instr_t = R["instr"]  # (410, 30, 18, D) f16
        self.ntok = R["ntok"]
        self.tok0 = R["tok0"]
        n = len(self.tasks)
        # call-0 arrays (scene=init, sentence, layer, D)
        self.rep: dict[str, np.ndarray] = {}
        self.rep_layers: dict[str, list[str]] = {}
        rec = np.zeros((10, n, 18, R["instr"].shape[-1]), np.float32)
        recs = np.zeros_like(rec)
        for e in range(len(self.ep_task)):
            rec[self.ep_init[e], self.ep_sent[e]] = R["instr"][e, 0].astype(np.float32)
            recs[self.ep_init[e], self.ep_sent[e]] = R["instrstate0"][e]
        self.rep["rec"], self.rep_layers["rec"] = rec, LAYERS[1:]
        self.rep["rec_state"], self.rep_layers["rec_state"] = recs, LAYERS[1:]
        T = np.load(raw / "textonly.npz")  # noqa: N806
        assert list(T["tasks"]) == self.tasks
        self.rep["text"] = T["common_seg"][None, :, :, 3]
        self.rep["text_own"] = T["own_seg"][None, :, :, 3]
        self.rep_layers["text"] = self.rep_layers["text_own"] = LAYERS
        self.text_tok = T["common_tok"]
        self.text_lseg = T["common_lang_seg"]
        self.text_sec = float(T["sec"])
        fx = sorted(raw.glob("fixedscene_*.npz"))
        self.fixed_scenes = []
        segs, toks, lsegs = [], [], []
        self.fixed_sec = 0.0
        for f in fx:
            z = np.load(f)
            assert list(z["tasks"]) == self.tasks
            segs.append(z["seg"][:, :, 3])
            toks.append(z["tok"])
            lsegs.append(z["lang_seg"])
            self.fixed_scenes.append(str(z["scene"]))
            self.fixed_tok_layers = [LAYERS[i] for i in z["tok_layers"]]
            self.fixed_sec += float(z["sec"])
        self.rep["fixed"], self.rep_layers["fixed"] = np.stack(segs), LAYERS
        self.fixed_tok = toks  # list over scenes of (41, 8, N, D)
        self.fixed_lseg = lsegs
        I = np.load(raw / "imgdist.npz")  # noqa: N806
        assert list(I["tasks"]) == self.tasks
        self.imgdist = I["D"]
        # per-candidate outcome counts
        self.n_new = np.zeros(n, int)
        self.n_trained = np.zeros(n, int)
        self.n_fail = np.zeros(n, int)
        self.fb_counts: list[Counter] = [Counter() for _ in range(n)]
        self.fb_any_counts: list[Counter] = [Counter() for _ in range(n)]
        for e in range(len(self.ep_task)):
            i, o = self.ep_sent[e], self.outcome[e]
            if self.is_train[i]:
                continue
            self.n_new[i] += o in NEW
            self.n_trained[i] += o in TRAINED
            self.n_fail[i] += o in FAIL
            if o in TRAINED:
                self.fb_counts[i].update(self.exec[e])
            if self.exec[e]:
                self.fb_any_counts[i].update(self.exec[e])
        self.train_succ = np.zeros(n, int)
        for e in range(len(self.ep_task)):
            if self.is_train[self.ep_sent[e]]:
                self.train_succ[self.ep_sent[e]] += self.success[e]
        with open(COMP / "9_composition_traits/roles.csv", newline="") as f:
            self.roles = {r["cand"]: r for r in csv.DictReader(f)}

    def majority(self, i: int, any_exec: bool = False) -> set[str]:
        c = (self.fb_any_counts if any_exec else self.fb_counts)[i]
        if not c:
            return set()
        m = max(c.values())
        return {k for k, v in c.items() if v == m}

    def outcome_major(self, i: int) -> str:
        if self.is_train[i]:
            return "train"
        v = {"new": self.n_new[i], "trained": self.n_trained[i], "nothing": self.n_fail[i]}
        return max(v, key=lambda k: v[k])

    def layer_array(self, rep: str, layer: str) -> np.ndarray:
        """(scenes, 41, D) at layer label."""
        return self.rep[rep][:, :, self.rep_layers[rep].index(layer)]


# ----------------------------------------------------------------------------------------------- distances


def cos_dist(X: np.ndarray, center: bool = True) -> np.ndarray:  # noqa: N803
    """X (n, D) → (n, n) cosine distance; center = subtract the mean over the n rows first."""
    X = X.astype(np.float64)  # noqa: N806
    if center:
        X = X - X.mean(0, keepdims=True)  # noqa: N806
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)  # noqa: N806
    D = 1 - Xn @ Xn.T  # noqa: N806
    np.fill_diagonal(D, 0)
    return np.clip(D, 0, 2)


def dist_rep(d: Data, rep: str, layer: str, center: bool = True, per_scene: bool = False) -> np.ndarray:
    X = d.layer_array(rep, layer)  # noqa: N806
    Ds = np.stack([cos_dist(x, center) for x in X])  # noqa: N806
    return Ds if per_scene else Ds.mean(0)


def jaccard_dist(d: Data) -> np.ndarray:
    W = [set(w for w in s.split() if w not in STOP) for s in d.instr]  # noqa: N806
    n = len(W)
    D = np.zeros((n, n))  # noqa: N806
    for i in range(n):
        for j in range(n):
            D[i, j] = 1 - len(W[i] & W[j]) / len(W[i] | W[j])
    return D


def upper(D: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:  # noqa: N803
    if idx is not None:
        D = D[np.ix_(idx, idx)]  # noqa: N806
    return D[np.triu_indices(len(D), 1)]


# ----------------------------------------------------------------------------------------------- prediction


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def predict(d: Data, D: np.ndarray, D_scene: np.ndarray | None = None) -> dict[str, Any]:  # noqa: N803
    """D: (41, 41) distance. Nearest training sentence vs fallback; distance vs new-goal success; obj vs dst."""
    tr = d.train_idx
    names = np.array(d.tasks)
    near = {i: names[tr[np.argmin(D[i, tr])]] for i in d.cand_idx}
    dmin = np.array([D[i, tr].min() for i in d.cand_idx])
    # (a) majority fallback task (episodes that executed a training task: trained / partial)
    fb = [i for i in d.cand_idx if d.majority(i)]
    hit = np.array([near[i] in d.majority(i) for i in fb])
    # per-episode: episode executed set contains the sentence's nearest training task
    eps = [e for e in range(len(d.ep_task)) if not d.is_train[d.ep_sent[e]] and d.outcome[e] in TRAINED]
    ep_hit = np.array([near[d.ep_sent[e]] in d.exec[e] for e in eps])
    # permutation: shuffle the nearest-task labels across the fallback candidates
    nl = np.array([near[i] for i in fb])
    maj = [d.majority(i) for i in fb]
    pos = {i: k for k, i in enumerate(fb)}
    ep_c = np.array([pos[d.ep_sent[e]] for e in eps])
    null_m, null_e = np.zeros(N_PERM), np.zeros(N_PERM)
    for p in range(N_PERM):
        perm = nl[RNG.permutation(len(nl))]
        null_m[p] = np.mean([perm[k] in maj[k] for k in range(len(fb))])
        null_e[p] = np.mean([perm[ep_c[k]] in d.exec[eps[k]] for k in range(len(eps))])
    res: dict[str, Any] = {
        "n_fb_cands": len(fb), "major_match": float(hit.mean()), "major_k": int(hit.sum()),
        "major_ci": wilson(int(hit.sum()), len(fb)), "major_null": float(null_m.mean()),
        "major_p": float((1 + (null_m >= hit.mean()).sum()) / (N_PERM + 1)),
        "n_fb_eps": len(eps), "ep_match": float(ep_hit.mean()), "ep_null": float(null_e.mean()),
        "ep_p": float((1 + (null_e >= ep_hit.mean()).sum()) / (N_PERM + 1)),
        "uniform_chance_ep": float(np.mean([len(d.exec[e]) / 10 for e in eps])),
        "nearest": {d.tasks[i]: str(near[i]) for i in d.cand_idx},
        "hits": {d.tasks[i]: bool(h) for i, h in zip(fb, hit, strict=True)},
    }  # fmt: skip
    # per-episode with the episode's own scene (rec only): nearest at that init
    if D_scene is not None:
        eh = []
        for e in eps:
            s, i = d.ep_init[e], d.ep_sent[e]
            eh.append(names[tr[np.argmin(D_scene[s][i, tr])]] in d.exec[e])
        res["ep_match_own_scene"] = float(np.mean(eh))
    # (b) Spearman: distance to the nearest training sentence vs new-goal successes (/10)
    y = d.n_new[d.cand_idx]
    rho = spearmanr(dmin, y).statistic
    boots = []
    for _ in range(N_BOOT):
        b = RNG.integers(0, len(y), len(y))
        if len(set(y[b])) > 1 and len(set(dmin[b])) > 1:
            boots.append(spearmanr(dmin[b], y[b]).statistic)
    null = np.array([spearmanr(dmin, RNG.permutation(y)).statistic for _ in range(2000)])
    res.update(rho=float(rho), rho_ci=(float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
               rho_p=float((1 + (np.abs(null) >= abs(rho)).sum()) / (len(null) + 1)))  # fmt: skip
    # (c) object source vs destination source
    od = objdst(d, D)
    res.update(od)
    return res


def src(s: str) -> set[str]:
    return {f"G{x}" for x in s.split(";") if x}


def objdst(d: Data, D: np.ndarray) -> dict[str, Any]:  # noqa: N803
    rows = []
    for i in d.cand_idx:
        r = d.roles[d.tasks[i]]
        o, t = src(r["object_source"]), src(r["destination_source"])
        if not o or not t or o & t:
            continue
        do = min(D[i, d.ti[x]] for x in o)
        dd = min(D[i, d.ti[x]] for x in t)
        c = d.fb_any_counts[i]
        no, nd = sum(c[x] for x in o), sum(c[x] for x in t)
        rows.append((d.tasks[i], do, dd, no, nd, d.n_new[i]))
    if not rows:
        return {}
    closer_obj = np.array([r[1] < r[2] for r in rows])
    with_fb = [k for k, r in enumerate(rows) if r[3] + r[4] > 0 and r[3] != r[4]]
    fb_obj = np.array([rows[k][3] > rows[k][4] for k in with_fb])
    agree = np.array([closer_obj[k] == fb_obj[j] for j, k in enumerate(with_fb)])
    diff = np.array([r[2] - r[1] for r in rows])  # > 0: closer to the object source
    pref = np.array([(r[3] - r[4]) / (r[3] + r[4]) if r[3] + r[4] else np.nan for r in rows])
    ok = ~np.isnan(pref)
    rho = spearmanr(diff[ok], pref[ok]).statistic if ok.sum() > 3 else float("nan")
    # chance agreement: shuffle which side the map calls closer across the candidates with a fallback side
    co = closer_obj[with_fb]
    null = np.array([(RNG.permutation(co) == fb_obj).sum() for _ in range(N_PERM)])
    agree_p = float((1 + (null >= agree.sum()).sum()) / (N_PERM + 1)) if len(agree) else float("nan")
    return {
        "od_n": len(rows), "od_closer_obj": int(closer_obj.sum()), "od_n_fb": len(with_fb),
        "od_fb_obj": int(fb_obj.sum()), "od_agree": int(agree.sum()),
        "od_agree_frac": float(agree.mean()) if len(agree) else float("nan"), "od_rho": float(rho),
        "od_agree_null": float(null.mean()) if len(agree) else float("nan"), "od_agree_p": agree_p,
        "od_rows": [(r[0], round(float(r[1]), 4), round(float(r[2]), 4), int(r[3]), int(r[4]), int(r[5])) for r in rows],
    }  # fmt: skip


def familiarity(d: Data, rep: str, layer: str) -> dict[str, float]:
    """Is there a direction that separates the 10 training sentences from the 31 candidates? Each sentence is held
    out, the direction mean(train) − mean(cand) is taken from the other 40 (scene-averaged, centred, unit vectors),
    and the held-out sentence is projected on it. AUC over the 41 projections; permutation p over train/cand labels.
    Also: mean distance to the nearest other sentence for training vs candidate sentences."""
    X = d.layer_array(rep, layer)  # noqa: N806
    X = X - X.mean(1, keepdims=True)  # noqa: N806
    X = X / np.linalg.norm(X, axis=-1, keepdims=True)  # noqa: N806
    M = X.mean(0)  # noqa: N806
    n = len(M)

    def auc(lab: np.ndarray) -> float:
        sc = np.zeros(n)
        for i in range(n):
            m = np.ones(n, bool)
            m[i] = False
            sc[i] = M[i] @ (M[m & lab].mean(0) - M[m & ~lab].mean(0))
        pos, neg = sc[lab], sc[~lab]
        return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())

    a = auc(d.is_train)
    null = np.array([auc(RNG.permutation(d.is_train)) for _ in range(500)])
    D = dist_rep(d, rep, layer).copy()  # noqa: N806
    np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    return {"auc": round(a, 3), "auc_p": round(float((1 + (null >= a).sum()) / 501), 4),
            "nn_dist_train": round(float(nn[d.is_train].mean()), 4), "nn_dist_cand": round(float(nn[~d.is_train].mean()), 4)}  # fmt: skip  # noqa: E501


# ----------------------------------------------------------------------------------------------- figures


def colors_for(values: list[str]) -> tuple[list, dict]:
    cats = sorted(set(values), key=lambda v: (v in ("-", ""), v))
    cmap = plt.get_cmap("tab10" if len(cats) <= 10 else "tab20")
    m = {c: cmap(k % cmap.N) for k, c in enumerate(cats)}
    if "-" in m:
        m["-"] = (0.6, 0.6, 0.6, 1)
    return [m[v] for v in values], m


def attr_table(d: Data) -> dict[str, list[str]]:
    fbm = []
    for i in range(len(d.tasks)):
        if d.is_train[i]:
            fbm.append("train")
        else:
            m = d.majority(i)
            fbm.append("/".join(sorted(m, key=lambda x: int(x[1:]))) if m else "-")
    return {
        "set": ["train" if t else "cand" for t in d.is_train],
        "object": [OBJ[t] for t in d.tasks],
        "destination": [DST[t] for t in d.tasks],
        "outcome": [d.outcome_major(i) for i in range(len(d.tasks))],
        "fallback": fbm,
    }


def fig_map(d: Data, rep: str, layer: str, out: Path) -> None:
    D = dist_rep(d, rep, layer)  # noqa: N806
    Z = linkage(squareform(D, checks=False), "average")  # noqa: N806
    fig = plt.figure(figsize=(13, 10))
    ax_d = fig.add_axes((0.02, 0.1, 0.16, 0.8))
    labels = [f"{t}{'*' if t in SPECIAL else ''} {d.instr[i][:38]}" for i, t in enumerate(d.tasks)]
    dn = dendrogram(Z, orientation="left", no_labels=True, ax=ax_d, color_threshold=0, above_threshold_color="k")
    ax_d.invert_yaxis()
    ax_d.axis("off")
    order = dn["leaves"]
    ax = fig.add_axes((0.19, 0.1, 0.5, 0.8))
    im = ax.imshow(D[np.ix_(order, order)], cmap="viridis", aspect="auto")
    ax.set_yticks(range(len(order)))
    ax.yaxis.tick_right()
    ax.set_yticklabels([labels[k] for k in order], fontsize=6)
    for k, lab in zip(order, ax.get_yticklabels(), strict=True):
        lab.set_color("crimson" if d.is_train[k] else "k")
        lab.set_fontweight("bold" if d.is_train[k] else "normal")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([d.tasks[k] for k in order], rotation=90, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.35, label="centered cosine distance")
    ax.set_title(f"{rep} · layer {layer}: 41 sentences (red = training), average-linkage order")
    fig.savefig(out / f"map_{rep}_L{layer}.png", dpi=110)
    plt.close(fig)


def fig_pca(d: Data, rep: str, layers: list[str], out: Path) -> None:
    attrs = attr_table(d)
    keys = list(attrs)
    fig, axes = plt.subplots(len(layers), len(keys), figsize=(4 * len(keys), 3.6 * len(layers)))
    for r, layer in enumerate(layers):
        X = d.layer_array(rep, layer)  # noqa: N806
        S = X.shape[0]  # noqa: N806
        Xc = (X - X.mean(1, keepdims=True)).reshape(-1, X.shape[-1])  # noqa: N806  (scene-wise centering)
        Xc = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)  # noqa: N806
        P = PCA(2).fit(Xc)  # noqa: N806
        Y = P.transform(Xc)  # noqa: N806
        for c, k in enumerate(keys):
            ax = axes[r, c]
            vals = attrs[k] * S
            col, cmap = colors_for(attrs[k])
            mk = ["*" if t else "o" for t in d.is_train] * S
            for m_ in ("o", "*"):
                sel = [j for j, x in enumerate(mk) if x == m_]
                ax.scatter(Y[sel, 0], Y[sel, 1], c=[col[j % len(d.tasks)] for j in sel], s=40 if m_ == "*" else 10,
                           marker=m_, edgecolors="k" if m_ == "*" else "none", linewidths=0.4, alpha=0.8)  # fmt: skip
            if r == 0:
                ax.set_title(k)
            if c == 0:
                ev = P.explained_variance_ratio_
                ax.set_ylabel(f"L{layer}  PC2 ({ev[1]:.0%})\nPC1 {ev[0]:.0%}")
            if r == len(layers) - 1 or r == 0:
                handles = [plt.Line2D([], [], ls="", marker="o", color=v, label=kk) for kk, v in cmap.items()]
                if r == len(layers) - 1:
                    ax.legend(handles=handles, fontsize=5, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
            ax.set_xticks([])
            ax.set_yticks([])
            del vals
    fig.suptitle(f"PCA of call-0 instruction vectors ({rep}; {S} scenes × 41 sentences; ★ = training sentence)")
    fig.tight_layout()
    fig.savefig(out / f"pca_{rep}.png", dpi=100)
    plt.close(fig)


def fig_tsne(d: Data, rep: str, layer: str, out: Path) -> None:
    X = d.layer_array(rep, layer)  # noqa: N806
    S = X.shape[0]  # noqa: N806
    Xc = (X - X.mean(1, keepdims=True)).reshape(-1, X.shape[-1])  # noqa: N806
    Xc = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)  # noqa: N806
    Xp = PCA(50).fit_transform(Xc)  # noqa: N806
    col, cmap = colors_for(OBJ_list(d))
    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    for r, perp in enumerate((5, 15, 40)):
        for c, seed in enumerate((0, 1, 2)):
            Y = TSNE(2, perplexity=perp, random_state=seed, init="pca", metric="cosine").fit_transform(Xp)  # noqa: N806
            ax = axes[r, c]
            for j in range(len(Y)):
                i = j % len(d.tasks)
                ax.scatter(Y[j, 0], Y[j, 1], color=col[i], s=36 if d.is_train[i] else 9,
                           marker="*" if d.is_train[i] else "o", edgecolors="k" if d.is_train[i] else "none",
                           linewidths=0.4)  # fmt: skip
            ax.set_title(f"perplexity {perp}, seed {seed}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    handles = [plt.Line2D([], [], ls="", marker="o", color=v, label=k) for k, v in cmap.items()]
    fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=8)
    fig.suptitle(f"t-SNE of {S}×41 call-0 instruction vectors, {rep} layer {layer}, colour = object word (★ training)\n"
                 "shape changes with perplexity/seed: do not read distances off this picture")  # fmt: skip
    fig.savefig(out / f"tsne_{rep}_L{layer}.png", dpi=100)
    plt.close(fig)


def OBJ_list(d: Data) -> list[str]:  # noqa: N802
    return [OBJ[t] for t in d.tasks]


# ----------------------------------------------------------------------------------------------- word level


def token_vectors(d: Data, rep: str, scene: int, layer_slot: int) -> list[np.ndarray]:
    """Instruction tokens per sentence at one scene: list of (n_i, D)."""
    if rep == "rec":
        out = []
        for i in range(len(d.tasks)):
            e = np.nonzero((d.ep_sent == i) & (d.ep_init == scene))[0][0]
            out.append(d.tok0[e, layer_slot, : d.ntok[e]].astype(np.float64))
        return out
    if rep == "fixed":
        T, ls = d.fixed_tok[scene], d.fixed_lseg[scene]  # noqa: N806
    else:
        T, ls = d.text_tok, d.text_lseg  # noqa: N806
    return [T[i, layer_slot][ls[i] == 3].astype(np.float64) for i in range(len(d.tasks))]


def word_level(d: Data, rep: str) -> dict[str, Any]:
    """Per layer: (1) share of the sentence's offset from the map centre carried by each token role;
    (2) RSA of role-only distance matrices with the full one; (3) same word across sentences."""
    if rep == "rec":
        slots = list(range(len(TOK_LAYERS)))
        labels = [str(x) for x in TOK_LAYERS]
        scenes = range(10)
    else:
        slots = list(range(len(d.fixed_tok_layers)))
        labels = d.fixed_tok_layers
        scenes = range(len(d.fixed_tok)) if rep == "fixed" else range(1)
    roles = [np.array(d.sents[t]["roles"]) for t in d.tasks]
    heads = [np.array(d.sents[t]["heads"]) for t in d.tasks]
    res: dict[str, Any] = {"layers": labels, "share": {}, "count_share": {}, "rsa": {}, "word": {}}
    cnt = Counter()
    for r in roles:
        for k, v in Counter(r).items():
            cnt[k] += v / len(r)
    res["count_share"] = {k: cnt[k] / len(roles) for k in "vodx"}
    for li, slot in zip(labels, slots, strict=True):
        share = {k: [] for k in "vodx"}
        rsa = {k: [] for k in "vodx"}
        within, between, same_role, diff_role = [], [], [], []
        per_word: dict[str, list[float]] = {}
        for s in scenes:
            toks = token_vectors(d, rep, s, slot)
            means = np.stack([t.mean(0) for t in toks])
            mu = means.mean(0)
            for i, t in enumerate(toks):
                v = means[i] - mu
                c = ((t - mu) / len(t)) @ v / (v @ v)
                for k in "vodx":
                    share[k].append(c[roles[i] == k].sum())
            full = cos_dist(means)
            for k in "vodx":
                has = [i for i in range(len(toks)) if (roles[i] == k).any()]
                rm = np.stack([toks[i][roles[i] == k].mean(0) for i in has])
                rsa[k].append(spearmanr(upper(cos_dist(rm)), upper(full, np.array(has))).statistic)
            # same head word in different sentences (tokens centered by the mean over all instruction tokens)
            allt = np.concatenate(toks)
            g = allt.mean(0)
            occ = [(h, i, roles[i][k], (toks[i][k] - g)) for i in range(len(toks)) for k, h in enumerate(heads[i]) if h]
            V = np.stack([o[3] for o in occ])  # noqa: N806
            V = V / np.linalg.norm(V, axis=1, keepdims=True)  # noqa: N806
            C = 1 - V @ V.T  # noqa: N806
            for a in range(len(occ)):
                for b in range(a + 1, len(occ)):
                    if occ[a][1] == occ[b][1]:
                        continue
                    if occ[a][0] == occ[b][0]:
                        within.append(C[a, b])
                        per_word.setdefault(occ[a][0], []).append(C[a, b])
                        (same_role if occ[a][2] == occ[b][2] else diff_role).append(C[a, b])
                    else:
                        between.append(C[a, b])
        res["share"][li] = {k: float(np.mean(v)) for k, v in share.items()}
        res["rsa"][li] = {k: float(np.mean(v)) for k, v in rsa.items()}
        res["word"][li] = {
            "within": float(np.mean(within)), "between": float(np.mean(between)),
            "ratio": float(np.mean(within) / np.mean(between)),
            "same_role": float(np.mean(same_role)), "diff_role": float(np.mean(diff_role)),
            "per_word": {k: float(np.mean(v)) for k, v in sorted(per_word.items())},
        }  # fmt: skip
    return res


# ----------------------------------------------------------------------------------------------- time


def time_analysis(d: Data, layers: list[int]) -> dict[str, Any]:
    """Instruction vector over calls vs each training sentence's own trajectory (call-wise / grasp- / release-aligned).
    margin = mean distance to the other training tasks − distance to the executed one (> 0: closer to executed)."""
    C = d.instr_t.shape[1]  # noqa: N806
    res: dict[str, Any] = {}
    tr_eps = {t: [e for e in range(len(d.ep_task)) if d.ep_task[e] == t and d.success[e]] for t in d.tasks[:10]}
    groups = {
        "fallback": [e for e in range(len(d.ep_task)) if not d.is_train[d.ep_sent[e]] and d.outcome[e] in TRAINED],
        "new": [e for e in range(len(d.ep_task)) if not d.is_train[d.ep_sent[e]] and d.outcome[e] in NEW],
        "train": [e for e in range(len(d.ep_task)) if d.is_train[d.ep_sent[e]] and d.success[e]],
    }
    W = 12  # noqa: N806
    rel = np.arange(-W, W + 1)
    for L in layers:
        X = d.instr_t[:, :, L].astype(np.float32)  # noqa: N806  (410, C, D)
        X = X - X.mean(0, keepdims=True)  # noqa: N806  centre per call over all 410 episodes
        Xn = X / np.linalg.norm(X, axis=-1, keepdims=True)  # noqa: N806
        out_L: dict[str, Any] = {}
        for align in ("call", "grasp", "release"):
            ev = {"grasp": d.anchor, "release": d.release}.get(align)

            def idx(e: int, ev: np.ndarray | None = ev) -> np.ndarray | None:
                if ev is None:
                    return np.arange(C)
                if ev[e] < 0:
                    return None
                return ev[e] + rel

            # training references (leave-one-out for training episodes)
            def ref(t: str, excl: int = -1, idx: Any = idx) -> np.ndarray:
                acc, n = None, None
                for e in tr_eps[t]:
                    if e == excl:
                        continue
                    ii = idx(e)
                    if ii is None:
                        continue
                    ok = (ii >= 0) & (ii < C)
                    v = np.zeros((len(ii), X.shape[-1]))
                    v[ok] = Xn[e, ii[ok]]
                    acc = v if acc is None else acc + v
                    n = ok.astype(float) if n is None else n + ok
                if acc is None:
                    return None
                return acc / np.maximum(n, 1)[:, None]

            refs = {t: r for t in tr_eps if (r := ref(t)) is not None}  # grasp/release: tasks with that event
            avail = [t for t in d.tasks[:10] if t in refs]
            refn = {t: r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12) for t, r in refs.items()}
            out_a: dict[str, Any] = {}
            for gname, eps in groups.items():
                M, H, Rk = [], [], []  # noqa: N806
                for e in eps:
                    ii = idx(e)
                    if ii is None:
                        continue
                    ok = (ii >= 0) & (ii < C)
                    x = np.full((len(ii), X.shape[-1]), np.nan)
                    x[ok] = Xn[e, ii[ok]]
                    if gname == "train":
                        own = d.ep_task[e]
                        rr = dict(refn)
                        r_ = ref(own, excl=e)
                        if r_ is None or own not in rr:
                            continue
                        rr[own] = r_ / np.maximum(np.linalg.norm(r_, axis=1, keepdims=True), 1e-12)
                        target = {own}
                    elif gname == "fallback":
                        rr, target = refn, d.exec[e]
                    else:  # new successes: object source as the 'target' reference
                        rr = refn
                        target = src(d.roles[d.ep_task[e]]["object_source"])
                        if not target:
                            continue
                    tmask = np.array([t in target for t in avail])
                    if not tmask.any():
                        continue
                    dist = np.stack([1 - (x * rr[t]).sum(-1) for t in avail], 1)  # (time, tasks with a reference)
                    m = dist[:, ~tmask].mean(1) - dist[:, tmask].min(1)
                    hit = np.isin(np.argmin(dist, 1), np.nonzero(tmask)[0]).astype(float)
                    hit[~ok] = np.nan
                    m[~ok] = np.nan
                    rank = (dist < dist[:, tmask].min(1, keepdims=True)).sum(1).astype(float) + 1
                    rank[~ok] = np.nan
                    M.append(m)
                    H.append(hit)
                    Rk.append(rank)
                M, H, Rk = np.array(M), np.array(H), np.array(Rk)  # noqa: N806
                out_a[gname] = {"n": len(M), "ref_tasks": avail, "margin": np.nanmean(M, 0).tolist(), "hit": np.nanmean(H, 0).tolist(),
                                "margin_se": (np.nanstd(M, 0) / np.sqrt(np.maximum((~np.isnan(M)).sum(0), 1))).tolist(),
                                "rank": np.nanmean(Rk, 0).tolist(), "_M": M}  # fmt: skip
            out_L[align] = out_a
        # pre vs post grasp (fallback): calls g-3..g-1 vs g+2..g+6
        M = out_L["grasp"]["fallback"]["_M"]  # noqa: N806
        pre = np.nanmean(M[:, W - 3 : W], 1)
        post = np.nanmean(M[:, W + 2 : W + 7], 1)
        ok = ~np.isnan(pre) & ~np.isnan(post)
        out_L["pre_post"] = {"n": int(ok.sum()), "pre": float(pre[ok].mean()), "post": float(post[ok].mean()),
                             "p_wilcoxon": float(wilcoxon(post[ok], pre[ok]).pvalue)}  # fmt: skip
        M0 = out_L["call"]["fallback"]["_M"]  # noqa: N806
        H0 = np.array(out_L["call"]["fallback"]["hit"])  # noqa: N806
        out_L["call0_vs_late"] = {"call0": float(np.nanmean(M0[:, 0])), "calls_20_29": float(np.nanmean(M0[:, 20:])),
                                  "p_wilcoxon": float(wilcoxon(np.nanmean(M0[:, 20:], 1), M0[:, 0]).pvalue),
                                  "hit_call0": float(H0[0]), "hit_calls_20_29": float(np.mean(H0[20:]))}  # fmt: skip
        pre_h = np.array(out_L["grasp"]["fallback"]["hit"])
        out_L["pre_post"].update(hit_pre=float(np.mean(pre_h[W - 3 : W])), hit_post=float(np.mean(pre_h[W + 2 : W + 7])))
        for a in ("call", "grasp", "release"):
            for g in out_L[a]:
                out_L[a][g].pop("_M")
        res[str(L)] = out_L
    res["rel"] = rel.tolist()
    return res


# ----------------------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(COMP / "13_instr_embedding"))
    ap.add_argument("--skip-figs", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    fig_d, tab_d = out / "figures", out / "tables"
    fig_d.mkdir(parents=True, exist_ok=True)
    tab_d.mkdir(parents=True, exist_ok=True)
    d = Data(out)
    num: dict[str, Any] = {"tasks": d.tasks, "fixed_scenes": d.fixed_scenes, "sec_text": d.text_sec,
                           "sec_fixed": d.fixed_sec}  # fmt: skip

    # --- sentence table
    with open(tab_d / "sentences.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "instruction", "set", "object", "destination", "verb", "special_start", "n_new",
                    "n_trained", "n_nothing", "fallback_majority", "fallback_counts", "train_success",
                    "object_source", "destination_source"])  # fmt: skip
        for i, t in enumerate(d.tasks):
            r = d.roles.get(t, {})
            w.writerow([t, d.instr[i], "train" if d.is_train[i] else "cand", OBJ[t], DST[t], verb(d.instr[i]),
                        SPECIAL.get(t, ""), d.n_new[i] if not d.is_train[i] else "", d.n_trained[i] or "",
                        d.n_fail[i] or "", "/".join(sorted(d.majority(i))),
                        " ".join(f"{k}:{v}" for k, v in sorted(d.fb_counts[i].items())),
                        d.train_succ[i] if d.is_train[i] else "", r.get("object_source", ""),
                        r.get("destination_source", "")])  # fmt: skip

    # --- scene confound of the recorded map
    img = d.imgdist.mean(0)
    same_scene = (d.imgdist == 0).mean(0)
    conf = {}
    for layer in ("0", "8", "17"):
        conf[layer] = {
            "rho_rec_vs_image": float(spearmanr(upper(dist_rep(d, "rec", layer)), upper(img)).statistic),
            "rho_fixed_vs_image": float(spearmanr(upper(dist_rep(d, "fixed", layer)), upper(img)).statistic),
        }
    num["scene_confound"] = {"pairs_identical_scene_frac": float(upper(same_scene).mean()),
                             "image_dist_mean": float(upper(img).mean()), "rsa": conf}  # fmt: skip

    # --- RSA: what organizes the map (per rep, per layer)
    n = len(d.tasks)
    model = {
        "same_object": np.array([[OBJ[a] == OBJ[b] for b in d.tasks] for a in d.tasks], float),
        "same_destination": np.array([[DST[a] == DST[b] and DST[a] != "-" for b in d.tasks] for a in d.tasks], float),
        "same_verb": np.array([[verb(x) == verb(y) for y in d.instr] for x in d.instr], float),
        "word_overlap(1-Jaccard)": jaccard_dist(d),
    }
    rsa_rows = []
    reps = ["rec", "fixed", "text", "text_own", "rec_state"]
    Dcache: dict[tuple[str, str], np.ndarray] = {}
    for rep in reps:
        for layer in d.rep_layers[rep]:
            D = dist_rep(d, rep, layer)  # noqa: N806
            Dcache[rep, layer] = D
            row = {"rep": rep, "layer": layer}
            for k, M in model.items():  # noqa: N806
                s = spearmanr(upper(D), upper(M)).statistic
                row[k] = round(float(-s if k.startswith("same") else s), 4)  # >0: similar pairs are closer
            rsa_rows.append(row)
    write_csv(tab_d / "rsa_model_matrices.csv", rsa_rows)

    # --- training vs candidate sentences: leave-one-sentence-out projection on (mean train − mean cand), AUC
    fam_rows = []
    for rep in ("fixed", "text", "rec"):
        for layer in d.rep_layers[rep]:
            fam_rows.append({"rep": rep, "layer": layer, **familiarity(d, rep, layer)})
    write_csv(tab_d / "train_vs_cand.csv", fam_rows)
    num["train_vs_cand"] = fam_rows

    # --- clustering summary (k = 6 clusters; ARI with object / destination / verb labels)
    clu_rows = []
    for rep in ("rec", "fixed", "text"):
        for layer in d.rep_layers[rep]:
            Z = linkage(squareform(Dcache[rep, layer], checks=False), "average")  # noqa: N806
            lab = fcluster(Z, 6, "maxclust")
            clu_rows.append({"rep": rep, "layer": layer,
                             "ARI_object": round(adjusted_rand_score([OBJ[t] for t in d.tasks], lab), 3),
                             "ARI_destination": round(adjusted_rand_score([DST[t] for t in d.tasks], lab), 3),
                             "ARI_verb": round(adjusted_rand_score([verb(s) for s in d.instr], lab), 3),
                             "clusters": " | ".join(",".join(d.tasks[i] for i in range(n) if lab[i] == c)
                                                    for c in sorted(set(lab)))})  # fmt: skip
    write_csv(tab_d / "clusters_k6.csv", clu_rows)

    # --- distance matrices (41×41) for the selected layers
    for rep in ("rec", "fixed", "text"):
        for layer in SEL:
            if layer in d.rep_layers[rep]:
                np.savetxt(tab_d / f"dist_{rep}_L{layer}.csv", Dcache[rep, layer], delimiter=",", fmt="%.5f",
                           header=",".join(d.tasks), comments="")  # fmt: skip

    # --- text-only vs in-scene: correlation of the distance matrices per layer
    cmp_rows = []
    for layer in LAYERS:
        row = {"layer": layer}
        pairs = [("text", "fixed"), ("text", "rec"), ("fixed", "rec"), ("text", "text_own"), ("rec", "rec_state")]
        for x, y in pairs:
            if (x, layer) in Dcache and (y, layer) in Dcache:
                row[f"{x}~{y}"] = round(float(spearmanr(upper(Dcache[x, layer]), upper(Dcache[y, layer])).statistic), 4)
        # scene effect inside the fixed set: spread of one sentence across scenes vs distance between sentences
        X = d.layer_array("fixed", layer)  # noqa: N806
        Xc = X - X.mean(1, keepdims=True)  # noqa: N806
        Xc = Xc / np.linalg.norm(Xc, axis=-1, keepdims=True)  # noqa: N806
        mean_s = Xc.mean(0)
        within = float(np.mean([1 - (Xc[:, i] @ (mean_s[i] / np.linalg.norm(mean_s[i]))).mean() for i in range(n)]))
        row["fixed_scene_spread"] = round(within, 5)
        row["fixed_between_sent"] = round(float(upper(Dcache["fixed", layer]).mean()), 5)
        Ds = dist_rep(d, "fixed", layer, per_scene=True)  # noqa: N806
        row["fixed_scene_rank_consistency"] = round(float(np.mean([spearmanr(upper(Ds[a]), upper(Ds[b])).statistic
                                                               for a in range(len(Ds)) for b in range(a + 1, len(Ds))])), 4)  # fmt: skip  # noqa: E501
        if layer != "E":
            Dr = dist_rep(d, "rec", layer, per_scene=True)  # noqa: N806
            row["rec_init_rank_consistency"] = round(float(np.mean([spearmanr(upper(Dr[a]), upper(Dr[b])).statistic
                                                                 for a in range(10) for b in range(a + 1, 10)])), 4)  # fmt: skip  # noqa: E501
        cmp_rows.append(row)
    write_csv(tab_d / "text_vs_scene.csv", cmp_rows)

    # --- prediction per layer
    pred_rows = []
    pred_full: dict[str, Any] = {}
    jobs = [("jaccard", "-", jaccard_dist(d), None), ("image", "-", d.imgdist.mean(0), d.imgdist)]
    for rep in ("rec", "fixed", "text", "rec_state"):
        for layer in d.rep_layers[rep]:
            Ds = dist_rep(d, rep, layer, per_scene=True) if rep == "rec" else None  # noqa: N806
            jobs.append((rep, layer, Dcache[rep, layer], Ds))
    for rep in ("rec", "fixed"):
        for layer in ("0", "8", "17"):
            jobs.append((rep + "_rawcos", layer, dist_rep(d, rep, layer, center=False), None))
    jac_hits: dict[str, bool] = {}
    for rep, layer, D, Ds in jobs:  # noqa: N806
        r = predict(d, D, Ds)
        pred_full[f"{rep}/L{layer}"] = r
        if rep == "jaccard":
            jac_hits = r["hits"]
        # paired with word overlap: candidates this map gets right and Jaccard wrong (b) / the reverse (c); sign test
        b = sum(v and not jac_hits[k] for k, v in r["hits"].items())
        c = sum(jac_hits[k] and not v for k, v in r["hits"].items())
        r["vs_jaccard"] = (b, c, float(binomtest(b, b + c).pvalue) if b + c else 1.0)
        pred_rows.append({
            "rep": rep, "layer": layer, "n_cands_fallback": r["n_fb_cands"],
            "majority_match": f"{r['major_k']}/{r['n_fb_cands']}", "majority_match_frac": round(r["major_match"], 3),
            "majority_ci95": f"{r['major_ci'][0]:.2f}–{r['major_ci'][1]:.2f}", "majority_null": round(r["major_null"], 3),
            "majority_p": round(r["major_p"], 4), "n_fallback_eps": r["n_fb_eps"], "episode_match": round(r["ep_match"], 3),
            "episode_null": round(r["ep_null"], 3), "episode_p": round(r["ep_p"], 4),
            "episode_match_own_scene": round(r.get("ep_match_own_scene", float("nan")), 3),
            "better_than_jaccard": r["vs_jaccard"][0], "worse_than_jaccard": r["vs_jaccard"][1],
            "vs_jaccard_p": round(r["vs_jaccard"][2], 4),
            "spearman_dmin_vs_new": round(r["rho"], 3), "spearman_ci95": f"{r['rho_ci'][0]:.2f}–{r['rho_ci'][1]:.2f}",
            "spearman_p": round(r["rho_p"], 4), "objdst_n": r.get("od_n"), "closer_to_object_src": r.get("od_closer_obj"),
            "objdst_with_fallback": r.get("od_n_fb"), "fallback_to_object_src": r.get("od_fb_obj"),
            "side_agree": r.get("od_agree"), "side_agree_null": round(r.get("od_agree_null", float("nan")), 2),
            "side_agree_p": round(r.get("od_agree_p", float("nan")), 4), "side_rho": round(r.get("od_rho", float("nan")), 3),
        })  # fmt: skip
    write_csv(tab_d / "prediction_by_layer.csv", pred_rows)
    num["prediction"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("od_rows",)} for k, v in pred_full.items()}
    od_rows = []
    for key in ("jaccard/L-", "fixed/L8", "fixed/L14", "text/L8", "rec/L8"):
        for t, do, dd, no, nd, nn in pred_full[key]["od_rows"]:
            od_rows.append({"map": key, "cand": t, "instruction": d.instr[d.ti[t]], "d_object_src": do,
                            "d_destination_src": dd, "closer": "object" if do < dd else "destination",
                            "fallback_eps_to_object_src": no, "fallback_eps_to_destination_src": nd, "n_new": nn})  # fmt: skip
    write_csv(tab_d / "object_vs_destination.csv", od_rows)
    # per-candidate table at a few layers
    cand_rows = []
    for i in d.cand_idx:
        t = d.tasks[i]
        row = {"cand": t, "instruction": d.instr[i], "n_new": d.n_new[i], "n_trained": d.n_trained[i],
               "n_nothing": d.n_fail[i], "fallback_majority": "/".join(sorted(d.majority(i))),
               "object_source": d.roles[t]["object_source"], "destination_source": d.roles[t]["destination_source"],
               "special": SPECIAL.get(t, "")}  # fmt: skip
        for key in ("jaccard/L-", "image/L-", "text/LE", "rec/L0", "rec/L8", "rec/L17", "fixed/L8", "fixed/L17", "text/L17"):
            row[f"nearest[{key}]"] = pred_full[key]["nearest"][t]
        for rep, layer in (("fixed", "8"), ("fixed", "17"), ("rec", "17")):
            D = Dcache[rep, layer]  # noqa: N806
            row[f"dmin[{rep}/L{layer}]"] = round(float(D[i, d.train_idx].min()), 4)
        cand_rows.append(row)
    write_csv(tab_d / "candidates.csv", cand_rows)

    # --- word level
    wl = {rep: word_level(d, rep) for rep in ("rec", "fixed", "text")}
    num["word_level"] = wl
    wrows = []
    for rep, r in wl.items():
        for li in r["layers"]:
            wrows.append({"rep": rep, "layer": li,
                          **{f"share_{k}": round(r["share"][li][k], 3) for k in "vodx"},
                          **{f"rsa_{k}": round(r["rsa"][li][k], 3) for k in "vodx"},
                          **{f"word_{k}": round(r["word"][li][k], 4) for k in ("within", "between", "ratio", "same_role", "diff_role")},  # noqa: E501
                          **{f"w_{k}": round(v, 4) for k, v in r["word"][li]["per_word"].items()}})  # fmt: skip
    write_csv(tab_d / "word_level.csv", wrows)

    # --- time
    tl = time_analysis(d, list(range(18)))
    num["time"] = {k: (v if k == "rel" else {"pre_post": v["pre_post"], "call0_vs_late": v["call0_vs_late"]})
                   for k, v in tl.items()}  # fmt: skip
    trows = [{"layer": L, **{f"pre_post_{k}": round(v, 4) if isinstance(v, float) else v
                             for k, v in tl[str(L)]["pre_post"].items()},
              **{k: round(v, 4) for k, v in tl[str(L)]["call0_vs_late"].items()}} for L in range(18)]  # fmt: skip
    write_csv(tab_d / "time_drift.csv", trows)
    (out / "_raw" / "time_curves.json").write_text(json.dumps(tl))
    (out / "numbers.json").write_text(json.dumps(num, indent=1, default=float))

    if a.skip_figs:
        return
    figures(d, out, fig_d, pred_rows, rsa_rows, cmp_rows, wl, tl)


def write_csv(p: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def figures(d: Data, out: Path, fig_d: Path, pred_rows, rsa_rows, cmp_rows, wl, tl) -> None:  # noqa: ANN001
    for rep in ("rec", "fixed", "text"):
        for layer in SEL:
            if layer in d.rep_layers[rep]:
                fig_map(d, rep, layer, fig_d)
    fig_pca(d, "fixed", ["E", "2", "8", "14", "17"], fig_d)
    fig_pca(d, "rec", ["0", "2", "8", "14", "17"], fig_d)
    for rep, layer in (("rec", "8"), ("rec", "17"), ("fixed", "8"), ("fixed", "17")):
        fig_tsne(d, rep, layer, fig_d)

    # examples: distance of a candidate to each training sentence, per layer (rows = training sentences)
    ex = ("g10", "g27", "g16", "g08")
    fig, axes = plt.subplots(3, len(ex), figsize=(4.6 * len(ex), 11))
    for c, t in enumerate(ex):
        i = d.ti[t]
        for r_, rep in enumerate(("fixed", "rec", "text")):
            lay = d.rep_layers[rep]
            M = np.stack([dist_rep(d, rep, L)[i, d.train_idx] for L in lay], 1)  # noqa: N806
            ax = axes[r_, c]
            im = ax.imshow(M, aspect="auto", cmap="viridis_r")
            ax.plot(np.argmin(M, 0), "w.", ms=5)
            ax.set_yticks(range(10))
            ax.set_yticklabels([f"{d.tasks[j]} {d.instr[j][:26]}" for j in d.train_idx], fontsize=6)
            ax.set_xticks(range(len(lay)))
            ax.set_xticklabels(lay, fontsize=6)
            for k, j in enumerate(d.train_idx):
                tl_ = ax.get_yticklabels()[k]
                if d.tasks[j] in d.fb_any_counts[i]:
                    tl_.set_color("crimson")
                    tl_.set_fontweight("bold")
            fig.colorbar(im, ax=ax, fraction=0.04)
            if r_ == 0:
                ax.set_title(f"{t}: {d.instr[i]}\nnew {d.n_new[i]} · trained {d.n_trained[i]} · nothing {d.n_fail[i]}"
                             f" · fallback {dict(d.fb_any_counts[i]) or '-'}", fontsize=8)  # fmt: skip
            if c == 0:
                ax.set_ylabel(rep)
    fig.suptitle("distance to the 10 training sentences by layer (white dot = nearest; red label = task executed in "
                 "some episode of this candidate)")  # fmt: skip
    fig.tight_layout()
    fig.savefig(fig_d / "examples.png", dpi=105)
    plt.close(fig)

    # prediction by layer
    def series(rep: str, key: str) -> tuple[list[int], list[float]]:
        xs, ys = [], []
        for r in pred_rows:
            if r["rep"] == rep:
                xs.append(-1 if r["layer"] == "E" else int(r["layer"]))
                ys.append(r[key])
        return xs, ys

    jac = next(r for r in pred_rows if r["rep"] == "jaccard")
    img_b = next(r for r in pred_rows if r["rep"] == "image")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for rep, c in (("rec", "C0"), ("fixed", "C1"), ("text", "C2"), ("rec_state", "C4")):
        x, y = series(rep, "majority_match_frac")
        axes[0].plot(x, y, "-o", color=c, ms=3, label=rep)
        x, y = series(rep, "episode_match")
        axes[1].plot(x, y, "-o", color=c, ms=3, label=rep)
        x, y = series(rep, "spearman_dmin_vs_new")
        axes[2].plot(x, y, "-o", color=c, ms=3, label=rep)
    x, y = series("fixed", "majority_null")
    axes[0].plot(x, y, ":", color="gray", label="permutation chance")
    x, y = series("fixed", "episode_null")
    axes[1].plot(x, y, ":", color="gray", label="permutation chance")
    for ax, k in zip(axes, ("majority_match_frac", "episode_match", "spearman_dmin_vs_new"), strict=True):
        ax.axhline(jac[k], color="k", ls="--", lw=1, label="word overlap (Jaccard)")
        ax.axhline(img_b[k], color="m", ls="-.", lw=1, label="call-0 image distance")
        ax.set_xticks(range(-1, 18))
        ax.set_xticklabels(LAYERS, fontsize=7)
        ax.set_xlabel("layer (E = token embeddings)")
        ax.grid(alpha=0.3)
    axes[0].set_title(f"nearest training sentence = majority fallback task\n(candidates with fallback, n={jac['n_cands_fallback']})")  # noqa: E501
    axes[1].set_title(f"per fallback episode: executed task = nearest\n(n={jac['n_fallback_eps']} episodes)")
    axes[2].set_title("Spearman: distance to nearest training sentence\nvs new-goal successes (/10), n=31")
    axes[2].axhline(0, color="gray", lw=0.6)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_d / "prediction_by_layer.png", dpi=110)
    plt.close(fig)

    # RSA with model matrices
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2), sharey=True)
    for ax, rep in zip(axes, ("rec", "fixed", "text"), strict=True):
        rows = [r for r in rsa_rows if r["rep"] == rep]
        xs = [-1 if r["layer"] == "E" else int(r["layer"]) for r in rows]
        for k in ("same_object", "same_destination", "same_verb", "word_overlap(1-Jaccard)"):
            ax.plot(xs, [r[k] for r in rows], "-o", ms=3, label=k)
        ax.set_title(f"{rep}: Spearman(distance map, model matrix)")
        ax.set_xticks(range(-1, 18))
        ax.set_xticklabels(LAYERS, fontsize=7)
        ax.grid(alpha=0.3)
        ax.axhline(0, color="gray", lw=0.6)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_d / "rsa_model_matrices.png", dpi=110)
    plt.close(fig)

    # text vs scene
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    xs = [-1 if r["layer"] == "E" else int(r["layer"]) for r in cmp_rows]
    for k in ("text~fixed", "text~rec", "fixed~rec", "text~text_own", "rec~rec_state"):
        ax[0].plot(xs, [r.get(k, np.nan) for r in cmp_rows], "-o", ms=3, label=k)
    ax[0].set_title("Spearman between 41×41 distance maps")
    ax[0].legend(fontsize=7)
    ax[1].plot(xs, [r["fixed_scene_rank_consistency"] for r in cmp_rows], "-o", ms=3, label="fixed: scene vs scene")
    ax[1].plot(xs, [r.get("rec_init_rank_consistency", np.nan) for r in cmp_rows], "-o", ms=3,
               label="rec: init vs init")  # fmt: skip
    ax[1].set_title("same map across scenes (mean Spearman between per-scene maps)")
    ax[1].legend(fontsize=7)
    for a_ in ax:
        a_.set_xticks(range(-1, 18))
        a_.set_xticklabels(LAYERS, fontsize=7)
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_d / "text_vs_scene.png", dpi=110)
    plt.close(fig)

    # word level
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    names = {"v": "verb", "o": "object", "d": "destination", "x": "other (the/on/of…)"}
    for c, rep in enumerate(("rec", "fixed", "text")):
        r = wl[rep]
        xs = list(range(len(r["layers"])))
        for k in "vodx":
            axes[0, c].plot(xs, [r["share"][li][k] for li in r["layers"]], "-o", ms=3, label=names[k])
            axes[0, c].axhline(r["count_share"][k], ls=":", lw=0.8, color=axes[0, c].lines[-1].get_color())
        axes[0, c].set_title(f"{rep}: share of the sentence's offset from the map centre\n(dotted = share of tokens)")
        axes[1, c].plot(xs, [r["word"][li]["within"] for li in r["layers"]], "-o", ms=3, label="same word, other sentence")
        axes[1, c].plot(xs, [r["word"][li]["between"] for li in r["layers"]], "-o", ms=3, label="different words")
        axes[1, c].plot(xs, [r["word"][li]["same_role"] for li in r["layers"]], "--", ms=3, label="same word, same role")
        axes[1, c].plot(xs, [r["word"][li]["diff_role"] for li in r["layers"]], "--", ms=3, label="same word, obj↔dst")
        axes[1, c].set_title(f"{rep}: cosine distance between head-word tokens")
        for ax in axes[:, c]:
            ax.set_xticks(xs)
            ax.set_xticklabels(r["layers"])
            ax.grid(alpha=0.3)
            ax.set_xlabel("layer")
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_d / "word_level.png", dpi=110)
    plt.close(fig)

    # time
    rel = np.array(tl["rel"])
    show = (2, 8, 14, 17)
    fig, axes = plt.subplots(3, len(show), figsize=(4.5 * len(show), 10), sharey="row")
    for c, L in enumerate(show):
        t = tl[str(L)]
        for r_, align in enumerate(("call", "grasp", "release")):
            ax = axes[r_, c]
            for g, col in (("fallback", "C3"), ("new", "C2"), ("train", "C0")):
                m = np.array(t[align][g]["margin"])
                se = np.array(t[align][g]["margin_se"])
                x = np.arange(len(m)) if align == "call" else rel
                ax.plot(x, m, color=col, label=f"{g} (n={t[align][g]['n']})")
                ax.fill_between(x, m - se, m + se, color=col, alpha=0.2)
            ax.axhline(0, color="gray", lw=0.6)
            if align != "call":
                ax.axvline(0, color="k", lw=0.6)
            ax.set_title(f"layer {L}, aligned to {align}")
            ax.grid(alpha=0.3)
            if c == 0:
                ax.set_ylabel("margin: mean d(other) − d(target)")
            if r_ == 0 and c == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Instruction vector over time vs training sentences' own trajectories. target: fallback = executed "
                 "task, new = object-source task, train = own task (leave-one-out)")  # fmt: skip
    fig.tight_layout()
    fig.savefig(fig_d / "time_drift.png", dpi=105)
    plt.close(fig)


if __name__ == "__main__":
    main()
