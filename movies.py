"""Common temporal protocol. Predict a set of newly liked movies at a timestamp."""

import json, zipfile, hashlib
from pathlib import Path
import torch, numpy as np
from fetch import DATA

OUT = DATA.parent / "results"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)


def baskets(rows):
    u, m, t = rows[np.lexsort((rows[:, 1], rows[:, 2], rows[:, 0]))].T
    offsets = np.r_[
        0, np.flatnonzero((np.diff(u) != 0) | (np.diff(t) != 0)) + 1, len(u)
    ]
    return u[offsets[:-1]], t[offsets[:-1]], m, offsets


class Movies:
    def __init__(self):
        path = DATA / "ml.zip"
        with zipfile.ZipFile(path) as f:
            ratings = np.fromstring(
                f.read("ml-1m/ratings.dat").replace(b"::", b" "),
                sep=" ",
                dtype=np.int64,
            ).reshape(-1, 4)
            info = {
                int(i): (title, genres.split("|"))
                for i, title, genres in (
                    line.split("::")
                    for line in f.read("ml-1m/movies.dat").decode("latin1").splitlines()
                )
            }
        cuts = np.quantile(ratings[:, 3], [0.8, 0.9], method="higher")
        rows = ratings[ratings[:, 2] >= 4][:, [0, 1, 3]]
        cat, pop = np.unique(rows[rows[:, 2] < cuts[0], 1], return_counts=True)
        known = np.isin(rows[:, 1], cat)
        rows = rows[known]
        rows[:, 1] = np.searchsorted(cat, rows[:, 1]) + 1
        u, t, m, offset = baskets(rows)
        first = np.maximum.accumulate(
            np.where(np.r_[True, np.diff(u) != 0], np.arange(len(u)), 0)
        )
        split = np.searchsorted(cuts, t, side="right")
        eligible = np.arange(len(t)) - first >= 6
        self.n = len(cat)
        self.names = [info[i][0] for i in cat]
        tags = sorted(set(g for i in cat for g in info[i][1]))
        self.genre = np.array(
            [[g in info[i][1] for g in tags] for i in cat], dtype="float32"
        )
        self.genre /= np.linalg.norm(self.genre, axis=1, keepdims=True)
        self.year = np.array([int(s[-5:-1]) for s in self.names])
        self.pop = pop
        self.splits = []
        rng = np.random.default_rng(24)
        # Pick one item per past tied group without imposing an intra-group order.
        representative = m[offset[:-1] + rng.integers(np.diff(offset))]
        for k, limit in enumerate([50000, 4000, 10000]):
            groups = np.flatnonzero(eligible & (split == k))
            groups = np.sort(rng.choice(groups, min(limit, len(groups)), replace=False))
            idx = groups[:, None] - np.arange(20, 0, -1)
            mask = idx >= first[groups, None]
            hist = np.where(mask, representative[idx.clip(min=0)], 0)
            targets = [m[offset[i] : offset[i + 1]] - 1 for i in groups]
            seen = [m[offset[first[i]] : offset[i]] - 1 for i in groups]
            self.splits.append((torch.tensor(hist), targets, seen, u[groups]))
        self.details = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ratings=len(ratings),
            catalog=self.n,
            cuts=cuts.tolist(),
            examples=[len(s[0]) for s in self.splits],
            test_users=len(set(self.splits[2][3])),
        )


def metrics(pred, targets, users):
    discount = 1 / np.log2(np.arange(2, 12))
    scores = []
    for rec, y in zip(pred, targets):
        hits = np.isin(rec, y)
        scores.append(
            [
                hits[:10] @ discount / discount[: len(y)].sum(),
                hits[:10].sum() / len(y),
                hits[:50].sum() / len(y),
            ]
        )
    _, ids, count = np.unique(users, return_inverse=True, return_counts=True)
    result = np.zeros((len(count), 3))
    np.add.at(result, ids, scores)
    return dict(
        zip(
            ["NDCG@10", "Recall@10", "Recall@50"],
            (result / count[:, None]).mean(0).tolist(),
        )
    )


@torch.no_grad()
def evaluate(split, rank):
    h, targets, seen, users = split
    top = []
    for i in range(0, len(h), 256):
        score = rank(h[i : i + 256]).clone()
        for row, exclude in enumerate(seen[i : i + 256]):
            score[row, exclude] = -torch.inf
        top.append(score.topk(50).indices.numpy())
    return metrics(np.vstack(top), targets, users)


def batches(split, rng):
    h, y, _, _ = split
    labels = np.array([items[rng.integers(len(items))] for items in y])
    for ids in torch.randperm(
        len(h), generator=torch.Generator().manual_seed(int(rng.integers(10000000)))
    ).split(512):
        yield h[ids], torch.tensor(labels)[ids]


def save(name, report):
    (OUT / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
