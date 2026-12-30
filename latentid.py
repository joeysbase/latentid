"""Residual quantization and autoregressive full-catalog retrieval."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from movies import Movies, batches, evaluate, save

K = 16


def quantize(x, seed=42):
    rng = np.random.default_rng(seed)
    residual = x.copy()
    codes = []
    distortion = []
    for _ in range(3):
        centers = residual[rng.choice(len(x), K, replace=False)].copy()
        for _ in range(20):
            distances = (centers**2).sum(1) - 2 * (residual @ centers.T)
            label = distances.argmin(1)
            for j in np.unique(label):
                centers[j] = residual[label == j].mean(0)
        residual -= centers[label]
        codes.append(label)
        distortion.append(float(np.mean(np.sum(residual**2, 1))))
    return np.stack(codes, axis=1), distortion


def features(data):
    # Title character trigrams make movies with the same genre/year distinguishable.
    names = np.zeros((data.n, 96), dtype="float32")
    for i, title in enumerate(data.names):
        text = title[:-7].lower()
        for j in range(len(text) - 2):
            a, b, c = map(ord, text[j : j + 3])
            names[i, (a * 961 + b * 31 + c) % 96] += 1
    names /= np.linalg.norm(names, axis=1, keepdims=True).clip(min=1)
    year = ((data.year - 1980) / 45).astype("float32")[:, None]
    return np.concatenate([data.genre, year, 0.32 * names], axis=1)


class Generator(nn.Module):
    def __init__(self, codes, pop):
        super().__init__()
        self.register_buffer("codes", torch.tensor(codes))
        prefix = (codes[:, 0] * K + codes[:, 1]) * K + codes[:, 2]
        # Distribute a code's probability across collisions using training counts.
        mass = np.bincount(prefix, weights=pop)
        self.register_buffer(
            "prior", torch.tensor(np.log(pop / mass[prefix]), dtype=torch.float32)
        )
        self.token = nn.Embedding(3 * K + 1, 32, padding_idx=0)
        self.encoder = nn.GRU(32, 48, batch_first=True)
        self.head = nn.Linear(48, K * 3)
        self.second = nn.Parameter(torch.zeros(K, K))
        self.third = nn.Parameter(torch.zeros(K * K, K))

    def context(self, h):
        ids = self.codes[(h - 1).clamp_min(0)] + torch.arange(3) * K + 1
        ids = ids.masked_fill((h == 0).unsqueeze(-1), 0)
        x = self.token(ids).sum(2)
        return self.head(self.encoder(x)[1][0]).chunk(3, 1)

    def loss(self, h, y):
        a, b, c = self.codes[y].T
        x, z, w = self.context(h)
        return (
            F.cross_entropy(x, a)
            + F.cross_entropy(z + self.second[a], b)
            + F.cross_entropy(w + self.third[a * K + b], c)
        )

    def forward(self, h):
        # Enumerate all three-token paths, then gather valid catalog codes only.
        x, z, w = self.context(h)
        p = x.log_softmax(-1)
        q = (z[:, None] + self.second).log_softmax(-1)
        r = (w[:, None] + self.third).log_softmax(-1)
        a, b, c = self.codes.T
        return p[:, a] + q[:, a, b] + r[:, a * K + b, c] + self.prior


def train(data, codes, seed, export=False):
    torch.manual_seed(seed)
    model = Generator(codes, data.pop)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    rng = np.random.default_rng(seed)
    best = -1
    for epoch in range(5):
        for h, y in batches(data.splits[0], rng):
            optimizer.zero_grad()
            loss = model.loss(h, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        metric = evaluate(data.splits[1], model)["Recall@50"]
        if metric > best:
            best = metric
            chosen = {k: v.clone() for k, v in model.state_dict().items()}
            picked = epoch + 1
    model.load_state_dict(chosen)
    if export:
        from movies import DATA

        torch.save(model.state_dict(), DATA / "generator.pt")
    return dict(epoch=picked, **evaluate(data.splits[2], model))


def main():
    data = Movies()
    codes, error = quantize(features(data))
    counts = np.unique(codes, axis=0, return_counts=True)[1]
    report = dict(
        data=data.details,
        distortion=error,
        unique_codes=len(counts),
        max_bucket=int(counts.max()),
        singleton_items=int((counts == 1).sum()),
        popularity=evaluate(
            data.splits[2],
            lambda h: torch.tensor(data.pop, dtype=torch.float32).expand(len(h), -1),
        ),
        runs=[],
    )
    for seed in [7, 42, 91]:
        row = {"seed": seed}
        for label, code in [
            ("semantic", codes),
            ("shuffled", np.random.default_rng(seed).permutation(codes)),
        ]:
            row[label] = train(data, code, seed, seed == 42 and label == "semantic")
            print(seed, label, row[label], flush=True)
        report["runs"].append(row)
    save("latentid", report)


if __name__ == "__main__":
    main()
