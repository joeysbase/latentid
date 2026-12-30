"""Inspect valid semantic paths for an ordered list of movie title fragments."""

import argparse
import torch
from movies import DATA, Movies
from latentid import Generator, features, quantize, train


def lookup(names, query):
    hits = [i for i, title in enumerate(names) if query.casefold() in title.casefold()]
    if not hits:
        raise ValueError("Movie not in the training catalog: " + query)
    return min(hits, key=lambda i: len(names[i]))


@torch.no_grad()
def generate(model, history, n=10):
    h = torch.zeros(1, 20, dtype=torch.long)
    h[0, -len(history) :] = torch.tensor(history[-20:]) + 1
    scores = model(h)[0]
    scores[history] = -torch.inf
    return [(i, model.codes[i].tolist()) for i in scores.topk(n).indices.tolist()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("titles", nargs="+")
    args = parser.parse_args()
    data = Movies()
    history = [lookup(data.names, t) for t in args.titles]
    codes, _ = quantize(features(data))
    if not (DATA / "generator.pt").exists():
        train(data, codes, 42, True)
    net = Generator(codes, data.pop)
    net.load_state_dict(torch.load(DATA / "generator.pt", weights_only=True))
    print("History:", [data.names[i] for i in history])
    for i, path in generate(net, history):
        print(path, data.names[i])
