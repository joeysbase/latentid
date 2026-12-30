# LatentID

A three-stage residual k-means quantizer uses 16 centroids per stage. Input features are normalized genre indicators, scaled release year and hashed title trigrams. A GRU encodes prior codes. Three conditional softmax heads generate the next three tokens, conditioning each on the preceding prefix. Inference enumerates valid catalog paths and divides each path's probability across colliding films in proportion to training likes. It is full-catalog scoring with discrete IDs, not a latency benchmark.

There were 497 distinct paths for 3,469 films. The largest bucket held 300 films. Recall@50 was 21.74% versus 14.87% for random permutation of whole code assignments and 14.87% for global popularity. Shuffling preserves bucket sizes but changes which films compete in each bucket. The improvement covers the combined coding and collision policy. NDCG@10 was .04099 versus .02276 for shuffled codes.

## Run locally

Use Python 3.13, a CPU and curl. Run these commands from the repository root on macOS or Linux. The tests work offline.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python fetch.py
python latentid.py
python generate.py 'toy story (1995)' "bug's life" 'Aladdin (1992)'
```

The data download stays in data/. Rerunning training replaces the bundled metrics in results/.

The CLI accepts title fragments in chronological order. It uses the shortest matching title and loads the seed-42 model, training it if necessary.

## Shared movie evaluation

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) contains 1,000,209 ratings. Use a global 80/10/10 time split, ratings of at least four stars, and a catalog restricted to movies liked in training. Group simultaneous likes into one basket. For ranking, sample 50,000 training, 4,000 validation, and 10,000 test baskets after at least six historical groups. Test queries span 1,018 users. Sample one representative per past group and one training target per basket each epoch. Use all eligible basket targets in evaluation. Exclude previously liked items. Select checkpoints on validation data, then report user-macro averages over seeds 7, 42 and 91. The rankings predict rating activity. No online or causal outcomes were measured.

Data credit: F. Maxwell Harper and Joseph A. Konstan. 2015. [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). Follow [GroupLens terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt). Raw data is excluded.
