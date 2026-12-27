# How m-bar changes with K under GMM multi-assignment

A small CPU check of one open question in the Flash-GMM paper (Bloch et al. 2026, "Flash-GMM: A Memory-Efficient Kernel for Scalable Soft Clustering", https://arxiv.org/abs/2606.10896, code https://github.com/IBM/Flash-GMM).

The paper stores each vector in the top-2 clusters whose responsibility is above 1/K (Sec. 4.3) and reports the average number of lists per vector, m-bar, at K = 1024 only (1.49 on SIFT1M). Its Limitations section says the interaction of multi-assignment with larger K is unexplored. This repo measures m-bar for K = 64 to 4096 on SIFT1M.

## What the code does

- `mbar_vs_k.py` fits an isotropic GMM (one variance per component, as in the paper) with the paper's warm start: 10 k-means iterations, then 90 EM iterations. It then counts, for every vector, how many of its top-2 responsibilities are above 1/K (also 0.5/K and 2/K). It reports m-bar both at the k-means warm start and after EM.
- `run_all.sh` runs the main sweep: a fixed random 200k subset of SIFT1M base, K = 64, 256, 1024 (3 seeds each) and 4096 (2 seeds), plus one run on the full 1M base at K = 1024 as a check against the paper.
- `run_ratio.sh` holds points per cluster fixed (about 49 and about 195) so that K and cluster size are not mixed up.
- `make_figure.py` writes `summary.json`, `table.md` and `mbar_vs_k.png`.

## Results (pilot)

![m-bar vs K](mbar_vs_k.png)

- Check against the paper: on the full SIFT1M base at K = 1024, m-bar after EM is 1.489 (one seed). The paper reports 1.49.
- Holding points per cluster fixed, m-bar rises with K. At about 49 points per cluster it goes 1.055, 1.125, 1.219, 1.310 for K = 64, 256, 1024, 4096. At about 195 points per cluster it goes 1.174, 1.296, 1.411 for K = 64, 256, 1024.
- Holding N fixed at 200k, m-bar rises from K = 64 to 1024 (1.240, 1.365, 1.411) and then falls at K = 4096 (1.310), where each cluster has only about 49 points.
- More points per cluster at the same K gives a higher m-bar. At K = 1024 it is 1.219, 1.411 and 1.489 at about 49, 195 and 977 points per cluster.
- Refitting with EM lowers m-bar compared with the k-means warm start at every setting, by 0.017 to 0.091. The drop is larger when clusters are small.
- Seed-to-seed spread is small: at most 0.010 between seeds at any setting.

Full table in `table.md`; raw per-run outputs in `results/`.

## How this differs from the paper

- Plain NumPy on a laptop CPU, not the Flash-GMM Triton kernel on a GPU.
- The warm start is a plain Lloyd k-means loop with random initial centroids, not FAISS k-means.
- Only SIFT1M. Most runs use a 200k random subset (subset seed 0); one run uses the full 1M base.
- A variance floor of 1e-3 times the mean per-dimension data variance keeps EM stable for tiny clusters.
- This measures index size only. It does not build IVF indexes or measure recall.

## Run it

```
# SIFT1M from http://corpus-texmex.irisa.fr/ (sift_base.fvecs)
bash run_all.sh /path/to/sift_base.fvecs results
bash run_ratio.sh /path/to/sift_base.fvecs results
python3 make_figure.py
```

Needs Python 3 with numpy and matplotlib. Peak memory is about 1 GB for the 200k runs.

Made by Aarush Kandukoori
