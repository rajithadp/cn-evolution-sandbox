# cn-evolution-sandbox

A small, fully simulated test bed for two questions about **copy-number (CN) profiles from evolving tumour clones**:

1. How well can simple distance-based methods (UPGMA, neighbour joining) recover the true clone tree from noisy CN profiles?
2. Do learned embeddings (PCA, a small autoencoder) separate noisy single cells into their clones better than the raw profiles?

Because the data are simulated, the true answer is known, so every method can be scored. This is a **learning project**, not a tool for real tumour data.

## Why simulation?
Real tumour data come without ground truth. A simulator lets me measure accuracy, vary the noise, and see where each method breaks. It is also the simplest honest way to compare methods before touching real data.

## How it works
- `cnsim/simulate.py`: builds a random binary clone tree; the root is diploid (CN = 2); each branch adds random segment gains/losses and occasional focal high-level amplifications; observed profiles are the true CN plus Gaussian noise that grows with sqrt(CN).
- `cnsim/trees.py`: L1 (Manhattan) distances between profiles; UPGMA (average linkage) and neighbour joining; normalised Robinson-Foulds (RF) distance between trees (0 = identical topology, 1 = nothing shared); a baseline with the true topology but shuffled leaf labels.
- `cnsim/embed.py`: PCA, and a small bottleneck autoencoder (scikit-learn MLP trained to reconstruct its input); clustering with k-means scored by the adjusted Rand index (ARI).
- `extension/torch_ae.py`: a PyTorch implementation of the same autoencoder architecture (input → hidden 64 → k → hidden 64 → output, ReLU, full-batch Adam, MSE loss, StandardScaler input), so the framework can be varied while the model and training budget stay matched.
- `run_experiments.py`: runs all experiments over six noise levels and writes figures and CSV files to `results/`.
- `tests/`: unit tests, for example that neighbour joining recovers the tree exactly when the distances are perfectly additive.

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python run_experiments.py
```

## Results
Settings: 16 clones and 20 replicate simulations per noise level for tree reconstruction; 8 clones with 40 cells each and 8 replicates per noise level for the embeddings. Noise levels sigma = 0.0 to 1.0. Values are mean ± standard deviation over replicates.

![Embeddings](results/embeddings.png)

### Tree reconstruction

Neighbour joining (NJ) had a lower normalised Robinson-Foulds (RF) distance than UPGMA at every noise level: 0.235 ± 0.110 versus 0.458 ± 0.113 at sigma = 0.0, and 0.473 ± 0.142 versus 0.623 ± 0.183 at sigma = 1.0. Both were far better than the shuffled-label baseline (0.97 to 0.99).

Even at zero noise NJ did not recover the tree exactly (RF ≈ 0.235 rather than 0). The `additivity.csv` experiment explains why: on clean noiseless profiles, **only 6.8% of leaf quadruples satisfy the four-point (additivity) condition**, and the largest violation of the condition is ≈ 166. L1 distance between binned copy-number profiles is therefore not a tree metric, and NJ is doing the best it can on an input that does not satisfy its assumptions. This is a structural limitation of the distance, not a bug in the method.

![Tree reconstruction](results/tree_reconstruction.png)

Comparing the two methods on the same simulated tree (paired by replicate), NJ gave a lower RF distance than UPGMA in 75% to 100% of the 20 replicates, depending on the noise level (ties not counted). The mean paired difference was 0.15 to 0.24 (SD 0.12 to 0.16). This is based on 20 replicates per noise level in one simulator setting, so it should be read as a descriptive result, not a general claim.

### Embeddings

At sigma ≤ 0.4, raw profiles and PCA recovered the clones almost perfectly (ARI ≥ 0.996). At the higher noise levels the methods diverge:

| sigma | raw | PCA | sklearn AE | PyTorch AE |
|---:|---:|---:|---:|---:|
| 0.6 | 0.967 | **0.967** | 0.890 | 0.802 |
| 0.8 | 0.874 | **0.916** | 0.664 | 0.700 |
| 1.0 | 0.748 | **0.826** | 0.531 | 0.531 |

- **PCA is the strongest method at high noise.** It beats both autoencoders by 0.15 to 0.30 ARI at sigma ≥ 0.8, and beats the raw profiles at sigma ≥ 0.8.
- **The PyTorch AE matches the scikit-learn AE to within ±0.1 ARI at every noise level except sigma = 0.6** (0.802 vs 0.890 there). The two implementations share the same architecture and training budget, but sklearn's `MLPRegressor` optimises with LBFGS while the PyTorch version uses full-batch Adam, and at n = 40 cells Adam is more sample-hungry. The framework is not the bottleneck.
- **Both autoencoders underperform raw profiles at sigma = 0.6.** At 40 cells per simulation, a small nonlinear AE is more prone to overfitting than a linear projection. This is consistent with the known sample-size sensitivity of learned embeddings.

A PyTorch autoencoder was originally listed as a future extension. It is now implemented in `extension/torch_ae.py` and reported above.

### Additivity of L1 CN distance

`results/additivity.csv` reports, for each noise level, the fraction of leaf quadruples satisfying the four-point condition and the largest violation:

| sigma | fraction additive | max violation |
|---:|---:|---:|
| 0.0 | 0.068 | 165.6 |
| 0.2 | 0.000 | 127.6 |
| 0.4 | 0.000 | 115.4 |
| 0.6 | 0.000 | 128.7 |
| 0.8 | 0.000 | 138.1 |
| 1.0 | 0.000 | 130.6 |

Two observations: L1 distance on binned CN profiles is fundamentally non-additive even on clean data, and noise compresses the distribution of pairwise distances (so the *maximum* violation falls from 165 to ~130) while pushing the *fraction* of additive quadruples to zero. Both effects are consistent with NJ returning RF > 0 at every noise level, and both are useful context for why event-based models (e.g. MEDICC2) are used in place of distance-based trees on real CN data.

## Reproducibility

Python 3.14.10, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2, torch 2.15.0 (CPU). Random seeds are fixed in `run_experiments.py`.

## Limitations (please read)

- **Everything is simulated.** Real CN data have unequal bin sizes, GC and mappability biases, segmentation errors, purity and ploidy changes, and whole-genome doublings, none of which are modelled.
- **Bins are independent and events are uniform random.** Real events are not uniform; some regions are recurrently altered.
- **The noise model is simple** (Gaussian, scaled by sqrt(CN)). Low-pass sequencing noise is more complex.
- **L1 distance is only a proxy for the number of evolutionary events, and it is demonstrably not additive on the simulated data** (see `results/additivity.csv`: only 6.8% of quadruples are additive at zero noise). NJ is doing the best it can on a non-tree metric. UPGMA also assumes a molecular clock, which the simulated trees do not follow. A gap between UPGMA and NJ is expected for both reasons.
- **The autoencoders are small and lightly tuned.** The sklearn and PyTorch versions share an architecture and a training budget by design, so their agreement says the framework is not the bottleneck — not that a well-tuned deep model would do better. PCA beating both AEs at n = 40 cells is a sample-size result, not a general claim about autoencoders.
- **One simulator setting.** Results may change with tree size, event rate, number of cells and bin count.
- **No real data.** Nothing here shows the methods work on tumours.

## Ideas for extension
- Try a denoising or variational autoencoder, and tune it fairly against PCA at a range of cell counts to find where learned embeddings start to win.
- Replace L1 distance with an event-based model (MEDICC2-style) and compare tree recovery against NJ on the same simulated data.
- Add whole-genome doubling and breakpoint-based events, and compare more tree methods (minimum evolution, maximum parsimony on segments).
- Test on public real copy-number data and discuss what breaks.
- Study how sensitive the conclusions are to the simulator settings (tree size, event rate, bin count).

## Related work
This sandbox is inspired by questions about cancer evolution and chromosomal instability studied in the computational cancer biology community. It is an independent learning exercise and is not affiliated with any group.

## License
MIT


