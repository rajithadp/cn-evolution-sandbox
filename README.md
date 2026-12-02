# cn-evolution-sandbox
A small, fully simulated test bed for two questions about **copy-number (CN) profiles from evolving tumour clones**:

1. How well can simple distance-based methods (UPGMA, neighbour joining) recover the true clone tree from noisy CN profiles?
2. Do learned embeddings (PCA, small autoencoders) separate noisy single cells into their clones better than the raw profiles?

Because the data are simulated, the true answer is known, so every method can be scored. This is a **learning project**, not a tool for real tumour data.

## Why simulation?
Real tumour data come without ground truth. A simulator lets me measure accuracy, vary the noise, and see where each method breaks. It is also the simplest honest way to compare methods before touching real data.

## How it works
- `cnsim/simulate.py`: builds a random binary clone tree; the root is diploid (CN = 2); each branch adds random segment gains/losses and occasional focal high-level amplifications; observed profiles are the true CN plus Gaussian noise that grows with sqrt(CN).
- `cnsim/trees.py`: L1 (Manhattan) distances between profiles; UPGMA (average linkage) and neighbour joining; normalised Robinson-Foulds (RF) distance between trees (0 = identical topology, 1 = nothing shared); a baseline with the true topology but shuffled leaf labels.
- `cnsim/embed.py`: PCA, and a small bottleneck autoencoder (scikit-learn `MLPRegressor` trained to reconstruct its input); clustering with k-means scored by the adjusted Rand index (ARI).
- `extension/torch_ae.py`: a PyTorch autoencoder with the same layer sizes (input, 64, k, 64, output; ReLU; StandardScaler input; MSE loss; full-batch Adam at learning rate 1e-3 for 1000 epochs, no weight decay).
- `run_experiments.py`: runs all experiments over six noise levels and writes figures and CSV files to `results/`.
- `tests/`: unit tests, for example that neighbour joining recovers the tree exactly when the distances are perfectly additive.

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python run_experiments.py
```


## Results
Settings: 16 clones and 20 replicate simulations per noise level for tree reconstruction; 8 clones with 40 cells each (320 cells in total) and 8 replicates per noise level for the embeddings. Noise levels sigma = 0.0 to 1.0. Values are mean ± standard deviation over replicates.

### Tree reconstruction

![Tree reconstruction](results/tree_reconstruction.png)

Neighbour joining (NJ) had a lower normalised RF distance than UPGMA at every noise level: 0.235 ± 0.110 versus 0.458 ± 0.113 at sigma = 0.0, and 0.473 ± 0.142 versus 0.623 ± 0.183 at sigma = 1.0. Both were far better than the shuffled-label baseline (0.97 to 0.99). Compared on the same simulated tree (paired by replicate), NJ gave a lower RF distance than UPGMA in 75% to 100% of the 20 replicates, depending on the noise level (ties not counted); the mean paired difference was 0.15 to 0.24. This is a descriptive result from one simulator setting, not a general claim.

NJ did not recover the tree exactly even at zero noise (RF 0.235 rather than 0). One possible reason is that L1 distance between binned CN profiles is not a perfect tree metric (see the additivity analysis below). I have not tested how much of NJ's error this accounts for. Other candidates are overlapping events and the clipping of copy numbers. UPGMA also assumes a molecular clock, which the simulated trees do not follow, so a gap between UPGMA and NJ is expected.

### Embeddings

![Embeddings](results/embeddings.png)

At sigma ≤ 0.4, raw profiles and PCA recovered the clones almost perfectly (ARI ≥ 0.996). At higher noise the methods diverge (mean ARI over 8 replicates):

| sigma | raw | PCA | scikit-learn AE | PyTorch AE |
|---:|---:|---:|---:|---:|
| 0.6 | 0.967 | 0.967 | 0.890 | 0.802 |
| 0.8 | 0.874 | 0.916 | 0.664 | 0.700 |
| 1.0 | 0.748 | 0.826 | 0.531 | 0.531 |

- **PCA had the highest mean ARI at sigma ≥ 0.8.** It was about 0.2 to 0.3 ARI above both autoencoders at those noise levels. It was also above the raw profiles (0.916 versus 0.874 at 0.8; 0.826 versus 0.748 at 1.0), but the standard deviations overlap, so I treat that difference as suggestive. In a paired comparison (same seed within each replicate), PCA beat raw profiles in 6 of 8 replicates at sigma = 0.8 and 8 of 8 at sigma = 1.0, with mean improvements of +0.042 and +0.078 respectively.
- **The two autoencoders gave similar results.** The largest difference between them across the six noise levels was 0.089 ARI (at sigma = 0.6, where the PyTorch AE was lower; the table rounds this to 0.088). They share the same architecture and both use the Adam optimiser, but their training details differ. Scikit-learn's `MLPRegressor` trains on mini-batches of up to 200 samples (out of the 320 cells here, so in two batches), applies a small L2 penalty (alpha = 1e-4), uses Glorot-uniform initialisation, and may stop earlier than `max_iter = 1000` if the loss stops improving. My PyTorch version trains full-batch on all 320 cells, with no L2 penalty, PyTorch's default Linear initialisation, and a fixed 1000 epochs. I did not test which of these differences matters, so I make no claim about it.
- **Both autoencoders were below the raw profiles at sigma = 0.6.** One possible reason is the limited amount of training data for a nonlinear model, but I did not test this.

### Additivity of L1 distance between CN profiles

The four-point condition says that, for any four leaves, the two largest of the three pairwise sums of distances must be equal in a perfect tree metric. I measured how far the L1 distances on the simulated profiles are from this, over all 1820 leaf quadruples (C(16,4) = 1820) per replicate, averaged over 5 replicate simulations per noise level (not the 20 used for the tree-reconstruction experiment).

- **Exact additivity is not informative.** With continuous noise, equality never holds, so this metric says nothing at sigma > 0. Even without noise, only 6.8% of quadruples were exactly additive.
- **Relative violation is more informative.** I define it as (largest sum − middle sum) / largest sum. At sigma = 0.0 its median was 4.1% and its 95th percentile 14.0%. Median / 95th percentile across the sweep: 4.1% / 14.0% at sigma = 0.0; 3.1% / 9.6% at 0.2; 2.1% / 6.5% at 0.4; 2.0% / 6.0% at 0.6; 1.9% / 5.6% at 0.8; 1.8% / 5.1% at 1.0.
- **So the violations are usually modest.** A median of 4.1% means most quadruples are close to tree-like, and the non-additivity may explain only part of NJ's error. A natural next test is to relate each replicate's RF distance to its violation.

## Reproducibility
Python 3.14.10, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2, torch 2.15.0 (CPU). Random seeds are fixed in `run_experiments.py`.

## Limitations (please read)
- **Everything is simulated.** Real CN data have unequal bin sizes, GC and mappability biases, segmentation errors, purity and ploidy changes, and whole-genome doublings, none of which are modelled.
- **Bins are independent and events are uniform random.** Real events are not uniform; some regions are recurrently altered.
- **The noise model is simple** (Gaussian, scaled by sqrt(CN)). Low-pass sequencing noise is more complex.
- **L1 distance is only a proxy for the number of evolutionary events.** It deviates from a tree metric (modestly, on the median), and UPGMA also assumes a molecular clock that the simulated trees do not follow.
- **The autoencoders are small and untuned.** The scikit-learn and PyTorch versions share an architecture but differ in optimisation details. PCA beating both at 320 cells in total is a result for this setting, not a general claim about autoencoders.
- **One simulator setting.** Results may change with tree size, event rate, number of cells and bin count.
- **No real data.** Nothing here shows the methods work on tumours.

## Ideas for extension
- Try a denoising or variational autoencoder, and tune it fairly against PCA at a range of cell counts to find where learned embeddings start to win.
- Replace L1 distance with an event-based approach, as in MEDICC2, which models copy-number changes as events including whole-genome doubling, and compare tree recovery against NJ on the same simulated data.
- Add whole-genome doubling and breakpoint-based events, and compare more tree methods (minimum evolution, maximum parsimony on segments).
- Test on public real copy-number data and discuss what breaks.
- Study how sensitive the conclusions are to the simulator settings (tree size, event rate, bin count).

## Related work
Much more complete simulators already exist, for example CNAsim (Weiner and Bansal, Bioinformatics 2023), SimCopy, and MosaicSim. This sandbox is a small learning exercise that I wrote to understand how tree reconstruction and embeddings behave on simulated copy-number data. It does not aim to replace them, and it is not affiliated with any group.

## Development notes
I built this iteratively with AI assistance. The initial scaffold and several code modules were generated with an AI assistant; I directed the development, chose the experimental design (the six noise levels, the replicate counts, the metrics, and the paired comparisons), ran every experiment, reviewed every output, and made the decisions about what to include or exclude. The additivity analysis and the PyTorch autoencoder were added during this process, with AI assistance for the code.

## License
MIT
