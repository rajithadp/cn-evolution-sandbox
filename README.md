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

Even at zero noise NJ did not recover the tree exactly (RF ≈ 0.235 rather than 0). The `additivity.csv` experiment is consistent with this (though it does not prove it is the cause): on clean noiseless profiles, **the median relative four-point violation is 4.1%, and the 95th percentile is 14%** — every leaf quadruple violates the condition to some degree. L1 distance between binned copy-number profiles is therefore not a tree metric, and NJ is doing the best it can on an input that does not satisfy its assumptions. This is a structural limitation of the distance, not a bug in the method.

![Tree reconstruction](results/tree_reconstruction.png)

Comparing the two methods on the same simulated tree (paired by replicate), NJ gave a lower RF distance than UPGMA in 75% to 100% of the 20 replicates, depending on the noise level (ties not counted). The mean paired difference was 0.15 to 0.24 (SD 0.12 to 0.16). This is based on 20 replicates per noise level in one simulator setting, so it should be read as a descriptive result, not a general claim.

### Embeddings

At sigma ≤ 0.4, raw profiles and PCA recovered the clones almost perfectly (ARI ≥ 0.996). At the higher noise levels the methods diverge:

| sigma | raw | PCA | sklearn AE | PyTorch AE |
|---:|---:|---:|---:|---:|
| 0.6 | 0.967 | **0.967** | 0.890 | 0.802 |
| 0.8 | 0.874 | **0.916** | 0.664 | 0.700 |
| 1.0 | 0.748 | **0.826** | 0.531 | 0.531 |

- **PCA is the strongest method at high noise.** In a paired comparison across replicates (same seed within each replicate), PCA had a higher ARI than the raw profiles in 75% of replicates at sigma = 0.8 (mean improvement +0.042) and in 100% of replicates at sigma = 1.0 (mean improvement +0.078). Against both autoencoders the gap is larger: +0.216 to +0.251 at sigma = 0.8 and +0.295 at sigma = 1.0, with PCA winning every replicate.
- **The PyTorch and scikit-learn AEs agree closely.** The mean paired difference is 0.04 or less at every noise level except sigma = 0.6, where the PyTorch AE is 0.089 lower on average (0.802 vs 0.890). Both models use Adam, but sklearn applies an L2 penalty (alpha = 1e-4 by default) that the PyTorch version lacks, initialises weights with Glorot-uniform, and stops early on a tolerance criterion, whereas the PyTorch version runs a fixed 1000 epochs. At 320 cells in total the framework itself is not the bottleneck.
- **Both autoencoders underperform raw profiles at sigma = 0.6.** At 40 cells per clone (320 cells in total), a small nonlinear AE is more prone to overfitting than a linear projection. This is consistent with the known sample-size sensitivity of learned embeddings.

A PyTorch autoencoder was originally listed as a future extension. It is now implemented in `extension/torch_ae.py` and reported above.

### Additivity of L1 CN distance

`results/additivity.csv` reports, for every leaf quadruple and noise level, three quantities: the **relative four-point violation** `(s_max - s_mid) / s_max`, where s1, s2, s3 are the three pairwise sums `d(i,j)+d(k,l)`, `d(i,k)+d(j,l)`, `d(i,l)+d(j,k)`; the 95th percentile of that relative violation across all quadruples; and the mean pairwise L1 distance across all leaf pairs. The relative violation is 0 for a perfectly additive (tree) metric and is scale-free, so it can be compared across noise levels; the absolute violation is not.

| sigma | median rel. viol. | 95th pct rel. viol. | mean pairwise L1 |
|---:|---:|---:|---:|
| 0.0 | 0.041 | 0.140 | 269.0 |
| 0.2 | 0.031 | 0.096 | 323.7 |
| 0.4 | 0.021 | 0.065 | 432.0 |
| 0.6 | 0.020 | 0.060 | 516.3 |
| 0.8 | 0.019 | 0.056 | 605.3 |
| 1.0 | 0.018 | 0.051 | 710.0 |

Three observations:

1. **L1 CN distance is structurally non-additive even on clean data.** At sigma = 0 every leaf quadruple has a nonzero relative four-point violation, with a median of 4.1% and a 95th percentile of 14%. This is the structural reason NJ returns RF ≈ 0.235 rather than 0 at zero noise.
2. **Noise increases absolute L1 distance but decreases relative violation.** Mean pairwise L1 grows from 269 at sigma = 0 to 710 at sigma = 1.0, because per-cell noise contributes an independent positive offset to every pair. The relative violation shrinks from 4.1% to 1.8% because the noise floor inflates s_max by a similar amount for all three sums in each quadruple, diluting the structural non-additivity rather than adding to it.
3. **Decreasing relative violation does not mean better tree recovery.** NJ's RF distance grows from 0.235 at sigma = 0 to 0.473 at sigma = 1.0, because noise also adds a variance component to each pairwise distance that shuffles the ordering among nearby pairs. The two effects point in different directions, and NJ's accuracy is dominated by the second.

These three effects together motivate event-based models for real CN data: replacing binned L1 distance with an explicit event model (MEDICC2-style, including whole-genome doubling; Kaufmann et al., *Genome Biology* 2022) would address the structural non-additivity directly rather than hoping it dilutes with noise.

## Reproducibility

Python 3.14.10, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2, torch 2.15.0 (CPU). Random seeds are fixed in `run_experiments.py`.

## Limitations (please read)

- **Everything is simulated.** Real CN data have unequal bin sizes, GC and mappability biases, segmentation errors, purity and ploidy changes, and whole-genome doublings, none of which are modelled.
- **Bins are independent and events are uniform random.** Real events are not uniform; some regions are recurrently altered.
- **The noise model is simple** (Gaussian, scaled by sqrt(CN)). Low-pass sequencing noise is more complex.
- **L1 distance is only a proxy for the number of evolutionary events, and it is demonstrably not additive on the simulated data** (see `results/additivity.csv`: the median relative four-point violation is 4.1% at zero noise). NJ is doing the best it can on a non-tree metric. UPGMA also assumes a molecular clock, which the simulated trees do not follow. A gap between UPGMA and NJ is expected for both reasons.
- **The autoencoders are small and untuned.** The scikit-learn and PyTorch versions share an architecture but differ in optimisation details (Adam implementation, weight initialisation, an L2 penalty in sklearn, stop criteria). PCA beating both at 320 cells in total is a result for this setting, not a general claim about autoencoders.
- **One simulator setting.** Results may change with tree size, event rate, number of cells and bin count.
- **No real data.** Nothing here shows the methods work on tumours.

## Ideas for extension
- Try a denoising or variational autoencoder, and tune it fairly against PCA at a range of cell counts to find where learned embeddings start to win.
- Replace L1 distance with an event-based model (MEDICC2-style) and compare tree recovery against NJ on the same simulated data.
- Add whole-genome doubling and breakpoint-based events, and compare more tree methods (minimum evolution, maximum parsimony on segments).
- Test on public real copy-number data and discuss what breaks.
- Study how sensitive the conclusions are to the simulator settings (tree size, event rate, bin count).

## Development notes
I built this iteratively. The simulator and tree-reconstruction experiment came first, because they were the simplest way to check that the pipeline and the RF metric were wired correctly. The embeddings experiment was added second, once simulation and clustering were stable. The PyTorch autoencoder in `extension/` and the additivity diagnostic were added last, in response to gaps in earlier versions of this README. Unit tests in `tests/` cover the property that neighbour joining recovers the tree exactly when distances are additive, and the shape and range checks on simulated CN profiles.

## Related work
This sandbox is an independent learning exercise. It is not affiliated with any group and is not a re-implementation of any published tool. Closely related published simulators include CNAsim (copy-number profile simulation for benchmarking CNA methods), SimCopy (a copy-number simulator for testing CNA detection), and MosaicSim (tumour evolution with spatial and clonal structure). Compared to these, this sandbox is deliberately minimal: it focuses on the narrow question of whether distance-based tree reconstruction and small learned embeddings recover clone structure from binned CN profiles, and it makes the corresponding metrics (RF, ARI) and their ground truth explicit. For real-data analyses, event-based models such as MEDICC2 represent copy-number changes as events (including whole-genome doubling; Kaufmann et al., *Genome Biology* 2022) rather than as binned distances; replacing the L1 distance here with an event-based model would be a natural next step.

## License
MIT


