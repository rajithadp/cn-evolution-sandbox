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
- `run_experiments.py`: runs both experiments over six noise levels and writes figures and CSV files to `results/`.
- `tests/`: unit tests, for example that neighbour joining recovers the tree exactly when the distances are perfectly additive.

## Run it
```
pip install -r requirements.txt
python -m unittest discover -s tests
python run_experiments.py
```

## Results
Settings: 16 clones and 20 replicate simulations per noise level for tree reconstruction; 8 clones with 40 cells each and 8 replicates per noise level for the embeddings. Noise levels sigma = 0.0 to 1.0. Values are mean ± standard deviation over replicates.

![Embeddings](results/embeddings.png)

Tree reconstruction
Tree reconstruction. Neighbour joining (NJ) had a lower normalised Robinson-Foulds (RF) distance than UPGMA at every noise level: 0.235 ± 0.110 versus 0.458 ± 0.113 at sigma = 0.0, and 0.473 ± 0.142 versus 0.623 ± 0.183 at sigma = 1.0. Both were far better than the shuffled-label baseline (0.97 to 0.99). Even at zero noise NJ did not recover the tree exactly, probably because L1 distance between copy-number profiles is not a perfectly additive measure of tree distance (events can overlap, and copy numbers are clipped). UPGMA's weaker result is consistent with its molecular-clock assumption, which the simulated trees do not follow, but I have not tested that explanation separately. At high noise the spread of the two methods overlaps substantially.

![Tree reconstruction](results/tree_reconstruction.png)


Comparing the two methods on the same simulated tree (paired by replicate), NJ gave a lower RF distance than UPGMA in 75% to 100% of the 20 replicates, depending on the noise level (ties not counted). The mean paired difference was 0.15 to 0.24 (SD 0.12 to 0.16). This is based on 20 replicates per noise level in one simulator setting, so it should be read as a descriptive result, not a general claim.

Embeddings
Embeddings. At sigma ≤ 0.4, raw profiles and PCA recovered the clones almost perfectly (ARI ≥ 0.996). At sigma = 1.0, ARI was 0.748 ± 0.143 for raw profiles, 0.826 ± 0.124 for PCA and 0.531 ± 0.149 for the autoencoder. PCA was better than raw profiles at the two highest noise levels, though the standard deviations overlap at sigma = 1.0. The scikit-learn autoencoder performed worst from sigma = 0.6 upward. It is small and untuned, so this probably reflects the model and training setup, not a general limit of autoencoders. A properly tuned PyTorch version is planned.

Reproducibility

Python 3.14.10, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2. Random seeds are fixed in run_experiments.py.

## Limitations (please read)
- **Everything is simulated.** Real CN data have unequal bin sizes, GC and mappability biases, segmentation errors, purity and ploidy changes, and whole-genome doublings, none of which are modelled.
- **Bins are independent and events are uniform random.** Real events are not uniform; some regions are recurrently altered.
- **The noise model is simple** (Gaussian, scaled by sqrt(CN)). Low-pass sequencing noise is more complex.
- **L1 distance is only a proxy** for the number of evolutionary events. UPGMA also assumes a molecular clock, which the simulated trees do not follow, so a gap between UPGMA and neighbour joining is expected.
- **The autoencoder is small, from scikit-learn and lightly tuned.** Its performance here says little about what a well-tuned deep model could do.
- **One simulator setting.** Results may change with tree size, event rate, number of cells and bin count.
- **No real data.** Nothing here shows the methods work on tumours.

## Ideas for extension
- Re-implement the autoencoder in PyTorch (skeleton in `extension/`), try a denoising or variational version, and tune it fairly against PCA.
- Add whole-genome doubling and breakpoint-based events, and compare more tree methods (minimum evolution, maximum parsimony on segments).
- Test on public real copy-number data and discuss what breaks.
- Study how sensitive the conclusions are to the simulator settings.

## Related work
This sandbox is inspired by questions about cancer evolution and chromosomal instability studied in the computational cancer biology community. It is an independent learning exercise and is not affiliated with any group.

## License
MIT
