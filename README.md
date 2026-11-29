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
> Fill this in with **your own** numbers and figures from `results/` after you run the experiments, and describe what you see in your own words. Report the noise levels, the number of replicates and the spread (standard deviation), not only the means.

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
