"""PyTorch autoencoder for copy-number profiles.

Mirrors the scikit-learn MLPRegressor autoencoder in cnsim/embed.py:

- architecture: input -> hidden(64) -> k -> hidden(64) -> output, ReLU
- training: full-batch Adam (lr=1e-3), MSE loss, 1000 epochs
- input: StandardScaler applied as in the sklearn version
- output: k-dimensional bottleneck activations with ReLU, same as sklearn

The only deliberate difference is the framework (PyTorch vs scikit-learn),
so the AE-vs-PCA comparison is fair and AE-vs-AE is a framework check, not
a tuning contest.

Optional denoising is available via denoise_sigma > 0 (input is noised during
training, reconstruction is of the clean profile). Off by default so the
sklearn and PyTorch runs stay directly comparable.
"""
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler


class _AE(nn.Module):
    def __init__(self, n_in: int, k: int, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, k),
        )
        self.decoder = nn.Sequential(
            nn.Linear(k, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_in),
        )
        self.latent_relu = nn.ReLU()

    def forward(self, x):
        z = self.latent_relu(self.encoder(x))
        recon = self.decoder(z)
        return recon, z


def torch_ae_embed(
    X: np.ndarray,
    k: int,
    hidden: int = 64,
    seed: int = 0,
    epochs: int = 1000,
    lr: float = 1e-3,
    denoise_sigma: float = 0.0,
) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    Xs = StandardScaler().fit_transform(X).astype(np.float32)
    Xt = torch.from_numpy(Xs)

    model = _AE(n_in=Xs.shape[1], k=k, hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        if denoise_sigma > 0:
            noise = torch.from_numpy(
                rng.normal(0, denoise_sigma, size=Xt.shape).astype(np.float32)
            )
            inp = Xt + noise
        else:
            inp = Xt
        recon, _ = model(inp)
        loss = loss_fn(recon, Xt)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, Z = model(Xt)
    return Z.numpy()
