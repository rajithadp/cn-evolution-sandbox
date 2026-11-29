"""SKELETON, NOT TESTED. Your task: complete and test this PyTorch autoencoder.

Goal: learn a low-dimensional embedding of copy-number profiles and compare it
fairly with PCA (see cnsim/embed.py and run_experiments.py for the evaluation).

Suggested steps:
1. Standardise X as in cnsim/embed.py.
2. Define an encoder (input -> hidden -> k) and a decoder (k -> hidden -> input).
3. Train with the mean squared error and Adam; hold out some cells to monitor overfitting.
4. Extract the k-dimensional latent codes and run cluster_ari() on them.
5. Try a denoising version (add noise to the input, reconstruct the clean profile).
6. Compare against PCA across noise levels with several random seeds.
"""
# import torch
# from torch import nn
#
# class AutoEncoder(nn.Module):
#     def __init__(self, n_in, k, hidden=64):
#         super().__init__()
#         # TODO: define self.encoder and self.decoder
#         ...
#
#     def forward(self, x):
#         # TODO: return reconstruction and latent code
#         ...
#
# def train(model, X, epochs=200, lr=1e-3):
#     # TODO: training loop with Adam and MSE loss
#     ...
