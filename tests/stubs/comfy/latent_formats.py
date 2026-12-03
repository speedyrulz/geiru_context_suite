"""Stub of comfy.latent_formats.MiniMaxH3Video: 24 channels, deterministic latent -> RGB factors."""


class MiniMaxH3Video:
    latent_channels = 24
    latent_rgb_factors = [[((c * 7 + k * 3) % 11 - 5) / 50.0 for k in range(3)] for c in range(24)]
    latent_rgb_factors_bias = [0.0, 0.0, 0.0]
