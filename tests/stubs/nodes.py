"""Stub of ComfyUI's nodes.py: VAE Decode, as upstream (Geiru Join Clips decodes the saved latents with it)."""


class VAEDecode:
    def decode(self, vae, samples):
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]

        images = vae.decode(latent)
        if len(images.shape) == 5:  # Combine batches
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images, )
