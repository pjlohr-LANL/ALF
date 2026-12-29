"""Reproducible Cartesian probes shared across uncertainty estimators. PyTorch is imported only on use."""


def gaussian_probes(count, n_atoms, *, seed, device, dtype):
    """Draw independent standard normal probes of shape [count, n_atoms, 3] on the CPU.

    Leave the directions unnormalized so E[v vᵀ] = I, as in Hutchinson estimation and Projected Hessian Learning.
    """
    import torch

    generator = torch.Generator(device="cpu").manual_seed(int(seed) & ((1 << 63) - 1))
    probes = torch.randn(count, n_atoms, 3, generator=generator, dtype=torch.float64)
    return probes.to(dtype=dtype).to(device)
