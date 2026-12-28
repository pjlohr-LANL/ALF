"""Random directions for training HIPPYNN on full Hessians.

PyTorch is imported here rather than in :mod:`alframework.ml_interfaces.hippynn.hessian`, which also checks settings
before a worker has chosen its device. Checkpoints trained on full Hessians name this module.
"""

import torch


class GaussianDirections(torch.nn.Module):
    """One unnormalized Gaussian direction per frame, zero on padded atoms.

    E[v vᵀ] = I, as for the stored probes of :mod:`alframework.qm_interfaces.hessian_labels`, so the products H·v of
    both label forms have the same scale at any number of atoms. HIPPYNN's ``HVPVector`` gives unit vectors, whose
    products are smaller by √(3N).
    """

    def forward(self, positions, nonblank):
        return torch.randn_like(positions) * nonblank.unsqueeze(-1)
