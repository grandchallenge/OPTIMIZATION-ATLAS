"""opt_autopsy — JAX / Flax NNX empirical optimization telemetry for GCL-OPT-2026."""

from opt_autopsy.noise_scale import (
    NoiseScaleEstimate,
    estimate_noise_scale,
    estimate_noise_scale_from_gradients,
)
from opt_autopsy.spectral_lanczos import (
    LanczosSpectrum,
    exact_hessian_eigenvalues,
    lanczos_top_eigenvalues,
)

__all__ = [
    "LanczosSpectrum",
    "NoiseScaleEstimate",
    "exact_hessian_eigenvalues",
    "lanczos_top_eigenvalues",
    "estimate_noise_scale",
    "estimate_noise_scale_from_gradients",
]
