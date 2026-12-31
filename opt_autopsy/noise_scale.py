"""Empirical gradient noise scale (B_simple) and critical batch size (B_crit) estimator.

Implements the unbiased McCandlish et al. (2018) estimator across mini-batches:
    S_b = (1 / (M - 1)) * sum_{i=1}^M ||g_i - g_bar||^2
    tr(Sigma) = b * S_b
    ||grad f||^2_unbiased = max(||g_bar||^2 - S_b / M, eps)
    B_simple = tr(Sigma) / ||grad f||^2_unbiased
and optional curvature-weighted B_noise = tr(H Sigma) / (g^T H g) via matrix-free HVP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from flax import nnx

from opt_autopsy.spectral_lanczos import _build_flat_loss_and_hvp


@dataclass(frozen=True)
class NoiseScaleEstimate:
    """Empirical gradient noise scale and critical batch size diagnostics."""

    b_simple: float
    b_crit: float
    b_noise_hessian: float | None
    grad_noise_trace: float
    grad_norm_sq_unbiased: float
    grad_norm_sq_raw: float
    signal_to_noise_at_microbatch: float
    microbatch_size: int
    num_microbatches: int
    unbiased_clamped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "b_simple": float(self.b_simple),
            "b_crit": float(self.b_crit),
            "b_noise_hessian": None if self.b_noise_hessian is None else float(self.b_noise_hessian),
            "grad_noise_trace": float(self.grad_noise_trace),
            "grad_norm_sq_unbiased": float(self.grad_norm_sq_unbiased),
            "grad_norm_sq_raw": float(self.grad_norm_sq_raw),
            "signal_to_noise_at_microbatch": float(self.signal_to_noise_at_microbatch),
            "microbatch_size": int(self.microbatch_size),
            "num_microbatches": int(self.num_microbatches),
            "unbiased_clamped": bool(self.unbiased_clamped),
        }


def estimate_noise_scale_from_gradients(
    microbatch_grads: np.ndarray | Sequence[np.ndarray],
    microbatch_size: int = 1,
    eps: float = 1e-12,
    hvp_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> NoiseScaleEstimate:
    """Compute unbiased tr(Sigma), ||grad f||^2, B_simple, and B_crit from mini-batch gradients.

    Args:
        microbatch_grads: Array of shape ``(M, d)`` containing ``M >= 2`` independent
            mini-batch gradient vectors, each averaged over ``microbatch_size`` examples.
        microbatch_size: Number of examples ``b`` per mini-batch gradient vector.
        eps: Numerical floor to prevent division by zero near stationary points.
        hvp_fn: Optional matrix-free Hessian-vector product callable ``v -> H v`` to
            compute the exact curvature-weighted ``B_noise = tr(H Sigma) / (g^T H g)``.

    Returns:
        NoiseScaleEstimate dataclass.
    """
    grads = np.asarray(microbatch_grads, dtype=np.float64)
    if grads.ndim != 2:
        raise ValueError(f"Expected 2D array (M, d) of gradients, got shape {grads.shape}")
    m, _ = grads.shape
    if m < 2:
        raise ValueError("Need at least M >= 2 independent mini-batch gradients.")
    if microbatch_size < 1:
        raise ValueError("microbatch_size must be >= 1.")

    g_bar = np.mean(grads, axis=0)
    diffs = grads - g_bar[None, :]
    # Unbiased sample covariance trace at microbatch size b: E[S_b] = tr(Sigma_1) / b
    s_b = float(np.sum(diffs * diffs) / (m - 1))
    tr_sigma = float(microbatch_size * s_b)

    g_norm_sq_raw = float(np.dot(g_bar, g_bar))
    g_norm_sq_unbiased_raw = g_norm_sq_raw - s_b / m
    unbiased_clamped = g_norm_sq_unbiased_raw <= eps
    g_norm_sq_unbiased = float(max(g_norm_sq_unbiased_raw, eps))

    b_simple = float(tr_sigma / g_norm_sq_unbiased)
    snr_micro = float(g_norm_sq_unbiased / max(s_b, eps))

    b_noise_hessian: float | None = None
    if hvp_fn is not None:
        # Unbiased quadratic form estimators:
        # E[(g_i - g_bar)^T H (g_i - g_bar)] = ((M - 1) / M) tr(H Sigma_b)
        tr_h_sigma_b = 0.0
        for i in range(m):
            di = diffs[i]
            h_di = np.asarray(hvp_fn(di), dtype=np.float64)
            tr_h_sigma_b += float(np.dot(di, h_di))
        tr_h_sigma_b /= (m - 1)
        tr_h_sigma = float(microbatch_size * tr_h_sigma_b)

        h_gbar = np.asarray(hvp_fn(g_bar), dtype=np.float64)
        g_h_g_unbiased = float(np.dot(g_bar, h_gbar)) - tr_h_sigma_b / m
        if g_h_g_unbiased > eps and tr_h_sigma >= 0.0:
            b_noise_hessian = float(tr_h_sigma / g_h_g_unbiased)

    # B_crit equals B_noise when positive-curvature HVP is available, else B_simple.
    b_crit = b_noise_hessian if (b_noise_hessian is not None and b_noise_hessian > 0.0) else b_simple

    return NoiseScaleEstimate(
        b_simple=b_simple,
        b_crit=b_crit,
        b_noise_hessian=b_noise_hessian,
        grad_noise_trace=tr_sigma,
        grad_norm_sq_unbiased=g_norm_sq_unbiased,
        grad_norm_sq_raw=g_norm_sq_raw,
        signal_to_noise_at_microbatch=snr_micro,
        microbatch_size=int(microbatch_size),
        num_microbatches=int(m),
        unbiased_clamped=unbiased_clamped,
    )


def estimate_noise_scale(
    model: nnx.Module,
    loss_fn: Callable[[nnx.Module, Any], jax.Array],
    microbatches: Sequence[Any],
    microbatch_size: int,
    compute_hessian_weighted: bool = False,
    hessian_batch: Any | None = None,
) -> NoiseScaleEstimate:
    """Estimate B_simple and B_crit for a Flax NNX module across a sequence of mini-batches.

    Args:
        model: Flax NNX module.
        loss_fn: Pure callable ``loss_fn(model, batch) -> scalar``.
        microbatches: Sequence of ``M >= 2`` independent mini-batches, each of size
            ``microbatch_size``.
        microbatch_size: Number of examples per microbatch.
        compute_hessian_weighted: If True, also compute ``B_noise = tr(H Sigma) / (g^T H g)``.
        hessian_batch: Batch used for HVP when ``compute_hessian_weighted=True`` (defaults to
            ``microbatches[0]``).

    Returns:
        NoiseScaleEstimate dataclass.
    """
    if len(microbatches) < 2:
        raise ValueError("microbatches must contain at least 2 batches.")

    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    flat_params, unravel_fn = jax.flatten_util.ravel_pytree(params)

    def flat_loss_for_batch(flat_w: jax.Array, batch: Any) -> jax.Array:
        merged = nnx.merge(graphdef, unravel_fn(flat_w), rest)
        return jnp.asarray(loss_fn(merged, batch), dtype=flat_w.dtype)

    grad_fn = jax.jit(jax.grad(flat_loss_for_batch, argnums=0))

    grads = []
    for mb in microbatches:
        g = np.asarray(grad_fn(flat_params, mb), dtype=np.float64)
        grads.append(g)

    hvp_np: Callable[[np.ndarray], np.ndarray] | None = None
    if compute_hessian_weighted:
        h_batch = microbatches[0] if hessian_batch is None else hessian_batch
        fp, _, hvp_jax = _build_flat_loss_and_hvp(model, loss_fn, h_batch)
        hvp_np = lambda v: np.asarray(hvp_jax(jnp.asarray(v, dtype=fp.dtype)), dtype=np.float64)

    return estimate_noise_scale_from_gradients(
        np.stack(grads, axis=0),
        microbatch_size=microbatch_size,
        hvp_fn=hvp_np,
    )
