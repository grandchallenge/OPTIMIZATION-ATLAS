"""Matrix-free Hessian-vector product (HVP) Lanczos spectral estimator for Flax NNX modules.

Computes top-k Hessian eigenvalues (lambda_max / local sharpness L_k, top-k Ritz spectrum,
and effective condition spread) using forward-over-reverse AD and full reorthogonalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from flax import nnx


@dataclass(frozen=True)
class LanczosSpectrum:
    """Spectral summary returned by matrix-free HVP Lanczos tridiagonalization."""

    top_eigenvalues: list[float]
    lambda_max: float
    lambda_min_est: float
    effective_condition_spread: float
    ritz_values: list[float]
    param_dim: int
    num_iters: int
    hvp_evals: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_eigenvalues": list(self.top_eigenvalues),
            "lambda_max": float(self.lambda_max),
            "lambda_min_est": float(self.lambda_min_est),
            "effective_condition_spread": float(self.effective_condition_spread),
            "ritz_values": list(self.ritz_values),
            "param_dim": int(self.param_dim),
            "num_iters": int(self.num_iters),
            "hvp_evals": int(self.hvp_evals),
        }


def _build_flat_loss_and_hvp(
    model: nnx.Module,
    loss_fn: Callable[[nnx.Module, Any], jax.Array],
    batch: Any,
) -> tuple[jax.Array, Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    """Flatten trainable nnx.Param leaves and return (flat_params, flat_loss_fn, hvp_fn)."""
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    flat_params, unravel_fn = jax.flatten_util.ravel_pytree(params)

    def flat_loss(flat_w: jax.Array) -> jax.Array:
        merged = nnx.merge(graphdef, unravel_fn(flat_w), rest)
        val = loss_fn(merged, batch)
        return jnp.asarray(val, dtype=flat_w.dtype)

    grad_fn = jax.grad(flat_loss)

    @jax.jit
    def hvp_fn(v: jax.Array) -> jax.Array:
        _, hv = jax.jvp(grad_fn, (flat_params,), (v,))
        return hv

    return flat_params, flat_loss, hvp_fn


def lanczos_top_eigenvalues(
    model: nnx.Module,
    loss_fn: Callable[[nnx.Module, Any], jax.Array],
    batch: Any,
    top_k: int = 5,
    num_iters: int = 32,
    seed: int = 0,
    breakdown_tol: float = 1e-10,
) -> LanczosSpectrum:
    """Estimate top-k Hessian eigenvalues via matrix-free HVP Lanczos with full reorthogonalization.

    Args:
        model: Arbitrary Flax NNX module.
        loss_fn: Pure callable ``loss_fn(model, batch) -> scalar``.
        batch: Input batch passed to ``loss_fn``.
        top_k: Number of leading eigenvalues to report.
        num_iters: Krylov subspace dimension (clamped to ``param_dim``).
        seed: Deterministic PRNG seed for initial unit vector.
        breakdown_tol: Subdiagonal norm threshold triggering an orthogonal restart.

    Returns:
        LanczosSpectrum containing ``lambda_max``, ``top_eigenvalues``, and
        ``effective_condition_spread``.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if num_iters < 1:
        raise ValueError("num_iters must be >= 1")

    flat_params, _, hvp_fn = _build_flat_loss_and_hvp(model, loss_fn, batch)
    dim = int(flat_params.shape[0])
    if dim == 0:
        raise ValueError("Model has zero trainable nnx.Param elements.")

    m = min(int(num_iters), dim)
    rng = np.random.default_rng(seed)

    # Maintain Krylov basis in float64 on host for numerically rock-solid reorthogonalization
    # while running HVP evaluations in the model's native JAX dtype.
    q_basis: list[np.ndarray] = []
    alphas: list[float] = []
    betas: list[float] = []

    q = rng.standard_normal(dim).astype(np.float64)
    q /= np.linalg.norm(q)

    hvp_evals = 0
    for j in range(m):
        q_basis.append(q)
        w = np.asarray(hvp_fn(jnp.asarray(q, dtype=flat_params.dtype)), dtype=np.float64)
        hvp_evals += 1

        if j > 0:
            w = w - betas[j - 1] * q_basis[j - 1]

        alpha_j = float(np.dot(q, w))
        alphas.append(alpha_j)
        w = w - alpha_j * q

        # Double-pass modified Gram-Schmidt (Parlett-Scott full reorthogonalization)
        for _ in range(2):
            for prev_q in q_basis:
                w = w - float(np.dot(prev_q, w)) * prev_q

        beta_j = float(np.linalg.norm(w))
        if j < m - 1:
            if beta_j <= breakdown_tol:
                # Invariant Krylov subspace reached; attempt orthogonal restart if dim allows.
                betas.append(0.0)
                restarted = False
                for _ in range(8):
                    cand = rng.standard_normal(dim).astype(np.float64)
                    for prev_q in q_basis:
                        cand = cand - float(np.dot(prev_q, cand)) * prev_q
                    nrm = float(np.linalg.norm(cand))
                    if nrm > breakdown_tol:
                        q = cand / nrm
                        restarted = True
                        break
                if not restarted:
                    betas.pop()
                    break
            else:
                betas.append(beta_j)
                q = w / beta_j

    actual_m = len(alphas)
    tridiag = np.diag(np.asarray(alphas, dtype=np.float64))
    if actual_m > 1:
        off = np.asarray(betas[: actual_m - 1], dtype=np.float64)
        tridiag += np.diag(off, k=1) + np.diag(off, k=-1)

    eigvals = np.linalg.eigvalsh(tridiag)
    ritz_desc = [float(v) for v in eigvals[::-1]]

    k_eff = min(top_k, len(ritz_desc))
    top_eigs = ritz_desc[:k_eff]
    lambda_max = top_eigs[0]
    lambda_min_est = ritz_desc[-1]

    # Effective condition spread: ratio of lambda_max to smallest positive eigenvalue
    # among top-k (or positive Ritz floor when lambda_max > 0).
    pos_top = [v for v in top_eigs if v > 1e-12]
    if lambda_max > 1e-12 and len(pos_top) >= 2:
        spread = float(lambda_max / pos_top[-1])
    elif lambda_max > 1e-12:
        pos_all = [v for v in ritz_desc if v > 1e-12]
        spread = float(lambda_max / pos_all[-1]) if pos_all else 1.0
    else:
        spread = 1.0

    return LanczosSpectrum(
        top_eigenvalues=top_eigs,
        lambda_max=float(lambda_max),
        lambda_min_est=float(lambda_min_est),
        effective_condition_spread=float(spread),
        ritz_values=ritz_desc,
        param_dim=dim,
        num_iters=actual_m,
        hvp_evals=hvp_evals,
    )


def exact_hessian_eigenvalues(
    model: nnx.Module,
    loss_fn: Callable[[nnx.Module, Any], jax.Array],
    batch: Any,
) -> np.ndarray:
    """Compute exact dense Hessian eigenvalues (sorted descending) for small Flax NNX models."""
    flat_params, flat_loss, _ = _build_flat_loss_and_hvp(model, loss_fn, batch)
    hess = np.asarray(jax.hessian(flat_loss)(flat_params), dtype=np.float64)
    hess_sym = 0.5 * (hess + hess.T)
    eigvals = np.linalg.eigvalsh(hess_sym)
    return eigvals[::-1]
