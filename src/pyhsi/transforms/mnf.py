from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array, Float, Num


class MNFState(NamedTuple):
    mean: Float[Array, " bands"]
    components: Float[Array, "k bands"]
    inverse_components: Float[Array, "k bands"]
    explained_variance: Float[Array, " k"]
    explained_variance_ratio: Float[Array, " k"]


@partial(jax.jit, static_argnames="k")
def fit(
    X: Num[Array, "pixels bands"],
    noise_cov: Float[Array, "bands bands"],
    k: int,
    eps: float = 1e-6,
) -> MNFState:
    max_k = min(X.shape)  # min(pixels, bands)
    if not 1 <= k <= max_k:
        raise ValueError(
            f"k must be in [1, {max_k}], got {k}, when pixels={X.shape[0]} bands={X.shape[1]}"
        )

    n_bands = X.shape[1]
    mean = jnp.mean(X, axis=0)
    cov = jnp.cov(X, rowvar=False)

    # Regularize relative to the average noise variance, so eps is independent of the data scale
    ridge = eps * jnp.trace(noise_cov) / n_bands
    L = jnp.linalg.cholesky(noise_cov + ridge * jnp.eye(n_bands))  # noise_cov = L @ L.T

    # Noise whitening: L^-1 @ cov @ L^-T
    half_whitened = solve_triangular(L, cov, lower=True)
    whitened_cov = solve_triangular(L, half_whitened.T, lower=True)

    # eigvals ascending order -> reverse
    eigvals, eigvecs = jnp.linalg.eigh(whitened_cov)
    eigvals = jnp.maximum(eigvals[::-1], 0.0)  # clamp tiny negatives, eigvals must be nonnegative
    eigvecs = eigvecs[:, ::-1][:, :k]  # (bands, k)

    components = solve_triangular(L, eigvecs, lower=True, trans="T").T  # (k, bands)
    inverse_components = eigvecs.T @ L.T  # (k, bands)

    # Deterministic sign convention - make the largest absolute entry of each component positive
    max_idx = jnp.argmax(jnp.abs(components), axis=1)
    signs = jnp.sign(components[jnp.arange(k), max_idx])
    components = components * signs[:, None]
    inverse_components = inverse_components * signs[:, None]

    explained_variance = eigvals[:k]
    explained_variance_ratio = explained_variance / jnp.sum(eigvals)

    return MNFState(
        mean, components, inverse_components, explained_variance, explained_variance_ratio
    )


@jax.jit
def transform(state: MNFState, X: Num[Array, "pixels bands"]) -> Float[Array, "pixels k"]:
    return (X - state.mean) @ state.components.T


@jax.jit
def inverse_transform(state: MNFState, Z: Float[Array, "pixels k"]) -> Float[Array, "pixels bands"]:
    return Z @ state.inverse_components + state.mean
