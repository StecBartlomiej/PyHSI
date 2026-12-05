from functools import partial
from typing import Literal, NamedTuple, assert_never

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Num


class PCAState(NamedTuple):
    mean: Float[Array, " bands"]
    components: Float[Array, "k bands"]
    explained_variance: Float[Array, " k"]
    explained_variance_ratio: Float[Array, " k"]


@partial(jax.jit, static_argnames=("k", "method"))
def fit(X: Num[Array, "pixels bands"], k: int, method: Literal["cov", "svd"] = "cov") -> PCAState:
    max_k = min(X.shape)  # min(pixels, bands)
    if not 1 <= k <= max_k:
        raise ValueError(
            f"k must be in [1, {max_k}], got {k}, when pixels={X.shape[0]} bands={X.shape[1]}"
        )

    if method == "cov":
        return _cov_fit(X, k)
    elif method == "svd":
        return _svd_fit(X, k)
    else:
        assert_never(method)  # pyright: ignore[reportUnreachable]


def _cov_fit(X: Num[Array, "pixels bands"], k: int) -> PCAState:
    mean = jnp.mean(X, axis=0)
    cov = jnp.cov(X, rowvar=False)  # (bands, bands), divides by N-1

    # eigvals ascending order -> reverse
    eigvals, eigvecs = jnp.linalg.eigh(cov)
    eigvals = jnp.maximum(eigvals[::-1], 0.0)  # clamp tiny negatives, eigvals must be nonnegative
    eigvecs = eigvecs[:, ::-1]

    components = eigvecs[:, :k].T  # (k, bands)

    # Deterministic sign convention - choose the sign of the biggest eigenvalue
    max_idx = jnp.argmax(jnp.abs(components), axis=1)
    signs = jnp.sign(components[jnp.arange(k), max_idx])
    components = components * signs[:, None]

    explained_variance = eigvals[:k]
    explained_variance_ratio = explained_variance / jnp.sum(eigvals)

    return PCAState(mean, components, explained_variance, explained_variance_ratio)


def _svd_fit(X: Num[Array, "pixels bands"], k: int) -> PCAState:
    mean = jnp.mean(X, axis=0)
    _, s, Vt = jnp.linalg.svd(X - mean, full_matrices=False)

    components = Vt[:k]  # (k, bands)

    # Deterministic sign convention - choose the sign of the biggest eigenvalue
    max_idx = jnp.argmax(jnp.abs(components), axis=1)
    signs = jnp.sign(components[jnp.arange(k), max_idx])
    components = components * signs[:, None]

    sk = s[:k]
    sk2 = sk * sk
    N = X.shape[0]
    explained_variance = sk2 / (N - 1)
    explained_variance_ratio = sk2 / jnp.sum(s * s)

    return PCAState(mean, components, explained_variance, explained_variance_ratio)


@jax.jit
def transform(state: PCAState, X: Num[Array, "pixels bands"]) -> Float[Array, "pixels k"]:
    return (X - state.mean) @ state.components.T


@jax.jit
def inverse_transform(state: PCAState, Z: Float[Array, "pixels k"]) -> Float[Array, "pixels bands"]:
    return Z @ state.components + state.mean


@jax.jit
def fit_transform(
    X: Num[Array, "pixels bands"], k: int, method: Literal["cov", "svd"] = "cov"
) -> tuple[Float[Array, "pixels k"], PCAState]:
    state = fit(X, k=k, method=method)
    Xk = transform(state, X)
    return Xk, state
