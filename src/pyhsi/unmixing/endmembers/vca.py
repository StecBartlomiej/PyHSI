from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from pyhsi.transforms import pca


@partial(jax.jit, static_argnames="n_endmembers")
def snr_estimation(cube: Float[Array, "Pixels Bands"], n_endmembers: int) -> Float[Array, ""]:
    N_pixels, bands = cube.shape

    # Measure how much the signal differs after projecting to subspace
    # Notes to paper “Vertex Component Analysis: A Fast Algorithm to Unmix Hyperspectral Data":
    # r - L band vector
    # R - LxN_pixel matrix
    # E[] - expected value (mean)
    # Pr = E[r.T @ r] = tr(cube @ cube.T) / N_pixels = trace(cube.T @ cube) / N_pixel
    # Ud - projection matrix from SVD(R @ R.T / N_pixel)
    # xp = cube @ Ud[:, :n_endmembers]
    # Prp = E[xp.T @ xp]

    gram_cube = cube.T @ cube

    # TODO: there is some optimization by using eignevalues
    Ud, _, _ = jnp.linalg.svd(gram_cube / N_pixels, hermitian=True)
    xp = cube @ Ud[:, :n_endmembers]  # pixels x n_endmembers

    # trace(x.T @ x) == trace(x @ x.T) so we can change the order
    Pr = jnp.trace(gram_cube) / N_pixels
    Prp = jnp.trace(xp.T @ xp) / N_pixels

    Pr_scaling = n_endmembers / bands
    snr = 10.0 * jnp.log10((Prp - Pr * Pr_scaling) / (Pr - Prp))
    return snr


@partial(jax.jit, static_argnames="n_endmembers")
def transform(
    cube: Float[Array, "Pixels Bands"], n_endmembers: int
) -> tuple[Float[Array, "Endmembers Bands"], Int[Array, " Endmembers"]]:
    if not (1 < n_endmembers < cube.shape[-1]):
        raise ValueError(
            "Number of endmembers must be positive number"
            f"and less then bands in the cube, got {n_endmembers}"
        )
    N_pixels, Bands = cube.shape

    # TODO: merge the methods to use only one svd
    snr = snr_estimation(cube, n_endmembers)

    snr_threshold = 15 + 10 * jnp.log10(n_endmembers)

    def high_snr():
        svd_input = cube.T @ cube / N_pixels
        U, _, _ = jnp.linalg.svd(svd_input, hermitian=True)
        Ud = U[:, :n_endmembers]
        X = cube @ Ud  # pixels x n_endmembers
        u = X.mean(axis=0)
        Y = X / (X @ u)[:, None]  # pixels x n_endmembers
        offset = jnp.zeros([1, Bands])
        return Y, Ud, offset

    def low_snr():
        r_mean = cube.mean(axis=0)[:, None].T  # Bands x 1

        pca_state = pca.fit(cube, n_endmembers - 1, method="cov")
        U = pca_state.components
        U_padd = jnp.concat([U, jnp.zeros([1, Bands])], axis=0)
        X = pca.transform(pca_state, cube)  # pixels x d

        c = jnp.max(jnp.linalg.norm(X, axis=-1))
        C = jnp.full((N_pixels, 1), c)
        Y = jnp.concatenate([X, C], axis=1)  # pixel x n_endmembers
        return Y, U_padd.T, r_mean

    Y, Ud, offset = jax.lax.cond(snr > snr_threshold, high_snr, low_snr)

    p = n_endmembers

    key = jax.random.key(1234)
    zero_mean = jnp.zeros(p)
    covariance = jnp.eye(p, p)

    state_zero = (jnp.zeros([p, p]).at[-1, 0].set(1), jnp.zeros(p, dtype=jnp.int32))
    w_all = jax.random.multivariate_normal(key, zero_mean, covariance, shape=[p])  # p x p

    def func_loop(idx, state):
        w = w_all[idx, :]
        A, indices = state

        vec = (jnp.eye(p, p) - A @ jnp.linalg.pinv(A)) @ w
        vec_norm = jnp.linalg.norm(vec)

        f = vec / vec_norm  # p x 1

        v = Y @ f  # pixels x 1
        argmax = jnp.argmax(jnp.abs(v), axis=0)

        A = A.at[:, idx].set(Y[argmax, :])
        indices = indices.at[idx].set(argmax)
        return (A, indices)

    _, idx_endmembers = jax.lax.fori_loop(0, p, func_loop, state_zero)
    M_endmembers = (cube[idx_endmembers] - offset) @ Ud @ Ud.T + offset
    return M_endmembers, idx_endmembers
