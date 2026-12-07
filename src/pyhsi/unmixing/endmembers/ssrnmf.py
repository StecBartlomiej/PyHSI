import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from pyhsi.unmixing.abundances import fcls
from pyhsi.unmixing.endmembers import vca

# Based on chapter in the book
# Book: "Advances in Hyperspectral Image Processing Techniques"
# Chapter: "Spectral-Spatial Robust Nonnegative Matrix Factorization for Hyperspectral Unmixing"


@jax.jit(static_argnames=["n_endmembers"])
def _init(
    cube: Float[Array, "Pixel Bands"], n_endmembers: int
) -> tuple[Float[Array, "N_endmembers Bands"], Float[Array, "Pixel N_endmembers"]]:
    W_endmembers, _ = vca.transform(cube, n_endmembers)  # N_endmembers x Bands
    H_abudnaces = fcls.fcls(W_endmembers, cube)  # N x N_endmembers
    return W_endmembers, H_abudnaces


@jax.jit(static_argnames=["n_endmembers", "max_iter"])
def run(
    cube: Float[Array, "Pixel Bands"],
    n_endmembers: int,
    max_iter: int = 8000,
    tol: float = 1e-5,
) -> tuple[Float[Array, "N_endmembers Bands"], Float[Array, "Pixel N_endmembers"]]:
    W_endmembers_init, H_abudnaces_init = _init(cube, n_endmembers)

    X = cube.T
    W = W_endmembers_init.T  # Bands x N_endmembers
    H = H_abudnaces_init.T  # N_endmembers x Pixels

    eps = 1e-12

    W_lp = W * (X @ H.T) / (W @ H @ H.T + eps)
    H_lp = H * (W_lp.T @ X) / (W_lp.T @ W_lp @ H + eps)

    W = W_lp
    H = H_lp

    # Residues
    rn = jnp.linalg.norm(X - W @ H, axis=0)  # N_pixels
    rl = jnp.linalg.norm(X - W @ H, axis=1)  # Bands

    # Median
    ca = jnp.median(rn)
    cb = jnp.median(rl)

    n_pixel, bands = cube.shape

    order_pixel = jnp.argsort(rn)
    order_band = jnp.argsort(rl)

    idx_pixel_1 = order_pixel[: n_pixel // 2]
    idx_pixel_2 = order_pixel[n_pixel // 2 :]

    idx_band_1 = order_band[: bands // 2]
    idx_band_2 = order_band[bands // 2 :]

    # 7. Create Xr
    X11 = X[jnp.ix_(idx_band_1, idx_pixel_1)]
    X12 = X[jnp.ix_(idx_band_1, idx_pixel_2)]
    X21 = X[jnp.ix_(idx_band_2, idx_pixel_1)]
    X22 = X[jnp.ix_(idx_band_2, idx_pixel_2)]
    # Xr = np.block([
    #     [X11, X12],
    #     [X21, X22]
    #     ])

    # 8. Split the global W, H so that column k is the same endmember in every block
    sW1 = W[idx_band_1]
    sW2 = W[idx_band_2]
    sH1 = H[:, idx_pixel_1]
    sH2 = H[:, idx_pixel_2]

    x_da = jnp.vstack((X12, X22))
    x_db = jnp.hstack((X21, X22))

    init_state = (sW1, sH1, sW2, sH2)

    def loop_func(idx, state):
        W1, H1, W2, H2 = state

        W = jnp.vstack((W1, W2))  # Bands x K
        H = jnp.hstack((H1, H2))  # K x Pixels

        # Using da as a vector form '*' instead of matrix '@'
        da = 1 / (jnp.linalg.norm(x_da - W @ H2, axis=0) + eps)  # (p2,)  diag of Da
        db = 1 / (jnp.linalg.norm(x_db - W2 @ H, axis=1) + eps)  # (b2,)  diag of Db

        H2da = H2 * da  # H2 @ Da
        H1H1t = H1 @ H1.T
        H2H2t = H2 @ H2.T
        H2DaH2t = H2da @ H2.T  # H2 @ Da @ H2.T
        HHt = H1H1t + H2H2t  # H @ H.T

        # New W1
        num_W1 = 2 * X11 @ H1.T + X12 @ H2.T + ca * X12 @ H2da.T
        denom_W1 = W1 @ (2 * H1H1t + H2H2t + ca * H2DaH2t) + eps
        W1n = W1 * (num_W1 / denom_W1)

        # new W2
        num_W2 = X21 @ H1.T + ca * X22 @ H2da.T + cb * db[:, None] * (x_db @ H.T)
        denom_W2 = W2 @ (H1H1t + ca * H2DaH2t) + cb * db[:, None] * (W2 @ HHt) + eps
        W2n = W2 * (num_W2 / denom_W2)

        W2db = db[:, None] * W2n  # Db @ W2n
        G1 = W1n.T @ W1n
        G2 = W2n.T @ W2n
        G2db = W2db.T @ W2n  # W2n.T @ Db @ W2n

        # new H1
        num_H1 = 2 * W1n.T @ X11 + W2n.T @ X21 + cb * W2db.T @ X21
        denom_H1 = (2 * G1 + G2 + cb * G2db) @ H1 + eps
        H1n = H1 * (num_H1 / denom_H1)

        # new H2
        W1tX12 = W1n.T @ X12
        W2tX22 = W2n.T @ X22
        num_H2 = ca * (W1tX12 + W2tX22) * da + W1tX12 + cb * W2db.T @ X22
        denom_H2 = ca * ((G1 + G2) @ H2) * da + G1 @ H2 + cb * G2db @ H2 + eps
        H2n = H2 * (num_H2 / denom_H2)

        return W1n, H1n, W2n, H2n

    def cond_fun(carry):
        i, rel_change, _ = carry
        return (i < max_iter) & (rel_change > tol)

    def body_fun(carry):
        i, _, state = carry
        new_state = loop_func(i, state)
        diff = sum(jnp.sum((n - o) ** 2) for n, o in zip(new_state, state, strict=True))
        norm = sum(jnp.sum(o**2) for o in state)
        return i + 1, jnp.sqrt(diff / (norm + eps)), new_state

    init = (jnp.array(0), jnp.array(jnp.inf, dtype=cube.dtype), init_state)
    _, _, (W1, H1, W2, H2) = jax.lax.while_loop(cond_fun, body_fun, init)

    result_W = jnp.zeros((bands, n_endmembers), dtype=W1.dtype)  # Bands x N_endmembers
    result_H = jnp.zeros((n_endmembers, n_pixel), dtype=H1.dtype)  # N_endmembers x Pixels

    result_W = result_W.at[idx_band_1, :].set(W1)
    result_W = result_W.at[idx_band_2, :].set(W2)

    result_H = result_H.at[:, idx_pixel_1].set(H1)
    result_H = result_H.at[:, idx_pixel_2].set(H2)
    return result_W.T, result_H.T
