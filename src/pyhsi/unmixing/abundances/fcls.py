import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


@jax.jit(static_argnames="max_iter")
def fcls(
    endmembers: Float[Array, "NEndmembers Bands"], cube: Float[Array, "Pixels Bands"], max_iter=1000
) -> Float[Array, "Pixels NEndmembers"]:
    A = endmembers.T
    b = cube.T

    # Using FISTA algorithm
    AtA = A.T @ A

    Lipf = jnp.linalg.eigvalsh(AtA)[-1]

    def fx_jacobian(x):
        return A.T @ (A @ x - b)

    def pl(y):
        new_y = y - (1.0 / Lipf) * fx_jacobian(y)

        # Simplex projection step
        # source: https://arxiv.org/pdf/1309.1541
        sort_v = jnp.sort(new_y, axis=0, descending=True)  #  PxN
        cumsum_v = jnp.cumsum(sort_v, axis=0)  # PxN
        j = jnp.arange(1, cumsum_v.shape[0] + 1, dtype=y.dtype)[:, None]  # P
        mj = sort_v + (1 - cumsum_v) / j
        rho = jnp.sum(mj > 0, axis=0)  # shape (N,), values in 1..P
        c_rho = jnp.take_along_axis(cumsum_v, (rho - 1)[None, :], axis=0)[0]
        lam = (1 - c_rho) / rho

        return jnp.maximum(new_y + lam, 0)

    def loop_body(_, state):
        xk, yk, tk = state

        xk_1 = pl(yk)
        tk_1 = (1.0 + jnp.sqrt(1 + 4 * tk * tk)) / 2.0
        yk_1 = xk_1 + ((tk - 1) / tk_1) * (xk_1 - xk)

        return xk_1, yk_1, tk_1

    x0 = jnp.linalg.solve(AtA, A.T @ b)
    t0 = jnp.asarray(1.0, dtype=A.dtype)

    xk, _, _ = jax.lax.fori_loop(0, max_iter, loop_body, (x0, x0, t0))
    return xk.T
