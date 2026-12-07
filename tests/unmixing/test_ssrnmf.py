import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyhsi.unmixing.endmembers import ssrnmf

N_PIXELS, N_BANDS, N_ENDMEMBERS = 200, 30, 3
MAX_ITER = 200


@pytest.fixture
def endmembers():
    return jax.random.uniform(jax.random.key(0), (N_ENDMEMBERS, N_BANDS))


@pytest.fixture
def cube(endmembers):
    """Noisy linear mixtures with the pure pixels at indices 0..N_ENDMEMBERS-1."""
    abundances = jax.random.dirichlet(jax.random.key(1), jnp.ones(N_ENDMEMBERS), (N_PIXELS,))
    abundances = abundances.at[:N_ENDMEMBERS].set(jnp.eye(N_ENDMEMBERS))
    noise = 1e-3 * jax.random.normal(jax.random.key(2), (N_PIXELS, N_BANDS))
    return jnp.abs(abundances @ endmembers + noise)


def test_output_shapes(cube):
    W, H = ssrnmf.run(cube, N_ENDMEMBERS, max_iter=MAX_ITER)

    assert W.shape == (N_ENDMEMBERS, N_BANDS)
    assert H.shape == (N_PIXELS, N_ENDMEMBERS)


def test_outputs_are_finite_and_nonnegative(cube):
    W, H = ssrnmf.run(cube, N_ENDMEMBERS, max_iter=MAX_ITER)

    assert jnp.all(jnp.isfinite(W)) and jnp.all(jnp.isfinite(H))
    assert jnp.all(W >= 0) and jnp.all(H >= 0)


def test_reconstructs_cube(cube):
    W, H = ssrnmf.run(cube, N_ENDMEMBERS, max_iter=MAX_ITER)

    np.testing.assert_allclose(H @ W, cube, atol=0.05)
