import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyhsi.transforms import pca

METHODS = ["cov", "svd"]
N_PIXELS, N_BANDS = 200, 6


@pytest.fixture
def X():
    # Distinct scale per direction keeps the eigenvalues well separated
    key_data, key_rot = jax.random.split(jax.random.key(0))
    scales = jnp.array([10.0, 6.0, 4.0, 2.0, 1.0, 0.5])
    rotation, _ = jnp.linalg.qr(jax.random.normal(key_rot, (N_BANDS, N_BANDS)))
    data = jax.random.normal(key_data, (N_PIXELS, N_BANDS)) * scales
    return data @ rotation + 5.0


@pytest.mark.parametrize("method", METHODS)
def test_output_shapes(X, method):
    k = 3
    state = pca.fit(X, k, method)

    assert state.mean.shape == (N_BANDS,)
    assert state.components.shape == (k, N_BANDS)
    assert state.explained_variance.shape == (k,)
    assert state.explained_variance_ratio.shape == (k,)
    assert pca.transform(state, X).shape == (N_PIXELS, k)


@pytest.mark.parametrize("method", METHODS)
def test_matches_numpy_reference(X, method):
    state = pca.fit(X, N_BANDS, method)
    cov = np.cov(np.asarray(X, dtype=np.float64), rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)[::-1]

    np.testing.assert_allclose(state.mean, np.mean(X, axis=0), rtol=1e-5)
    np.testing.assert_allclose(state.explained_variance, eigvals, rtol=1e-4)
    np.testing.assert_allclose(state.explained_variance_ratio, eigvals / eigvals.sum(), rtol=1e-4)
    # Each component must be an eigenvector of the covariance matrix
    V = np.asarray(state.components)
    np.testing.assert_allclose(V @ cov, eigvals[:, None] * V, atol=1e-3)


@pytest.mark.parametrize("method", METHODS)
def test_components_are_orthonormal(X, method):
    V = pca.fit(X, 4, method).components

    np.testing.assert_allclose(V @ V.T, np.eye(4), atol=1e-5)


@pytest.mark.parametrize("method", METHODS)
def test_sign_convention(X, method):
    V = np.asarray(pca.fit(X, N_BANDS, method).components)
    largest = V[np.arange(N_BANDS), np.abs(V).argmax(axis=1)]

    assert np.all(largest > 0)


def test_methods_agree(X):
    cov = pca.fit(X, 3, "cov")
    svd = pca.fit(X, 3, "svd")

    for a, b in zip(cov, svd, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-3)


@pytest.mark.parametrize("method", METHODS)
def test_transformed_data_is_decorrelated(X, method):
    state = pca.fit(X, 3, method)
    Z = pca.transform(state, X)

    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(
        np.cov(Z, rowvar=False), np.diag(state.explained_variance), atol=1e-3
    )


@pytest.mark.parametrize("method", METHODS)
def test_full_rank_reconstruction(X, method):
    state = pca.fit(X, N_BANDS, method)
    X_rec = pca.inverse_transform(state, pca.transform(state, X))

    np.testing.assert_allclose(X_rec, X, atol=1e-4)


@pytest.mark.parametrize("method", METHODS)
def test_truncated_reconstruction_error(X, method):
    k = 3
    state = pca.fit(X, k, method)
    X_rec = pca.inverse_transform(state, pca.transform(state, X))
    full = pca.fit(X, N_BANDS, method)

    # The squared error equals the variance of the discarded components
    error = jnp.sum((X - X_rec) ** 2) / (N_PIXELS - 1)
    np.testing.assert_allclose(error, full.explained_variance[k:].sum(), rtol=1e-4)


@pytest.mark.parametrize("method", METHODS)
def test_integer_input(method):
    X = jax.random.randint(jax.random.key(1), (50, 4), 0, 1000)
    state = pca.fit(X, 2, method)

    np.testing.assert_allclose(state.mean, np.mean(X, axis=0), rtol=1e-5)
    assert jnp.isfinite(state.components).all()


@pytest.mark.parametrize("k", [0, -1, N_BANDS + 1])
def test_invalid_k_raises(X, k):
    with pytest.raises(ValueError, match="k must be in"):
        pca.fit(X, k)


@pytest.mark.parametrize("method", METHODS)
def test_k_larger_than_pixel_count_raises(X, method):
    with pytest.raises(ValueError, match="k must be in"):
        pca.fit(X[:3], 4, method)
