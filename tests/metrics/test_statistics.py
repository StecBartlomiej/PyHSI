import jax.numpy as jnp
import numpy as np
import pytest

from pyhsi.metrics import statistics

# Label 0 is unlabeled background and is ignored.
GT = jnp.array([[0, 0, 1, 1, 1, 1], [2, 2, 3, 3, 3, 3]])
PRED = jnp.array([[1, 2, 1, 1, 1, 2], [2, 2, 3, 1, 1, 1]])
LABELS = jnp.array([1, 2, 3])


@pytest.fixture
def counts():
    return statistics.class_counts(PRED, GT, LABELS, ignore_label=0)


def test_class_counts(counts):
    np.testing.assert_array_equal(counts.tp, [3, 2, 1])
    np.testing.assert_array_equal(counts.tn, [3, 7, 6])
    np.testing.assert_array_equal(counts.fp, [3, 1, 0])
    np.testing.assert_array_equal(counts.fn, [1, 0, 3])


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (statistics.recall, [0.75, 1.0, 0.25]),
        (statistics.precision, [0.5, 2 / 3, 1.0]),
        (statistics.accuracy, [0.6, 0.9, 0.7]),
        (statistics.f1_score, [0.6, 0.8, 0.4]),
        (statistics.average_accuracy, 2 / 3),
        (statistics.overall_accuracy, 0.6),
    ],
)
def test_metric(counts, metric, expected):
    np.testing.assert_allclose(metric(counts), expected, rtol=1e-6)


def test_confusion_matrix():
    conf_mat = statistics.confusion_matrix(PRED, GT, LABELS)

    # Rows are ground truth, columns are predictions.
    np.testing.assert_array_equal(conf_mat, [[3, 1, 0], [0, 2, 0], [3, 0, 1]])


def test_cohen_kappa():
    conf_mat = jnp.array([[3, 1, 0], [0, 2, 0], [3, 0, 1]])

    # po = 6/10, pe = (4*6 + 2*3 + 4*1) / 10**2 = 0.34
    np.testing.assert_allclose(statistics.cohen_kappa(conf_mat), 0.26 / 0.66, rtol=1e-5)


def test_cohen_kappa_perfect_prediction():
    conf_mat = statistics.confusion_matrix(GT, GT, LABELS)

    np.testing.assert_allclose(statistics.cohen_kappa(conf_mat), 1.0, rtol=1e-6)
