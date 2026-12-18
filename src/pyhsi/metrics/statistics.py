from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int


class Counts(NamedTuple):
    tp: Int[Array, "*dims"]
    tn: Int[Array, "*dims"]
    fp: Int[Array, "*dims"]
    fn: Int[Array, "*dims"]


def class_counts(
    pred: Int[Array, "*dims"], gt: Int[Array, "*dims"], labels: Int[Array, " c"], ignore_label=None
):
    pred = pred.ravel()
    gt = gt.ravel()

    valid = jnp.ones(gt.shape, bool) if ignore_label is None else gt != ignore_label

    def one(label: Int[Array, ""]):
        real_pos = gt == label
        real_neg = ~real_pos
        pred_pos = pred == label
        pred_neg = ~pred_pos
        return Counts(
            tp=jnp.sum(pred_pos & real_pos & valid),
            tn=jnp.sum(pred_neg & real_neg & valid),
            fp=jnp.sum(pred_pos & real_neg & valid),
            fn=jnp.sum(pred_neg & real_pos & valid),
        )

    output = jax.vmap(one)(labels)  # pyright: ignore
    return output


def recall(c: Counts) -> Float[Array, "..."]:
    return c.tp / (c.tp + c.fn)


def precision(c: Counts) -> Float[Array, "..."]:
    return c.tp / (c.tp + c.fp)


def accuracy(c: Counts) -> Float[Array, "..."]:
    return (c.tp + c.tn) / (c.tp + c.tn + c.fp + c.fn)


def average_accuracy(c: Counts) -> Float[Array, "..."]:
    acc = recall(c)
    return jnp.nanmean(acc)


def overall_accuracy(c: Counts) -> Float[Array, "..."]:
    return c.tp.sum() / (c.tp + c.fn).sum()


def f1_score(c: Counts) -> Float[Array, "..."]:
    return (2 * c.tp) / (2 * c.tp + c.fp + c.fn)


def confusion_matrix(
    pred: Int[Array, "*dims"], gt: Int[Array, "*dims"], n_labels: Int[Array, " n_class"]
) -> Int[Array, "n_class n_class"]:
    pred = pred.ravel()
    gt = gt.ravel()

    def one_row(gt_label):
        valid = gt == gt_label
        row = jax.vmap(lambda p: jnp.sum((pred == p) & valid))(n_labels)
        return row

    conf_mat = jax.vmap(one_row, out_axes=0)(n_labels)
    return conf_mat


def cohen_kappa(conf_mat: Int[Array, "n_class n_class"]) -> Float[Array, ""]:
    p = conf_mat / conf_mat.sum()
    po = jnp.trace(p)
    pe = jnp.sum(p.sum(axis=1) * p.sum(axis=0))
    return (po - pe) / (1 - pe)
