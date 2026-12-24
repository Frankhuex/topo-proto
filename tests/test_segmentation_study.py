import numpy as np
from core import segment_sequence_dp
from scripts.segmentation_study import weighted_dp, split, boundaries, Bank
from adapters.handwriting.schemas import AuthorSpan


def test_equal_penalties_reproduce_core():
    rng = np.random.default_rng(42)
    for n in (3, 8, 42, 123):
        x = rng.normal(size=(n, 16))
        lines = np.arange(n) // 6
        for v in (.25, 1.1, 2.2):
            assert weighted_dp(x, lines, v, v) == segment_sequence_dp(x, v, 4)


def test_line_minimum_and_topological_cut():
    x = np.repeat([[1., 0.], [0., 1.]], 6, axis=0)
    lines = np.repeat([0, 1], 6)
    assert split(x, lines, "topo", .1) == [(0, 6), (6, 12)]
    assert split(x, lines, "whole", 0) == [(0, 6), (6, 12)]
    assert split(x[3:9], lines[:6], "line", .1) == [(0, 6)]
    assert split(x[3:9], lines[:6], "line", .1, 2) == [(0, 3), (3, 6)]
    assert boundaries([AuthorSpan("a", 0, i, i+1, cid, 1.) for i, cid in enumerate([1, 1, 2])]) == [2]


def test_matchers_spawn_and_retrieve():
    for matcher in ("multi", "center", "nn1", "knn3"):
        bank = Bank(matcher, .52)
        assert [bank.add(v) for v in np.eye(2)[[0,1,0,1]]] == [0,1,0,1]
