import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import (
    TripletStrategy,
    _normalise_triplet_probabilities,
)


def test_normalisation_matches_pandas_with_empty_rows_columns_and_nan():
    matrix = pd.DataFrame(
        [[0.2, 0.0, np.nan, 0.0], [0.8, 0.3, 0.1, 0.0], [0, 0, 0, 0]],
        index=pd.Index(['a', 'b', 'c'], name='spin_system'),
        columns=pd.Index(['w', 'x', 'y', 'z'], name='residue'),
    )
    original = matrix.copy()
    expected = matrix.copy()
    for _ in range(20):
        expected = expected.div(
            expected.sum(axis=0).replace(0, 1), axis='columns'
        )
        expected = expected.div(
            expected.sum(axis=1).replace(0, 1), axis='rows'
        )

    assert_frame_equal(_normalise_triplet_probabilities(matrix), expected)
    assert_frame_equal(matrix, original)


@pytest.mark.parametrize('normalise_by', [None, 'SS', 'Res'])
def test_triplet_probabilities_match_pandas_with_isolated_spin_system(
    normalise_by,
):
    strategy = TripletStrategy()
    prob = pd.DataFrame(
        [[0.2, 0.3, 0.5], [0.6, 0.1, 0.3], [0.4, 0.4, 0.2]],
        index=['a', 'b', 'c'],
        columns=['x', 'y', 'z'],
    )
    links = pd.DataFrame(
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]], index=prob.index, columns=prob.index
    )
    left = links.T.dot(prob)
    right = links.dot(prob)
    left = left.where(left.sum(axis=1) > 0, 1.0).shift(1, axis=1).fillna(1)
    right = right.where(right.sum(axis=1) > 0, 1.0).shift(-1, axis=1).fillna(1)
    expected = (
        left**strategy.config.sequential_weight
        * prob
        * right**strategy.config.sequential_weight
    )
    expected.index.name = 'SS_name'
    if normalise_by == 'SS':
        expected = expected.div(
            expected.sum(axis=1).replace(0, 1), axis='rows'
        )
    elif normalise_by == 'Res':
        expected = expected.div(expected.sum(axis=0), axis='columns')

    assert_frame_equal(
        strategy.calc_triplet_prob_matrix(prob, links, normalise_by), expected
    )
