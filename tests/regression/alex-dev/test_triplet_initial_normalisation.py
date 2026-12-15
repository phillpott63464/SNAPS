import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import _normalise_initial_probabilities


@pytest.mark.parametrize('order', ['C', 'F'])
@pytest.mark.parametrize('missing', [False, True])
def test_initial_normalisation_preserves_summation_order(order, missing):
    values = np.array(
        np.random.RandomState(42).uniform(size=(105, 105)), order=order
    )
    if missing:
        values[0, 0] = np.nan
        values[1, :] = 0
        values[:, 2] = 0
    matrix = pd.DataFrame(
        values,
        index=pd.Index(range(105), name='spin_system'),
        columns=pd.Index(range(105), name='residue'),
    )
    original = matrix.copy()
    expected = matrix
    for _ in range(20):
        expected = expected.div(expected.sum(axis=0), axis='columns')
        expected = expected.div(expected.sum(axis=1), axis='rows')
    assert_frame_equal(
        _normalise_initial_probabilities(matrix), expected, check_exact=True
    )
    assert_frame_equal(matrix, original, check_exact=True)
