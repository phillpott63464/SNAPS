import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import _normalise_triplet_probabilities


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
