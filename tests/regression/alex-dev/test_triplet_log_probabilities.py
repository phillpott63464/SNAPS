import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import TripletStrategy


@pytest.mark.parametrize(
    'values',
    [
        [[0.1, 0.9], [0.4, 0.6]],
        [[0.0, 0.5], [1e-250, np.nan]],
        [[0.0, 0.0], [0.0, 0.0]],
        [[-1.0, 0.0], [np.nan, np.inf]],
        [[0, 1], [2, 3]],
    ],
)
def test_log_probabilities_preserve_results_and_input_zero_replacement(values):
    matrix = pd.DataFrame(
        values,
        index=pd.Index(['b', 'a'], name='ss'),
        columns=pd.Index(['r2', 'r1'], name='res'),
    )
    expected_input = matrix.copy()
    replacement = min(expected_input[expected_input > 0].min().min(), 1e-200)
    expected_input[expected_input == 0] = replacement
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = np.log10(expected_input)
        actual = TripletStrategy().calc_log_prob_matrix(matrix)
    assert_frame_equal(actual, expected, check_exact=True)
    assert_frame_equal(matrix, expected_input, check_exact=True)


def test_log_probabilities_preserve_float32_dtype():
    matrix = pd.DataFrame(np.array([[0.0, 0.5], [0.1, 0.9]], dtype=np.float32))
    expected_input = matrix.copy()
    expected_input[expected_input == 0] = 1e-200
    with np.errstate(divide='ignore'):
        actual = TripletStrategy().calc_log_prob_matrix(matrix)
        expected = np.log10(expected_input)
    assert_frame_equal(actual, expected, check_exact=True)
    assert_frame_equal(matrix, expected_input, check_exact=True)
