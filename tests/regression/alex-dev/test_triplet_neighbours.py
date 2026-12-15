import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import TripletStrategy


def test_consistency_aligns_shuffled_labels_and_handles_missing_neighbours():
    strategy = TripletStrategy()
    matching = pd.DataFrame(
        {
            'Res_name': ['r2', 'r1', 'r3'],
            'SS_name': ['b', 'a', 'c'],
        },
        index=[9, 4, 8],
    )
    preds = pd.DataFrame(
        {
            'Res_name_m1': ['r2', None, 'r1'],
            'Res_name_p1': [None, 'r2', 'absent'],
        },
        index=['r3', 'r1', 'r2'],
    )
    labels = ['a', 'b', 'c']
    mismatch = pd.DataFrame(
        [[0, 0.1, 0.9], [0.1, 0, 0.2], [0.9, 0.2, 0]],
        index=labels,
        columns=labels,
    )
    consistent = pd.DataFrame(
        [[0, 3, 0], [3, 0, 2], [0, 2, 0]], index=labels, columns=labels
    )
    allowed = pd.DataFrame(
        [[0, 1, 0], [1, 0, 0], [0, 1, 0]], index=labels, columns=labels
    )
    original = matching.copy()
    actual, actual_allowed = strategy.check_matching_consistency(
        matching,
        None,
        preds,
        {},
        mismatch_matrices=(mismatch, consistent, allowed),
    )
    expected = pd.DataFrame(
        {
            'SS_name': ['b', 'a', 'c'],
            'Res_name': ['r2', 'r1', 'r3'],
            'Max_mismatch_m1': [0.1, np.nan, 0.2],
            'Max_mismatch_p1': [np.nan, 0.1, np.nan],
            'Max_mismatch': [0.1, 0.1, 0.2],
            'Num_good_links_m1': [3.0, 0.0, 2.0],
            'Num_good_links_p1': [0.0, 3.0, 0.0],
            'Num_good_links': [3.0, 3.0, 2.0],
            'Confidence': ['High', 'High', 'Unreliable'],
        },
        index=['r2', 'r1', 'r3'],
    )
    assert_frame_equal(actual, expected, check_dtype=False)
    assert_frame_equal(actual_allowed, allowed)
    assert_frame_equal(matching, original)
