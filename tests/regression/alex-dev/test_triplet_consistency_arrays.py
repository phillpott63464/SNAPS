import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import TripletStrategy


def test_consistency_looks_up_each_matrix_by_labels_and_preserves_integer_counts():
    strategy = TripletStrategy()
    matching = pd.DataFrame({'Res_name': ['r2', 'r1'], 'SS_name': ['b', 'a']})
    preds = pd.DataFrame(
        {'Res_name_m1': ['r2', 'r1'], 'Res_name_p1': ['r2', 'r1']},
        index=['r1', 'r2'],
    )
    mismatch = pd.DataFrame(
        [[0.0, 0.3], [0.2, 0.0]], index=['a', 'b'], columns=['a', 'b']
    )
    consistent = pd.DataFrame(
        [[0, 2], [3, 0]], index=['b', 'a'], columns=['b', 'a']
    )
    allowed = pd.DataFrame(
        [[1, 0], [0, 0]], index=['b', 'a'], columns=['a', 'b']
    )
    result, _ = strategy.check_matching_consistency(
        matching, None, preds, {}, (mismatch, consistent, allowed)
    )
    expected = pd.DataFrame(
        {
            'SS_name': ['b', 'a'],
            'Res_name': ['r2', 'r1'],
            'Max_mismatch_m1': [0.3, 0.2],
            'Max_mismatch_p1': [0.2, 0.3],
            'Max_mismatch': [0.3, 0.3],
            'Num_good_links_m1': [3, 2],
            'Num_good_links_p1': [2, 3],
            'Num_good_links': [5, 5],
            'Confidence': ['Medium', 'Medium'],
        },
        index=['r2', 'r1'],
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    'mode', ['aligned', 'reordered', 'duplicate', 'existing_metric']
)
def test_attaching_consistency_metrics_preserves_merge_semantics(
    monkeypatch, mode
):
    strategy = TripletStrategy()
    assignments = pd.DataFrame(
        {
            'Res_name': ['r1', 'r2'],
            'SS_name': ['a', 'b'],
            'C': [1.0, 2.0],
            'C_m1': [2.0, 1.0],
        },
        index=[8, 3],
    )
    metrics = pd.DataFrame(
        {
            'Res_name': ['r1', 'r2'],
            'SS_name': ['a', 'b'],
            'Confidence': ['High', 'Medium'],
            'Max_mismatch': [0.1, np.nan],
        }
    )
    if mode == 'reordered':
        metrics = metrics.iloc[::-1]
    elif mode == 'duplicate':
        metrics = pd.concat([metrics, metrics.iloc[[0]]])
    elif mode == 'existing_metric':
        assignments['Confidence'] = ['Medium', 'Medium']
    expected = assignments.merge(metrics, how='left')
    original = assignments.copy()
    monkeypatch.setattr(
        strategy, 'check_matching_consistency', lambda *args: (metrics, None)
    )
    actual, _ = strategy.add_consistency_info(assignments, None, None, {})
    assert_frame_equal(actual, expected)
    assert_frame_equal(assignments, original)
