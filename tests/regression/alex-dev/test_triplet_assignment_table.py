import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import TripletStrategy


def test_assignment_table_preserves_labels_missing_rows_suffixes_and_extra_columns():
    strategy = TripletStrategy()
    strategy.config.atom_set = {'CA', 'N', 'C'}
    obs = pd.DataFrame(
        {
            'SS_name': ['s2', 's1'],
            'Dummy_SS': [False, False],
            'CA': [20.0, 10.0],
            'N': [120.0, 110.0],
        },
        index=[99, 17],
    )
    preds = pd.DataFrame(
        {
            'Res_name': ['r2', 'r1'],
            'Res_N': [2, 1],
            'Res_type': ['G', 'A'],
            'Pred_N': [102, 101],
            'Pred_name': ['G2', 'A1'],
            'Dummy_res': [False, False],
            'CA': [22.0, 11.0],
            'C': [200.0, 100.0],
        },
        index=[12, 7],
    )
    matching = pd.DataFrame(
        {
            'SS_name': ['s1', 'absent', 's2'],
            'Res_name': ['r2', 'missing', 'r1'],
            'Score': [0.7, 0.3, 0.9],
        },
        index=[8, 3, 6],
    )
    log_prob = pd.DataFrame(
        np.arange(9).reshape(3, 3),
        index=['s1', 'absent', 's2'],
        columns=['r2', 'missing', 'r1'],
    )
    original_obs, original_preds = obs.copy(), preds.copy()
    actual = strategy.make_assign_df(obs, preds, log_prob, matching)
    expected = pd.DataFrame(
        {
            'Res_name': ['r1', 'r2', 'missing'],
            'Res_N': [1.0, 2.0, np.nan],
            'Res_type': ['A', 'G', np.nan],
            'SS_name': ['s2', 's1', 'absent'],
            'Pred_N': [101.0, 102.0, np.nan],
            'Pred_name': ['A1', 'G2', np.nan],
            'Dummy_res': [False, False, np.nan],
            'Score': [0.9, 0.7, 0.3],
            'Dummy_SS': [False, False, np.nan],
            'CA': [20.0, 10.0, np.nan],
            'N': [120.0, 110.0, np.nan],
            'CA_pred': [11.0, 22.0, np.nan],
            'C': [100.0, 200.0, np.nan],
            'Log_prob': [8, 0, 4],
        },
        index=pd.Index(['s2', 's1', 'absent'], name='index'),
    )
    assert_frame_equal(actual, expected)
    assert_frame_equal(obs, original_obs)
    assert_frame_equal(preds, original_preds)


def test_assignment_table_retains_merge_expansion_for_duplicate_predictions():
    strategy = TripletStrategy()
    strategy.config.atom_set = {'CA'}
    obs = pd.DataFrame({'SS_name': ['s'], 'Dummy_SS': [False], 'CA': [10.0]})
    preds = pd.DataFrame(
        {
            'Res_name': ['r', 'r'],
            'Res_N': [1, 1],
            'Res_type': ['A', 'A'],
            'Pred_N': [1, 1],
            'Pred_name': ['A1', 'A1'],
            'Dummy_res': [False, False],
            'CA': [11.0, 12.0],
        }
    )
    matching = pd.DataFrame({'SS_name': ['s'], 'Res_name': ['r']})
    result = strategy.make_assign_df(
        obs, preds, pd.DataFrame([[0.0]], index=['s'], columns=['r']), matching
    )
    assert len(result) == 4
    assert result['CA_pred'].tolist() == [11.0, 12.0, 11.0, 12.0]
