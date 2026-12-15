import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from refactor.strategies.triplet import TripletStrategy


def test_glycine_penalties_apply_for_each_measured_cb():
    strategy = TripletStrategy()
    strategy.config.atom_set = {'CB', 'CB_m1'}
    strategy.config.atom_sd['CB_m1'] = strategy.config.atom_sd['CB']
    obs = pd.DataFrame(
        {
            'SS_name': ['s1', 's2', 's3'],
            'CB': [2.0, np.nan, 3.0],
            'CB_m1': [4.0, 5.0, np.nan],
        },
        index=['s1', 's2', 's3'],
    )
    preds = pd.DataFrame(
        {
            'Res_name': ['r1', 'r2', 'r3'],
            'Res_type': ['G', 'A', 'G'],
            'CB': [2.0, 3.0, 4.0],
            'CB_m1': [4.0, 5.0, 6.0],
        },
        index=['r1', 'r2', 'r3'],
    )
    baseline = strategy._calc_prob_matrix(
        obs, preds, delta_correlation=False, glycine_CB_penalty=1.0
    )
    actual = strategy._calc_prob_matrix(
        obs, preds, delta_correlation=False, glycine_CB_penalty=0.5
    )
    expected_factors = np.array(
        [[0.25, 1.0, 0.25], [0.5, 1.0, 0.5], [0.5, 1.0, 0.5]]
    )
    assert_allclose(actual.to_numpy(), baseline.to_numpy() * expected_factors)
