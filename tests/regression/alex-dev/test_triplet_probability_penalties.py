import numpy as np
import pandas as pd
from numpy.testing import assert_array_equal
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import TripletStrategy
from scipy.stats import norm


def test_probability_penalties_align_labels_and_preserve_proline_dummy_pair():
    strategy = TripletStrategy()
    strategy.config.atom_set = {'C'}
    obs = pd.DataFrame(
        {
            'SS_name': ['a', 'p', 'g'],
            'C': [10.0, 20.0, 30.0],
            'CB': [1.0, np.nan, 2.0],
            'CB_m1': [3.0, np.nan, np.nan],
        },
        index=['a', 'p', 'g'],
    )
    preds = pd.DataFrame(
        {
            'Res_name': ['g', 'p', 'a'],
            'Res_type': ['G', 'P', 'A'],
            'C': [11.0, 21.0, 1000.0],
        },
        index=['g', 'p', 'a'],
    )
    original_obs, original_preds = obs.copy(), preds.copy()
    actual = strategy._calc_prob_matrix(
        obs, preds, delta_correlation=False, glycine_CB_penalty=0.5
    )
    expected = norm.pdf(
        np.array(
            [[1.0, 11.0, 990.0], [-9.0, 1.0, 980.0], [-19.0, -9.0, 970.0]]
        ),
        scale=strategy.config.atom_sd['C'],
    )
    expected[0, 0] *= 0.5
    expected[0, 0] *= 0.5
    expected[2, 0] *= 0.5
    expected[:, 1] = 1e-100
    expected[1, :] = 1e-100
    expected[1, 1] = 1.0
    expected[expected == 0] = 1e-100
    assert_array_equal(actual.to_numpy(), expected)
    assert actual.index.tolist() == ['a', 'p', 'g']
    assert actual.columns.tolist() == ['g', 'p', 'a']
    assert_frame_equal(obs, original_obs)
    assert_frame_equal(preds, original_preds)
