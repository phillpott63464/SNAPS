import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from refactor.strategies.triplet import TripletStrategy
from scipy.stats import norm


def test_shift_differences_use_prediction_minus_observation_and_missing_zero():
    strategy = TripletStrategy()
    strategy.config.atom_set = {'C'}
    obs = pd.DataFrame(
        {'SS_name': ['s1', 's2'], 'C': [1.0, np.nan]}, index=['s1', 's2']
    )
    preds = pd.DataFrame(
        {
            'Res_name': ['r1', 'r2', 'r3'],
            'Res_type': ['A', 'A', 'A'],
            'C': [3.0, np.nan, 4.0],
        },
        index=['r1', 'r2', 'r3'],
    )
    result = strategy._calc_prob_matrix(obs, preds, delta_correlation=False)
    differences = np.array([[2.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    assert result.index.tolist() == ['s1', 's2']
    assert result.columns.tolist() == ['r1', 'r2', 'r3']
    assert_allclose(
        result.to_numpy(),
        norm.pdf(differences, scale=strategy.config.atom_sd['C']),
    )
