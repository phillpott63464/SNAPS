import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from refactor.strategies.triplet import TripletStrategy
from scipy.stats import norm


def test_probability_uses_residue_deviation_and_ignores_unknown_types():
    strategy = TripletStrategy()
    strategy.config.atom_set = {'C'}
    obs = pd.DataFrame(
        {'SS_name': ['s1', 's2', 's3'], 'C': [1.0, 2.0, np.nan]},
        index=['s1', 's2', 's3'],
    )
    preds = pd.DataFrame(
        {
            'Res_name': ['r1', 'r2', 'r3'],
            'Res_type': ['A', 'G', 'X'],
            'C': [2.0, 3.0, 4.0],
        },
        index=['r1', 'r2', 'r3'],
    )
    deviations = pd.DataFrame({'C': [1.0, 2.0]}, index=['A', 'G'])
    result = strategy._calc_prob_matrix(
        obs, preds, atom_res_sd=deviations, delta_correlation=False
    )
    expected = np.column_stack(
        [
            norm.pdf([1.0, 0.0, 0.0], scale=1.0),
            norm.pdf([2.0, 1.0, 0.0], scale=2.0),
            np.ones(3),
        ]
    )
    assert_allclose(result.to_numpy(), expected)
