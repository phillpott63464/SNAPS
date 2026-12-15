import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from refactor.strategies.triplet import TripletStrategy
from scipy.stats import multivariate_normal, norm


@pytest.mark.parametrize('correlated', [False, True])
@pytest.mark.parametrize('normalise', [None, 'SS', 'Res'])
def test_probability_preparation_matches_density_calculation_with_missing_shifts(
    tmp_path, correlated, normalise
):
    strategy = TripletStrategy()
    strategy.config.atom_set = {'C', 'CA'}
    strategy.config.atom_sd.update({'C': 1.3, 'CA': 2.1})
    mean = pd.Series([0.1, -0.2], index=['C', 'CA'])
    covariance = pd.DataFrame(
        [[1.0, 0.2], [0.2, 2.0]], index=mean.index, columns=mean.index
    )
    mean_file, covariance_file = (
        tmp_path / 'mean.csv',
        tmp_path / 'covariance.csv',
    )
    mean.to_csv(mean_file, header=False)
    covariance.to_csv(covariance_file)
    strategy.config.delta_correlation_mean_file = mean_file
    strategy.config.delta_correlation_cov_file = covariance_file
    obs = pd.DataFrame(
        {'SS_name': ['s2', 's1'], 'C': [1.0, np.nan], 'CA': [3.0, 5.0]},
        index=['s2', 's1'],
    )
    preds = pd.DataFrame(
        {
            'Res_name': ['r2', 'r1', 'r3'],
            'Res_type': ['A', 'A', 'A'],
            'C': [2.0, np.nan, 4.0],
            'CA': [4.0, 6.0, np.nan],
        },
        index=['r2', 'r1', 'r3'],
    )
    c = np.array([[1.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    ca = np.array([[1.0, 3.0, 0.0], [-1.0, 1.0, 0.0]])
    if correlated:
        differences = np.moveaxis(np.array([c, ca]), 0, -1)
        values = multivariate_normal(mean, covariance).pdf(differences)
    else:
        values = norm.pdf(c, scale=1.3) * norm.pdf(ca, scale=2.1)
    expected = pd.DataFrame(
        values,
        index=pd.Index(obs.index, name='SS_name'),
        columns=pd.Index(preds.index, name='Res_name'),
    )
    if normalise == 'SS':
        expected = expected.div(expected.sum(axis=1), axis='rows')
    elif normalise == 'Res':
        expected = expected.div(expected.sum(axis=0), axis='columns')
    actual = strategy._calc_prob_matrix(
        obs, preds, delta_correlation=correlated, normalise_by=normalise
    )
    assert_frame_equal(actual, expected, check_exact=True)
