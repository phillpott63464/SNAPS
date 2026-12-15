import numpy as np
import pytest
from numpy.testing import assert_array_equal
from refactor.strategies.triplet_arrays import normalise_triplet_values


@pytest.mark.parametrize('order', ['C', 'F'])
@pytest.mark.parametrize(
    'case',
    ['finite', 'zeros', 'nan', 'negative', 'large', 'infinite', 'empty'],
)
def test_bounded_reduction_preserves_original_normalisation_bits(order, case):
    values = np.array(
        np.random.RandomState(7).uniform(size=(129, 129)), order=order
    )
    if case == 'zeros':
        values[0, :] = 0
        values[:, 1] = 0
        values[2, 2] = -0.0
    elif case == 'nan':
        values[0, 0] = np.nan
    elif case == 'negative':
        values[0, 0] = -0.1
    elif case == 'large':
        values[0, 0] = 1e308
    elif case == 'infinite':
        values[0, 0] = np.inf
    elif case == 'empty':
        values = np.empty((0, 0))
    expected = np.array(values, dtype=float, copy=True, order='F')
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for _ in range(20):
            sums = np.nansum(expected, axis=0)
            sums[sums == 0] = 1
            expected /= sums
            sums = np.nansum(expected, axis=1)
            sums[sums == 0] = 1
            expected /= sums[:, None]
        actual = normalise_triplet_values(values)
    assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
