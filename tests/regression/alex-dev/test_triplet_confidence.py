import numpy as np
from numpy.testing import assert_array_equal
from refactor.strategies.triplet import _classify_link_confidence


def test_confidence_for_all_link_strength_and_bad_link_combinations():
    good = np.array([0, 1, 2, 2])
    bad = np.array([False, False, False, True])
    result = _classify_link_confidence(
        np.repeat(good, 4),
        np.tile(good, 4),
        np.repeat(bad, 4),
        np.tile(bad, 4),
    ).reshape(4, 4)
    assert_array_equal(
        result,
        [
            ['Undefined', 'Medium', 'High', 'Unreliable'],
            ['Medium', 'High', 'High', 'Low'],
            ['High', 'High', 'High', 'Medium'],
            ['Unreliable', 'Low', 'Medium', 'Unreliable'],
        ],
    )
