from types import SimpleNamespace

import numpy as np
import pandas as pd
from refactor.strategies.triplet import TripletStrategy


def test_generic_predictions_match_residue_type_and_neighbours(tmp_path):
    shifts = pd.DataFrame(
        {
            'H': [1, 7],
            'N': [2, 8],
            'C': [3, 9],
            'CA': [4, 10],
            'CB': [5, 11],
            'HA': [6, 12],
        },
        index=['A', 'G'],
    )
    path = tmp_path / 'generic.csv'
    shifts.to_csv(path)
    strategy = TripletStrategy(SimpleNamespace(generic_shift_file=path))
    sequence = pd.DataFrame(
        {
            'Res_name': ['r1', 'r2', 'r3'],
            'Res_type': ['A', 'G', 'X'],
            'Res_name_m1': [None, 'r1', 'r2'],
            'Res_name_p1': ['r2', 'r3', None],
        }
    )
    preds = sequence.assign(
        H=99.0,
        N=99.0,
        C=99.0,
        CA=99.0,
        CB=99.0,
        HA=99.0,
        C_m1=99.0,
        N_m1=99.0,
        N_p1=99.0,
    )

    actual = strategy.create_generic_predictions(preds, sequence)

    assert actual.loc['r1', 'CA'] == 4
    assert actual.loc['r2', 'CA'] == 10
    assert np.isnan(actual.loc['r3', 'CA'])
    assert actual.loc['r2', 'C_m1'] == 3
    assert actual.loc['r3', 'N_m1'] == 8
    assert actual.loc['r1', 'N_p1'] == 8
    assert np.isnan(actual.loc['r1', 'C_m1'])
