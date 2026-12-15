import pandas as pd
import pytest
from refactor.strategies.triplet import TripletStrategy


@pytest.mark.parametrize(
    'atoms,expected',
    [
        ([], False),
        (['C', 'CA_m1'], False),
        (['C'], False),
        (['C_m1'], False),
        (['C', 'C_m1'], True),
        (['CA', 'CA_m1'], True),
        (['CB', 'CB_m1'], True),
    ],
)
def test_sequential_atom_pairs(atoms, expected):
    assert (
        TripletStrategy().sequential_atoms_present(pd.Index(atoms)) == expected
    )
