import pandas as pd
import pytest
from refactor.data_formats import AssignmentResult, ShiftData
from refactor.SNAPSconfig import build_config
from refactor.SNAPSstrategy import create_strategy
from refactor.strategies.triplet import TripletStrategy


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('mars', {'both', 'triplet', 'non-diagonal', 'neither'}),
        ('mars-confidence-triplet', {'both', 'triplet'}),
        ('mars-confidence-non-diagonal', {'both', 'non-diagonal'}),
        ('mars-confidence-triplet-non-diagonal', {'both'}),
    ],
)
def test_per_solution_confidence_filters_real_pairs(
    monkeypatch, name, expected
):
    from refactor.SNAPSanalysis import NonDiagonalAnalyze

    frame = pd.DataFrame(
        {
            'SS_name': ['both', 'triplet', 'non-diagonal', 'neither', 'dummy'],
            'Res_name': ['r1', 'r2', 'r3', 'r4', 'r5'],
            'Confidence': ['High', 'High', 'Medium', 'Low', 'High'],
            'Dummy_SS': [False, False, False, False, True],
            'Dummy_res': [False] * 5,
        }
    )

    def analyze(self, result, data):
        return frame[['SS_name', 'Res_name']].assign(
            Confidence=['High', 'Undefined', 'High', 'Undefined', 'High']
        )

    monkeypatch.setattr(NonDiagonalAnalyze, 'analyze', analyze)
    strategy = create_strategy(
        name, build_config(cli_overrides={'strategy': name})
    )
    result = AssignmentResult(
        assignments=frame[['SS_name', 'Res_name']], assign_df=frame
    )
    assert set(strategy._eligible_pairs(result, None)['SS_name']) == expected


def test_consensus_requires_confidence_in_every_solution(monkeypatch):
    calls = []

    def assign(self, data, included_pairs=None):
        calls.append(included_pairs)
        # This pair is unanimous, but every stage contains a non-High solution.
        frame = pd.DataFrame(
            {
                'SS_name': ['always', 'sometimes'],
                'Res_name': ['r1', 'r2'],
                'Dummy_SS': [False, False],
                'Dummy_res': [False, False],
                'Confidence': [
                    'High',
                    'Medium' if len(calls) % 40 == 1 else 'High',
                ],
            }
        )
        return AssignmentResult(
            assignments=frame[['SS_name', 'Res_name']], assign_df=frame
        )

    monkeypatch.setattr(TripletStrategy, 'assign', assign)
    strategy = create_strategy('mars-confidence-triplet')
    data = ShiftData(
        obs_shifts=pd.DataFrame(),
        pred_shifts=pd.DataFrame(
            {atom: [0.0] for atom in ('H', 'N', 'CA', 'CB', 'C')}
        ),
    )
    result = strategy.assign(data)
    assert result.metadata['mars_discovery_stages'] == [
        {'SS_name': 'always', 'Res_name': 'r1', 'stage': '1A'}
    ]
    assert set(calls[-1]['SS_name']) == {'always'}
    assert result.assign_df.set_index('SS_name')['Confidence'].to_dict() == {
        'always': 'High',
        'sometimes': 'Undefined',
    }
