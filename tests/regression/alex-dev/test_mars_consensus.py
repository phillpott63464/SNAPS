import pandas as pd
from refactor.data_formats import AssignmentResult, ShiftData
from refactor.strategies.mars import MarsStrategy
from refactor.strategies.triplet import TripletStrategy


def test_consensus_accumulates_across_stages_and_excludes_dummies(monkeypatch):
    calls = []

    def solve(self, data, included_pairs=None):
        call = len(calls)
        calls.append(
            included_pairs.copy() if included_pairs is not None else None
        )
        n = 1 if call < 40 else 2 if call < 200 else 3 if call < 240 else 4
        pairs = [(f's{i}', f'r{i}') for i in range(n)]
        if call >= 400:
            pairs.append(('unfixed', 'unfixed_res'))
        pairs += [('dummy', 'unused')]
        frame = pd.DataFrame(pairs, columns=['SS_name', 'Res_name'])
        frame['Dummy_SS'] = frame['SS_name'].eq('dummy')
        frame['Dummy_res'] = False
        return AssignmentResult(assignments=frame.iloc[:, :2], assign_df=frame)

    monkeypatch.setattr(TripletStrategy, 'assign', solve)
    data = ShiftData(
        obs_shifts=pd.DataFrame(),
        pred_shifts=pd.DataFrame(
            {atom: [0.0] for atom in ('H', 'N', 'CA', 'CB', 'C')}
        ),
    )
    result = MarsStrategy(None).assign(data)

    assert result.assign_df['Confidence'].tolist() == [
        'High',
        'High',
        'High',
        'High',
        'Undefined',
        'Undefined',
    ]
    assert [
        item['stage'] for item in result.metadata['mars_discovery_stages']
    ] == ['1A', '1B', '2A', '2B']
    assert set(calls[-1]['SS_name']) == {'s0', 's1', 's2', 's3'}
    assert len(calls) == 401
