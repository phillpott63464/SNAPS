from pathlib import Path

import pytest
from pandas.testing import assert_frame_equal
from refactor.SNAPSconfig import build_config
from refactor.SNAPSimporter import SNAPSImporter
from refactor.strategies.triplet import TripletStrategy


@pytest.mark.parametrize('iterations', [0, 2])
def test_initial_assignment_is_solved_once_and_preserves_history(
    monkeypatch, iterations
):
    root = Path(__file__).resolve().parents[3]
    config = build_config(
        cli_overrides={
            'strategy': 'triplet',
            'triplet_prob_iterations': 0,
            'obs_file': root / 'data/P3a_L273R/P3a_L273R.nef',
            'pred_file': root / 'data/P3a_L273R/shiftx2.cs',
            'sequence_file': root / 'data/P3a_L273R/P3a_L273R.fasta',
            'obs_format': 'nef',
            'pred_format': 'shiftx2',
        }
    )
    data = SNAPSImporter(config=config).import_data(
        obs_file=config.obs_file,
        pred_file=config.pred_file,
        obs_format=config.obs_format,
        pred_format=config.pred_format,
    )
    strategy = TripletStrategy(config)
    reference = strategy.assign(data)
    fixed = reference.assignments[
        reference.assignments['SS_name'].isin(data.obs_shifts['SS_name'])
    ].head(1)
    config.triplet_prob_iterations = iterations
    solves = []
    checks = []
    original_solve = strategy.assign_from_preds
    original_check = strategy.add_consistency_info

    def solve(*args, **kwargs):
        solves.append(1)
        return original_solve(*args, **kwargs)

    def check(*args, **kwargs):
        checks.append(1)
        return original_check(*args, **kwargs)

    monkeypatch.setattr(strategy, 'assign_from_preds', solve)
    monkeypatch.setattr(strategy, 'add_consistency_info', check)
    actual = strategy.assign(data, included_pairs=fixed)
    assert len(solves) == iterations + 1
    assert len(checks) == iterations + 1
    assert len(actual.assign_dfs) == iterations + 1
    assert_frame_equal(actual.assign_dfs[0], reference.assign_df)
    assert_frame_equal(actual.confidence, reference.confidence)
    assert (
        actual.assignments.set_index('SS_name').loc[
            fixed.iloc[0]['SS_name'], 'Res_name'
        ]
        == fixed.iloc[0]['Res_name']
    )
    actual.assign_dfs[0].iloc[0, 0] = 'changed'
    assert_frame_equal(actual.confidence, reference.confidence)
