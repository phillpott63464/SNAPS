import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from refactor.data_formats import AssignmentResult
from refactor.SNAPSconfig import build_config
from refactor.SNAPSimporter import SNAPSImporter
from refactor.strategies.triplet import (
    TripletStrategy,
    _normalise_triplet_probabilities,
)
from refactor.strategies.triplet_arrays import triplet_probability_values


def dataframe_reference(strategy, data, included):
    """Exercise the established DataFrame helpers as an independent reference."""
    obs, preds = strategy.preprocess_obs_preds(
        data.obs_shifts, data.pred_shifts
    )
    probability = strategy.calc_prob_matrix(obs, preds, data.sequence)
    scores = strategy.calc_log_prob_matrix(probability)
    base = scores.copy()
    thresholds = {
        atom: getattr(strategy.config, field)
        if getattr(strategy.config, field) is not None
        else strategy.config.seq_link_threshold
        for atom, field in [
            ('CA', 'seq_link_threshold_ca'),
            ('CB', 'seq_link_threshold_cb'),
            ('C', 'seq_link_threshold_co'),
        ]
    }
    matrices = strategy.calc_mismatch_matrix(obs, thresholds)
    table, matching = strategy.assign_from_preds(
        obs, preds, scores, base, inc=included
    )
    table, allowed = strategy.add_consistency_info(
        table, obs, preds, thresholds, matrices
    )
    frames = [table]
    confidence = table[['SS_name', 'Res_name', 'Confidence']].copy()
    probability = probability.copy()
    scores = scores.copy()
    for _ in range(strategy.config.triplet_prob_iterations):
        probability = strategy.calc_triplet_prob_matrix(
            probability, allowed, 'SS'
        )
        probability = _normalise_triplet_probabilities(probability)
        scores = strategy.calc_log_prob_matrix(probability)
        table, matching = strategy.assign_from_preds(
            obs, preds, scores, base, inc=included
        )
        table, allowed = strategy.add_consistency_info(
            table, obs, preds, thresholds, matrices
        )
        frames.append(table)
    return AssignmentResult(
        assignments=matching,
        assign_df=frames[-1],
        assign_dfs=frames,
        confidence=confidence,
        log_prob_matrix=scores,
    )


@pytest.mark.parametrize(
    'prediction,observed,obs_format,pred_format',
    [
        ('shiftx2.cs', 'P3a_L273R.nef', 'nef', 'shiftx2'),
        ('P3a_L273R_sparta.tab', 'naps_shifts.txt', 'snaps', 'sparta+'),
    ],
)
@pytest.mark.parametrize(
    'mode,iterations',
    [
        ('none', 0),
        ('none', 3),
        ('fixed', 2),
        ('conflicts', 2),
        ('extras', 2),
        ('atom_extra', 2),
        ('empty', 2),
        ('no_sequential', 0),
        ('extension_types', 2),
        ('all_fixed', 2),
        ('reversed_columns', 2),
        ('no_generic', 2),
        ('uncorrelated', 2),
    ],
)
def test_array_engine_matches_dataframe_history_exactly(
    prediction, observed, obs_format, pred_format, mode, iterations
):
    root = Path(__file__).resolve().parents[3] / 'data/P3a_L273R'
    config = build_config(
        cli_overrides={
            'strategy': 'triplet',
            'triplet_prob_iterations': iterations,
            'obs_file': root / observed,
            'pred_file': root / prediction,
            'sequence_file': root / 'P3a_L273R.fasta',
            'obs_format': obs_format,
            'pred_format': pred_format,
        }
    )
    if mode == 'no_sequential':
        config.atom_set = {'H', 'N'}
    elif mode == 'no_generic':
        config.use_generic_predictions = False
    elif mode == 'uncorrelated':
        config.delta_correlation = False
        for atom in ['C', 'CA', 'CB']:
            config.atom_sd[atom + '_m1'] = config.atom_sd[atom]
    data = SNAPSImporter(config=config).import_data(
        obs_file=config.obs_file,
        pred_file=config.pred_file,
        obs_format=obs_format,
        pred_format=pred_format,
    )
    if mode == 'extension_types':
        data.obs_shifts['SS_name'] = data.obs_shifts['SS_name'].astype(
            'string'
        )
        data.pred_shifts['Res_type'] = data.pred_shifts['Res_type'].astype(
            'category'
        )
    included = None
    if mode not in (
        'none',
        'no_sequential',
        'extension_types',
        'no_generic',
        'uncorrelated',
    ):
        included = pd.DataFrame(
            {
                'SS_name': data.obs_shifts['SS_name'].iloc[:2].to_numpy(),
                'Res_name': data.pred_shifts['Res_name'].iloc[:2].to_numpy(),
            }
        )
        if mode == 'conflicts':
            included.loc[1, 'SS_name'] = included.loc[0, 'SS_name']
        elif mode == 'extras':
            included['Score'] = [0.3, 0.7]
        elif mode == 'atom_extra':
            included['CA'] = [0.3, 0.7]
        elif mode == 'empty':
            included = included.iloc[:0]
        elif mode == 'reversed_columns':
            included = included[['Res_name', 'SS_name']]
        elif mode == 'all_fixed':
            initial_config = copy.deepcopy(config)
            initial_config.triplet_prob_iterations = 0
            included = dataframe_reference(
                TripletStrategy(initial_config), copy.deepcopy(data), None
            ).assignments
    expected = dataframe_reference(
        TripletStrategy(copy.deepcopy(config)), copy.deepcopy(data), included
    )
    actual = TripletStrategy(config).assign(
        copy.deepcopy(data), included_pairs=included
    )
    assert_frame_equal(
        actual.assignments, expected.assignments, check_exact=True
    )
    assert_frame_equal(
        actual.log_prob_matrix, expected.log_prob_matrix, check_exact=True
    )
    assert_frame_equal(
        actual.confidence, expected.confidence, check_exact=True
    )
    assert len(actual.assign_dfs) == len(expected.assign_dfs)
    for left, right in zip(actual.assign_dfs, expected.assign_dfs):
        assert_frame_equal(left, right, check_exact=True)


@pytest.mark.parametrize('weight', [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize('normalise', [None, 'SS', 'Res'])
@pytest.mark.parametrize('order', ['C', 'F'])
def test_array_triplet_step_matches_dataframe_for_missing_values(
    weight, normalise, order
):
    strategy = TripletStrategy()
    strategy.config.sequential_weight = weight
    probability = pd.DataFrame(
        np.array(
            [[0.2, np.nan, 0.5], [0.6, 0.1, 0.3], [0.4, 0.4, 0.2]], order=order
        ),
        index=pd.Index(['a', 'b', 'c'], name='SS_name'),
        columns=['x', 'y', 'z'],
    )
    allowed = pd.DataFrame(
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
        index=probability.index,
        columns=probability.index,
    )
    expected = strategy.calc_triplet_prob_matrix(
        probability, allowed, normalise
    )
    actual = triplet_probability_values(
        probability.to_numpy(), allowed.to_numpy(), weight, normalise
    )
    assert_frame_equal(
        pd.DataFrame(actual, index=expected.index, columns=expected.columns),
        expected,
        check_exact=True,
    )


@pytest.mark.parametrize('size', [129, 257])
@pytest.mark.parametrize('order', ['C', 'F'])
@pytest.mark.parametrize('normalise', ['SS', 'Res'])
def test_array_triplet_step_preserves_large_matrix_reduction_order(
    size, order, normalise
):
    rng = np.random.RandomState(7)
    probability = pd.DataFrame(
        np.array(rng.uniform(size=(size, size + 3)), order=order)
    )
    allowed = pd.DataFrame((rng.uniform(size=(size, size)) > 0.5).astype(int))
    expected = TripletStrategy().calc_triplet_prob_matrix(
        probability, allowed, normalise
    )
    actual = triplet_probability_values(
        probability.to_numpy(), allowed.to_numpy(), 1.0, normalise
    )
    assert_frame_equal(
        pd.DataFrame(actual, index=expected.index, columns=expected.columns),
        expected,
        check_exact=True,
    )
