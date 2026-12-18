import contextlib
import os
from copy import copy

import numpy as np
import pandas as pd

from refactor.data_formats import AssignmentResult, ShiftData
from refactor.strategies.registry import StrategyRegistry
from refactor.strategies.triplet import TripletStrategy


@StrategyRegistry.register('mars')
class MarsStrategy(TripletStrategy):
    """
    Based on MARS (https://link.springer.com/article/10.1023/B:JNMR.0000042954.99056.ad) reliability checking and stages
    But using the triplet strategy

    Fix real assignments that are consistent across all solutions in each
    stage. Their first discovery stage is recorded in result metadata.

    - Stage 1A: noise width 3σₖ; 40 assignment solutions.
    - Stage 1B: noise width 1σₖ; 60 solutions.
    - Stage 2A: noise width 3σₖ; 40 solutions.
    - Stage 2B: noise width 0.5σₖ; 60 solutions.
    """

    require_triplet_confidence = False
    require_non_diagonal_confidence = False

    def _eligible_pairs(self, result, data):
        """Return real pairs meeting this strategy's per-solution checks."""
        frame = result.assign_df
        real = ~frame['Dummy_SS'].fillna(False).astype(bool) & ~frame[
            'Dummy_res'
        ].fillna(False).astype(bool)
        if self.require_triplet_confidence:
            real &= frame['Confidence'].eq('High')
        pairs = frame.loc[real, ['SS_name', 'Res_name']].drop_duplicates()
        if self.require_non_diagonal_confidence:
            # Local import avoids the analysis module's triplet import cycle.
            from refactor.SNAPSanalysis import NonDiagonalAnalyze

            confidence = NonDiagonalAnalyze(self.config).analyze(result, data)
            high = confidence.loc[
                confidence['Confidence'].eq('High'), ['SS_name', 'Res_name']
            ].drop_duplicates()
            pairs = pairs.merge(high, on=['SS_name', 'Res_name'], how='inner')
        return pairs

    # @profile
    def assign(self, data: ShiftData) -> AssignmentResult:
        orig_data = copy(data)

        incs = None
        discovery = []
        pair_columns = ['SS_name', 'Res_name']

        sigmas = {
            'H': 0.82,
            'N': 4.3,
            'CA': 1.2,
            'CB': 1.1,
            'C': 1.7,
        }

        stages = [
            {'noise_width': 3, 'num_solutions': 40},
            {'noise_width': 1, 'num_solutions': 60},
            {'noise_width': 3, 'num_solutions': 40},
            {'noise_width': 0.5, 'num_solutions': 60},
        ]

        current_stage = 0
        while True:
            noise_width = stages[current_stage]['noise_width']
            num_solutions = stages[current_stage]['num_solutions']
            orig_inc = incs

            print(
                f'Stage {current_stage + 1}/{len(stages)}: noise width = {noise_width}σ, number of solutions = {num_solutions}'
            )

            assignments = []

            for _ in range(num_solutions):
                # Add noise to the predicted shifts
                noisy_preds = orig_data.pred_shifts.copy()
                for atom in sigmas:
                    sigma = sigmas[atom]
                    noise = np.random.normal(
                        loc=0, scale=noise_width * sigma, size=len(noisy_preds)
                    )
                    noisy_preds[atom] += noise

                # Create a new ShiftData object with the noisy predictions
                noisy_data = ShiftData(
                    obs_shifts=data.obs_shifts,
                    pred_shifts=noisy_preds,
                    sequence=data.sequence,
                )

                # Perform assignment using the triplet strategy
                with open(os.devnull, 'w') as f:
                    with contextlib.redirect_stdout(
                        f
                    ), contextlib.redirect_stderr(f):
                        result = super().assign(
                            noisy_data, included_pairs=incs
                        )
                assignments.append(self._eligible_pairs(result, noisy_data))

            # Keep only the assignments that are consistent across all assignments in this stage
            consistent_assignments = assignments[0]
            for assignment in assignments[1:]:
                consistent_assignments = pd.merge(
                    consistent_assignments,
                    assignment,
                    on=['SS_name', 'Res_name'],
                    how='inner',
                )

            consistent_assignments = consistent_assignments[pair_columns]
            previous = (
                pd.MultiIndex.from_frame(orig_inc[pair_columns])
                if orig_inc is not None
                else pd.MultiIndex.from_arrays([[], []], names=pair_columns)
            )
            newly_fixed = consistent_assignments.loc[
                ~pd.MultiIndex.from_frame(consistent_assignments).isin(
                    previous
                )
            ]
            stage_name = ('1A', '1B', '2A', '2B')[current_stage]
            discovery.extend(
                {**pair, 'stage': stage_name}
                for pair in newly_fixed.to_dict(orient='records')
            )
            incs = pd.concat(
                [orig_inc, newly_fixed]
                if orig_inc is not None
                else [newly_fixed],
                ignore_index=True,
            ).drop_duplicates()

            if current_stage == 1 and len(incs) > len(orig_inc):
                current_stage = 0
                continue
            if current_stage == 3 and len(incs) > len(orig_inc):
                current_stage = 2
                continue

            current_stage += 1

            if current_stage >= len(stages):
                break

        # Only pairs fixed by a unanimous stage are considered reliable.
        final_result = super().assign(orig_data, included_pairs=incs)
        final_pairs = pd.MultiIndex.from_frame(
            final_result.assign_df[pair_columns]
        )
        high_pairs = pd.MultiIndex.from_frame(incs[pair_columns])
        real_pairs = (
            ~final_result.assign_df['Dummy_SS'].fillna(False).astype(bool)
            & ~final_result.assign_df['Dummy_res'].fillna(False).astype(bool)
        ).to_numpy()
        final_result.assign_df['Confidence'] = np.where(
            real_pairs & final_pairs.isin(high_pairs), 'High', 'Undefined'
        )
        final_result.confidence = final_result.assign_df[
            pair_columns + ['Confidence']
        ].copy()
        final_result.metadata['strategy'] = self.name
        final_result.metadata['mars_discovery_stages'] = discovery

        return final_result


@StrategyRegistry.register('mars-confidence-triplet')
class MarsConfidenceTripletStrategy(MarsStrategy):
    require_triplet_confidence = True


@StrategyRegistry.register('mars-confidence-non-diagonal')
class MarsConfidenceNonDiagonalStrategy(MarsStrategy):
    require_non_diagonal_confidence = True


@StrategyRegistry.register('mars-confidence-triplet-non-diagonal')
class MarsConfidenceTripletNonDiagonalStrategy(MarsStrategy):
    require_triplet_confidence = True
    require_non_diagonal_confidence = True
