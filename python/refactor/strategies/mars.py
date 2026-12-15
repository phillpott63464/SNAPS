import contextlib
import os
from copy import copy

import numpy as np
import pandas as pd
from tqdm import tqdm

from refactor.data_formats import AssignmentResult, ShiftData
from refactor.strategies.registry import StrategyRegistry
from refactor.strategies.triplet import TripletStrategy


@StrategyRegistry.register('mars')
class MarsStrategy(TripletStrategy):
    """
    Based on MARS (https://link.springer.com/article/10.1023/B:JNMR.0000042954.99056.ad) reliability checking and stages
    But using the triplet strategy

    Keep only the assignments that are consistent across all assignments in each stage

    - Stage 1A: noise width 3σₖ; 40 assignment solutions.
    - Stage 1B: noise width 1σₖ; 60 solutions.
    - Stage 2A: noise width 3σₖ; 40 solutions.
    - Stage 2B: noise width 0.5σₖ; 60 solutions.
    """

    # @profile
    def assign(self, data: ShiftData) -> AssignmentResult:
        orig_data = copy(data)

        incs = None
        high_confidences = None
        medium_confidences = None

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

            for _ in tqdm(range(num_solutions)):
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
                assignments.append(result.assignments)
                # List of pandas dataframes SS_name and Res_name

            # Keep only the assignments that are consistent across all assignments in this stage
            consistent_assignments = assignments[0]
            for assignment in assignments[1:]:
                consistent_assignments = pd.merge(
                    consistent_assignments,
                    assignment,
                    on=['SS_name', 'Res_name'],
                    how='inner',
                )

            incs = pd.DataFrame(
                consistent_assignments[['SS_name', 'Res_name']].to_records(
                    index=False
                ),
                columns=['SS_name', 'Res_name'],
            )

            if high_confidences is None and noise_width == 3:
                high_confidences = incs   # High confidences are the first stage's consistent assignments. The ones that don't change under 3 sigma noise at all with no prior information

            if medium_confidences is None and noise_width == 1:
                # Medium confidences appear in 90% of assignments at 1 sigma noise, but not in the high confidence set
                counts = pd.concat(
                    [
                        assignment[['SS_name', 'Res_name']].drop_duplicates()
                        for assignment in assignments
                    ],
                    ignore_index=True,
                ).value_counts()
                medium_confidences = counts[
                    counts >= 0.9 * num_solutions
                ].reset_index()[['SS_name', 'Res_name']]

            if current_stage == 1 and len(incs) > len(orig_inc):
                current_stage = 0
                continue
            if current_stage == 3 and len(incs) > len(orig_inc):
                current_stage = 2
                continue

            current_stage += 1

            if current_stage >= len(stages):
                break

        # Label only pairs present in the final assignment, giving High precedence.
        final_result = super().assign(orig_data, included_pairs=incs)
        pair_columns = ['SS_name', 'Res_name']
        final_pairs = pd.MultiIndex.from_frame(
            final_result.assign_df[pair_columns]
        )
        high_pairs = pd.MultiIndex.from_frame(high_confidences[pair_columns])
        medium_pairs = pd.MultiIndex.from_frame(
            medium_confidences[pair_columns]
        )
        real_pairs = (
            ~final_result.assign_df['Dummy_SS'].fillna(False).astype(bool)
            & ~final_result.assign_df['Dummy_res'].fillna(False).astype(bool)
        ).to_numpy()
        final_result.assign_df['Confidence'] = np.select(
            [
                real_pairs & final_pairs.isin(high_pairs),
                real_pairs & final_pairs.isin(medium_pairs),
            ],
            ['High', 'Medium'],
            default='Undefined',
        )
        final_result.confidence = final_result.assign_df[
            pair_columns + ['Confidence']
        ].copy()

        return final_result
