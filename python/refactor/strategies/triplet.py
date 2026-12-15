from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import multivariate_normal, norm

from refactor.data_formats import AssignmentResult, ShiftData
from refactor.strategies.base import AssignmentStrategy
from refactor.strategies.registry import StrategyRegistry
from refactor.strategies.utils.misc import df_lookup
from refactor.strategies.utils.preprocessing import (
    preprocess_obs_preds_triplet,
)


def _normalise_triplet_probabilities(
    prob_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Alternately normalise columns and rows, retaining empty rows and columns."""
    values = prob_matrix.to_numpy(dtype=float, copy=True)
    for _ in range(20):
        col_sums = np.nansum(values, axis=0)
        col_sums[col_sums == 0] = 1
        values /= col_sums
        row_sums = np.nansum(values, axis=1)
        row_sums[row_sums == 0] = 1
        values /= row_sums[:, None]
    return pd.DataFrame(
        values, index=prob_matrix.index, columns=prob_matrix.columns
    )


def _normalise_initial_probabilities(
    prob_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Normalise while preserving pandas' floating-point summation order."""
    # DataFrame.to_numpy(copy=True) can change the layout and rounding of sums.
    values = np.array(
        prob_matrix.to_numpy(), dtype=float, copy=True, order='K'
    )
    if (
        not np.isfinite(values).all()
        or (values.sum(axis=0) == 0).any()
        or (values.sum(axis=1) == 0).any()
    ):
        # pandas also changes its reduction layout when masking missing values.
        # Retain those exact semantics for matrices with undefined sums.
        for _ in range(20):
            prob_matrix = prob_matrix.div(
                prob_matrix.sum(axis=0), axis='columns'
            )
            prob_matrix = prob_matrix.div(prob_matrix.sum(axis=1), axis='rows')
        return prob_matrix
    with np.errstate(divide='ignore', invalid='ignore'):
        for _ in range(20):
            values /= np.nansum(values, axis=0, keepdims=True)
            values /= np.nansum(values, axis=1, keepdims=True)
    return pd.DataFrame(
        values, index=prob_matrix.index, columns=prob_matrix.columns
    )


def _classify_link_confidence(good_m1, good_p1, bad_m1, bad_p1):
    """Classify the strength and consistency of both sequential links."""

    def strength(good, bad):
        return np.where(
            bad, 3, np.where(good > 1, 2, np.where(good > 0, 1, 0))
        )

    confidence = np.array(
        [
            ['Undefined', 'Medium', 'High', 'Unreliable'],
            ['Medium', 'High', 'High', 'Low'],
            ['High', 'High', 'High', 'Medium'],
            ['Unreliable', 'Low', 'Medium', 'Unreliable'],
        ]
    )
    return confidence[strength(good_m1, bad_m1), strength(good_p1, bad_p1)]


@StrategyRegistry.register('triplet')
class TripletStrategy(AssignmentStrategy):
    """Iterative triplet-informed assignment using sequential links."""

    def assign(
        self, data: ShiftData, included_pairs: Optional[pd.DataFrame] = None
    ) -> AssignmentResult:
        self.validate_data(data.obs_shifts, data.pred_shifts, data.sequence)
        # Algorith from snaps.py
        obs, preds = self.preprocess_obs_preds(
            data.obs_shifts, data.pred_shifts
        )
        prob_matrix = self.calc_prob_matrix(
            obs=obs, preds=preds, sequence=data.sequence
        )
        log_prob_matrix = self.calc_log_prob_matrix(prob_matrix)
        base_log_prob_matrix = log_prob_matrix.copy()
        assign_df, initial_matching = self.assign_from_preds(
            obs=obs,
            preds=preds,
            log_prob_matrix=log_prob_matrix,
            base_log_prob_matrix=base_log_prob_matrix,
            inc=included_pairs,
        )
        thresholds = {
            'CA': self.config.seq_link_threshold_ca
            if self.config.seq_link_threshold_ca is not None
            else self.config.seq_link_threshold,
            'CB': self.config.seq_link_threshold_cb
            if self.config.seq_link_threshold_cb is not None
            else self.config.seq_link_threshold,
            'C': self.config.seq_link_threshold_co
            if self.config.seq_link_threshold_co is not None
            else self.config.seq_link_threshold,
        }
        mismatch_matrices = (
            self.calc_mismatch_matrix(obs, thresholds)
            if self.sequential_atoms_present(assign_df.columns)
            else None
        )
        assign_df, initial_allowed_links = self.add_consistency_info(
            assign_df=assign_df,
            obs=obs,
            preds=preds,
            thresholds=thresholds,
            mismatch_matrices=mismatch_matrices,
        )

        triplet_prob_matrix = prob_matrix.copy()
        triplet_log_prob_matrix = log_prob_matrix.copy()
        triplet_assign_df = assign_df.copy()
        triplet_matching = initial_matching
        triplet_allowed_links_matrix = initial_allowed_links

        triplet_prob_list = [triplet_prob_matrix]
        triplet_log_prob_list = [triplet_log_prob_matrix]
        triplet_matching_list = [triplet_matching]
        triplet_assign_df_list = [triplet_assign_df]
        triplet_allowed_links_list = [triplet_allowed_links_matrix]
        for i in range(self.config.triplet_prob_iterations):
            triplet_prob_matrix = self.calc_triplet_prob_matrix(
                prob_matrix=triplet_prob_list[i],
                allowed_links_matrix=triplet_allowed_links_list[i],
                normalise_by='SS',
            )
            triplet_prob_matrix = _normalise_triplet_probabilities(
                triplet_prob_matrix
            )

            triplet_log_prob_matrix = self.calc_log_prob_matrix(
                triplet_prob_matrix
            )
            triplet_assign_df, triplet_matching = self.assign_from_preds(
                obs=obs,
                preds=preds,
                log_prob_matrix=triplet_log_prob_matrix,
                base_log_prob_matrix=base_log_prob_matrix,
                inc=included_pairs,
            )
            (
                triplet_assign_df,
                triplet_allowed_links_matrix,
            ) = self.add_consistency_info(
                assign_df=triplet_assign_df,
                obs=obs,
                preds=preds,
                thresholds=thresholds,
                mismatch_matrices=mismatch_matrices,
            )

            triplet_prob_list += [triplet_prob_matrix]
            triplet_log_prob_list += [triplet_log_prob_matrix]
            triplet_matching_list += [triplet_matching]
            triplet_assign_df_list += [triplet_assign_df]
            triplet_allowed_links_list += [triplet_allowed_links_matrix]

        return AssignmentResult(
            assignments=triplet_matching_list[-1],
            log_prob_matrix=triplet_log_prob_list[-1],
            assign_df=triplet_assign_df_list[-1],
            assign_dfs=triplet_assign_df_list,
            # mismatch_matrix=mismatch_matrix,
            confidence=assign_df[['SS_name', 'Res_name', 'Confidence']]
            if 'Confidence' in assign_df
            else None,
            metadata={
                'strategy': 'triplet',
                'config': self.config,
            },
        )

    def assign_from_preds(
        self,
        obs,
        preds,
        log_prob_matrix,
        base_log_prob_matrix,
        set_assign_df=False,
        inc=None,
        exc=None,
    ):
        """Assign the observed spin systems using predicted shifts only

        This function essentially wraps around find_best_assignment() and
        make_assign_df()
        inc: a DataFrame of (row, col) pairs which must be part of the assignment.
            First column has the index names, second has the column names.
        exc: a DataFrame of (row, col) pairs which may not be part of the assignment.
        """
        log_prob_matrix = log_prob_matrix.copy()
        base_log_prob_matrix = base_log_prob_matrix.copy()
        log_prob_matrix.index.name = 'SS_name'
        log_prob_matrix.columns.name = 'Res_name'
        matching = self.find_best_assignment(
            log_prob_matrix, maximise=True, inc=inc, exc=exc
        )
        # if not hasattr(self, '_assignment_log_prob_matrix'):
        #     self._assignment_log_prob_matrix = log_prob_matrix.copy()
        assign_df = self.make_assign_df(
            obs=obs,
            preds=preds,
            log_prob_matrix=base_log_prob_matrix,
            matching=matching,
        )

        self.config.logger.info(
            'Finished calculating best assignment based on predictions'
        )
        return (assign_df, matching)

    def add_consistency_info(
        self, assign_df, obs, preds, thresholds, mismatch_matrices=None
    ):
        """Find maximum mismatch and number of 'significant' mismatches for
        each residue
        """

        assign_df = assign_df.copy()

        # First check if there are any sequential atoms
        if self.sequential_atoms_present(assign_df.columns):
            tmp, allowed_links_matrix = self.check_matching_consistency(
                assign_df, obs, preds, thresholds, mismatch_matrices
            )
            keys = ['SS_name', 'Res_name']
            common = assign_df.columns.intersection(tmp.columns)
            if (
                set(common) == set(keys)
                and not tmp.duplicated(keys).any()
                and assign_df[keys]
                .reset_index(drop=True)
                .equals(tmp[keys].reset_index(drop=True))
            ):
                metrics = tmp.drop(columns=keys).reset_index(drop=True)
                assign_df = pd.concat(
                    [assign_df.reset_index(drop=True), metrics], axis=1
                )
            else:
                assign_df = assign_df.merge(tmp, how='left')
            self.config.logger.info('Finished checking assignment consistency')
        else:
            # You can't do a comparison without sequential atoms
            assign_df['Max_mismatch_m1'] = np.nan
            assign_df['Max_mismatch_p1'] = np.nan
            assign_df['Num_good_links_m1'] = 0
            assign_df['Num_good_links_p1'] = 0
            assign_df['Confidence'] = 'Undefined'

            self.config.logger.warning(
                "Couldn't calculate assignment confidence: "
                + 'need sequential atom information'
            )
            allowed_links_matrix = None

        return (assign_df, allowed_links_matrix)

    def sequential_atoms_present(self, atom_list):
        """Returns true if a pair of atoms in atom_list are sequential, otherwise False

        Acceptable pairs are (C, C_m1), (CA, C_Am1), (CB,C_Bm1)"""

        return any(
            atom in atom_list and atom + '_m1' in atom_list
            for atom in ('C', 'CA', 'CB')
        )

    def check_matching_consistency(
        self,
        matching,
        obs,
        preds,
        thresholds: dict,
        mismatch_matrices=None,
    ):
        """Calculate mismatch scores and assignment confidence for a given matching

        Returns a DataFrame with Res_name, SS_name and columns containing the
        mismatch with adjacent residues, the number of good links, and the
        assignment confidence based on these factors

        Parameters
        matching: a DataFrame with Res_name and SS_name columns
        thresholds: the maximum allowed mismatch for a good sequential link / Ca Cb Co
        """
        if mismatch_matrices is None:
            mismatch_matrices = self.calc_mismatch_matrix(obs, thresholds)
        (
            mismatch_matrix,
            consistent_links_matrix,
            allowed_links_matrix,
        ) = mismatch_matrices

        # Add Res_name_m1 and Res_name_p1 columns to matching DataFrame
        matching = matching.copy()
        matching.index = matching['Res_name']
        matching.index.name = None

        tmp = pd.concat(
            [matching, preds[['Res_name_m1', 'Res_name_p1']]], axis=1
        )

        # Add a SS_name_m1 and SS_name_p1 columns
        tmp['SS_name_m1'] = tmp['Res_name_m1'].map(matching['SS_name'])
        tmp['SS_name_p1'] = tmp['Res_name_p1'].map(matching['SS_name'])

        valid_m1 = tmp['SS_name_m1'].notna().to_numpy()
        valid_p1 = tmp['SS_name_p1'].notna().to_numpy()

        def lookup(matrix, rows, columns, valid):
            values = matrix.to_numpy()[
                matrix.index.get_indexer(rows[valid]),
                matrix.columns.get_indexer(columns[valid]),
            ]
            if valid.all():
                return values
            result = np.full(len(tmp), np.nan)
            result[valid] = values
            return result

        current = tmp['SS_name'].to_numpy()
        previous = tmp['SS_name_m1'].to_numpy()
        following = tmp['SS_name_p1'].to_numpy()
        mismatch_m1 = lookup(mismatch_matrix, previous, current, valid_m1)
        mismatch_p1 = lookup(mismatch_matrix, current, following, valid_p1)
        good_m1 = lookup(consistent_links_matrix, previous, current, valid_m1)
        good_p1 = lookup(consistent_links_matrix, current, following, valid_p1)
        good_m1 = np.where(pd.isna(good_m1), 0, good_m1)
        good_p1 = np.where(pd.isna(good_p1), 0, good_p1)
        allowed_m1 = lookup(allowed_links_matrix, previous, current, valid_m1)
        allowed_p1 = lookup(allowed_links_matrix, current, following, valid_p1)
        confidence = _classify_link_confidence(
            good_m1, good_p1, allowed_m1 == 0, allowed_p1 == 0
        )
        tmp = pd.DataFrame(
            {
                'SS_name': tmp['SS_name'],
                'Res_name': tmp['Res_name'],
                'Max_mismatch_m1': mismatch_m1,
                'Max_mismatch_p1': mismatch_p1,
                'Max_mismatch': np.fmax(mismatch_m1, mismatch_p1),
                'Num_good_links_m1': good_m1,
                'Num_good_links_p1': good_p1,
                'Num_good_links': good_m1 + good_p1,
                'Confidence': confidence,
            },
            index=tmp.index,
        )

        # Summarise confidence of results
        summary_str = ', '.join(
            [
                str(count) + ' ' + conf
                for conf, count in tmp['Confidence']
                .value_counts()
                .sort_values(ascending=False)
                .items()
            ]
        )
        self.config.logger.info(
            'Calculated assignment confidence: ' + summary_str
        )

        return (tmp, allowed_links_matrix)

    def calc_prob_matrix(self, obs, preds, sequence):
        prob_matrix = self._calc_prob_matrix(
            obs=obs, preds=preds, normalise_by='SS'
        )

        if self.config.use_generic_predictions:
            generic_preds = self.create_generic_predictions(
                preds=preds, sequence=sequence
            )
            generic_prob_matrix = self.calc_generic_prob_matrix(
                obs=obs,
                preds=preds,
                generic_preds=generic_preds,
                sequence=sequence,
            )
            # breakpoint()
            prob_matrix *= generic_prob_matrix
            prob_matrix = prob_matrix.div(prob_matrix.sum(axis=1), axis='rows')

        return _normalise_initial_probabilities(prob_matrix)

    def _calc_prob_matrix(
        self,
        obs,
        preds,
        atom_res_sd=None,
        glycine_CB_penalty=None,
        normalise_by=None,
        delta_correlation=None,
    ):
        """Calculate a matrix of probabilities based on matches between observed
        and predicted chemical shifts.

        The probability is the probability density, assuming prediction errors
        follow a Gaussian distribution. If delta_correlation is True, correlations
        in errors between different atom types are accounted for.
        """
        obs = obs.copy()
        preds = preds.copy()
        atoms = sorted(self.config.atom_set.intersection(obs.columns))

        prob_matrix = pd.DataFrame(1.0, index=obs.index, columns=preds.index)
        prob_matrix.index.name = 'SS_name'
        prob_matrix.columns.name = 'Res_name'

        if delta_correlation is None:
            delta_correlation = self.config.delta_correlation

        atom_sd = self.config.atom_sd

        if glycine_CB_penalty is None:
            glycine_CB_penalty = self.config.glycine_CB_penalty

        if delta_correlation:
            # Read and order the correlation parameters to match `atoms`.
            d_mean = pd.read_csv(
                self.config.delta_correlation_mean_file,
                header=None,
                index_col=0,
            ).loc[atoms, 1]

            d_cov = pd.read_csv(
                self.config.delta_correlation_cov_file,
                index_col=0,
            ).loc[atoms, atoms]

            self.config.logger.info(
                f'Imported delta_correlation info from {self.config.delta_correlation_mean_file} and {self.config.delta_correlation_cov_file}'
            )

            delta_list = []

        # Calculate the differences between every prediction and observation
        # for each atom type.
        for atom in atoms:
            observed = obs[atom].to_numpy(dtype=float, na_value=np.nan)
            predicted = preds[atom].to_numpy(dtype=float, na_value=np.nan)
            differences = predicted[None, :] - observed[:, None]
            differences[np.isnan(differences)] = 0.0
            delta_atom = pd.DataFrame(
                differences, index=obs.index, columns=preds.index
            )

            if delta_correlation:
                delta_list.append(delta_atom.values)
            else:
                if atom_res_sd is None:
                    prob_atom = pd.DataFrame(
                        norm.pdf(delta_atom, scale=atom_sd[atom]),
                        index=obs.index,
                        columns=preds.index,
                    )
                else:
                    atom2 = atom
                    if atom2 in ('C_m1', 'CA_m1', 'CB_m1'):
                        atom2 = atom2[:-3]  # Remove "_m1"
                    elif atom2 in ('N_m1', 'N_p1'):
                        atom2 = 'N'

                    # Calculate each residue type's probabilities in a NumPy
                    # array, then build the DataFrame once.
                    delta_values = delta_atom.to_numpy()
                    prob_values = np.ones(delta_values.shape, dtype=float)
                    res_indices = atom_res_sd.index.get_indexer(
                        preds['Res_type']
                    )
                    known = res_indices >= 0
                    scales = atom_res_sd[atom2].to_numpy()[res_indices[known]]
                    prob_values[:, known] = norm.pdf(
                        delta_values[:, known], scale=scales[None, :]
                    )

                    prob_atom = pd.DataFrame(
                        prob_values,
                        index=obs.index,
                        columns=preds.index,
                    )

                prob_matrix = prob_matrix * prob_atom

        if delta_correlation:
            self.config.logger.info(
                'Accounting for correlated prediction errors'
            )

            # Combine the per-atom delta matrices into one 3D array.
            delta_mat = np.array(delta_list)
            delta_mat = np.moveaxis(delta_mat, 0, -1)

            mvn = multivariate_normal(d_mean, d_cov)
            prob_matrix = pd.DataFrame(
                mvn.pdf(delta_mat),
                index=obs.index,
                columns=preds.index,
            )

        glycine_names = preds.loc[preds.Res_type == 'G', 'Res_name']
        proline_names = preds.loc[preds.Res_type == 'P', 'Res_name']
        if prob_matrix.index.is_unique and prob_matrix.columns.is_unique:
            glycine_columns = prob_matrix.columns.get_indexer(glycine_names)
            proline_rows = prob_matrix.index.get_indexer(proline_names)
            proline_columns = prob_matrix.columns.get_indexer(proline_names)
            cb_rows = cb_m1_rows = np.array([], dtype=int)
            if 'CB' in obs.columns:
                cb_rows = prob_matrix.index.get_indexer(
                    obs.loc[obs.CB.notna(), 'SS_name']
                )
                cb_m1_rows = prob_matrix.index.get_indexer(
                    obs.loc[obs.CB_m1.notna(), 'SS_name']
                )
            can_penalise = all(
                (indices >= 0).all()
                for indices in (
                    glycine_columns,
                    proline_rows,
                    proline_columns,
                    cb_rows,
                    cb_m1_rows,
                )
            )
        else:
            can_penalise = False

        if can_penalise:
            values = np.array(prob_matrix.to_numpy(), copy=True, order='K')
            values[np.ix_(cb_rows, glycine_columns)] *= glycine_CB_penalty
            values[np.ix_(cb_m1_rows, glycine_columns)] *= glycine_CB_penalty
            values[:, proline_columns] = 1e-100
            values[proline_rows, :] = 1e-100
            values[proline_rows, proline_columns] = 1.0
            values[values == 0] = 1e-100
            prob_matrix = pd.DataFrame(
                values, index=prob_matrix.index, columns=prob_matrix.columns
            )
        else:
            # Penalise matches to glycine residues if the spin system has a CB.
            if 'CB' in obs.columns:
                glycines = preds[preds.Res_type == 'G'].Res_name
                obs_CB = obs[~obs.CB.isna()].SS_name

                prob_matrix.loc[obs_CB, glycines] *= glycine_CB_penalty

                glycines_m1 = preds[preds.Res_type == 'G'].Res_name
                obs_CB_m1 = obs[~obs.CB_m1.isna()].SS_name

                prob_matrix.loc[obs_CB_m1, glycines_m1] *= glycine_CB_penalty

            # Pair up proline dummy spin systems with the appropriate residue.
            prolines = preds[preds.Res_type == 'P'].Res_name
            prob_matrix.loc[:, prolines] = 1e-100
            prob_matrix.loc[prolines, :] = 1e-100

            for x in prolines:
                prob_matrix.loc[x, x] = 1.0

            # Replace zero probabilities with a very small number.
            prob_matrix[prob_matrix == 0] = 1e-100

        if normalise_by == 'Res':
            prob_matrix = prob_matrix.div(
                prob_matrix.sum(axis=0),
                axis='columns',
            )
        elif normalise_by == 'SS':
            prob_matrix = prob_matrix.div(
                prob_matrix.sum(axis=1),
                axis='rows',
            )

        self.config.logger.info(
            'Calculated probability matrix (%dx%d)',
            prob_matrix.shape[0],
            prob_matrix.shape[1],
        )

        return prob_matrix

    def create_generic_predictions(self, preds, sequence):
        """Create a set of predicted shifts based only on residue type.
        These can be used where there are missing predictions from the structure.

        Returns a dataframe with the generic shift predictions for each residue.
        """
        generic_preds = preds.copy()
        generic_preds = generic_preds.loc[:, sequence.columns]

        # Import the average shifts for each residue type
        residue_shifts = pd.read_csv(
            self.config.generic_shift_file, index_col=0
        )

        # Create the generic shift predictions
        atom_list = ['H', 'N', 'C', 'CA', 'CB', 'HA']
        generic_values = residue_shifts.reindex(generic_preds.Res_type)[
            atom_list
        ]
        generic_preds[atom_list] = generic_values.to_numpy()

        # Create the i-1 and i+1 columns
        generic_preds.index = generic_preds.Res_name
        generic_preds.index.name = None
        preds_m1 = generic_preds[
            list(
                {
                    'C',
                    'CA',
                    'CB',
                    'N',
                    'Res_type',
                    'Res_name',
                    'Res_name_p1',
                }.intersection(generic_preds.columns)
            )
        ].copy()
        preds_m1.index = (
            preds_m1.Res_name_p1
        )  # Note _p1, because we need to transfer the chemical shift to the i+1 residue!
        generic_pred_m1s = ['C', 'CA', 'CB', 'N']
        # Make sure generic_pred_m1s are in preds_m1.columns
        generic_pred_m1s = [
            x for x in generic_pred_m1s if x in preds_m1.columns
        ]
        generic_preds = pd.merge(
            generic_preds,
            preds_m1[generic_pred_m1s],
            how='left',
            left_index=True,
            right_index=True,
            suffixes=['', '_m1'],
        )

        preds_p1 = generic_preds[
            list(
                {'N', 'Res_type', 'Res_name', 'Res_name_m1'}.intersection(
                    generic_preds.columns
                )
            )
        ].copy()
        preds_p1.index = (
            preds_p1.Res_name_m1
        )  # Note _m1, because we need to transfer the chemical shift to the i-1 residue!
        generic_preds = pd.merge(
            generic_preds,
            preds_p1[['N']],
            how='left',
            left_index=True,
            right_index=True,
            suffixes=['', '_p1'],
        )

        # Restrict to atom types in preds
        col_mask = generic_preds.columns.isin(preds.columns)
        generic_preds = generic_preds.loc[:, col_mask]

        return generic_preds

    def calc_generic_prob_matrix(
        self,
        obs,
        preds,
        generic_preds,
        sequence,
        only_missing_preds=True,
        normalise_by=None,
    ):
        """Calculate a probability matrix using generic shift predictions.
        This can be used in place of the probability matrix from predictions,
        or used to compensate for missing predictions.

        Parameters:
        only_missing_preds: if True, only generic predictions from atoms with
        missing predicted shifts are used.

        Returns
        The probability matrix"""
        generic_preds = generic_preds.copy()
        preds = preds.copy()
        obs = obs.copy()

        # Remove generic predictions for atoms with a real prediction
        if only_missing_preds:
            cols = generic_preds.columns[
                generic_preds.columns.isin(self.config.atom_set)
            ]
            generic_preds[~preds.loc[:, cols].isna()] = np.nan
            # breakpoint()

        # Import average generic shifts and standard deviations
        generic_stdev = pd.read_csv(
            self.config.generic_shift_stdev_file, index_col=0
        )

        # Calculate the probability matrix
        generic_prob_matrix = self._calc_prob_matrix(
            obs=obs,
            preds=generic_preds,
            atom_res_sd=generic_stdev,
            glycine_CB_penalty=1.0,
            delta_correlation=False,
        )

        # Do the normalisation, if needed
        if normalise_by == 'Res':
            generic_prob_matrix = generic_prob_matrix.div(
                generic_prob_matrix.sum(axis=0), axis='columns'
            )
        elif normalise_by == 'SS':
            generic_prob_matrix = generic_prob_matrix.div(
                generic_prob_matrix.sum(axis=1), axis='rows'
            )

        return generic_prob_matrix

    def calc_log_prob_matrix(self, prob_matrix=None):
        """Calculate a log probability matrix from a probability matrix

        By default uses the prob_matrix stored in the SNAPS_assigner object,
        but can also be passed a different prob_matrix.

        Returns
        A DataFrame containing the log probabilities
        """
        values = prob_matrix.to_numpy()
        zeroes = values == 0
        if zeroes.any():
            positive = values[values > 0]
            replacement = min(
                positive.min() if positive.size else np.nan, 1e-200
            )
            if values.dtype == np.dtype('float64') and all(
                dtype == values.dtype for dtype in prob_matrix.dtypes
            ):
                filled = values.copy(order='K')
                filled[zeroes] = replacement
                prob_matrix.iloc[:, :] = filled
            else:
                prob_matrix[prob_matrix == 0] = replacement
        return np.log10(prob_matrix)

    def calc_mismatch_matrix(self, obs, thresholds):
        """Calculate mismatch matrices for sequential carbon shifts.

        `thresholds` maps each atom name (`C`, `CA`, `CB`) to the maximum
        allowed difference for that atom's sequential link.
        """
        obs = obs.copy()

        carbons = pd.Series(['C', 'CA', 'CB'])
        carbons_m1 = carbons + '_m1'
        seq_atoms = carbons[
            carbons.isin(obs.columns) & carbons_m1.isin(obs.columns)
        ]

        if seq_atoms.size == 0:
            self.config.logger.warning(
                'No sequential links in data - mismatch matrix not calculated.'
            )
            return (None, None, None)

        n = len(obs)
        index = pd.Index(obs['SS_name'], name='i_m1')
        columns = pd.Index(obs['SS_name'], name='i')

        mismatch_values = np.zeros((n, n), dtype=float)
        consistent_values = np.zeros((n, n), dtype=int)
        n_measured = np.zeros((n, n), dtype=int)
        n_pass = np.zeros((n, n), dtype=int)

        for atom in seq_atoms:
            threshold = thresholds[atom]
            i_atom = obs[atom].to_numpy(dtype=float, na_value=np.nan)
            i_m1_atom = obs[f'{atom}_m1'].to_numpy(
                dtype=float, na_value=np.nan
            )

            differences = np.abs(i_atom[:, None] - i_m1_atom[None, :])
            measured = ~np.isnan(differences)

            mismatch_values = np.fmax(mismatch_values, differences)
            consistent_values += differences < threshold
            n_measured += measured
            n_pass += measured & (differences < threshold)

        required = np.minimum(self.config.min_seq_links_required, n_measured)
        allowed_values = (n_pass >= required).astype(int)
        np.fill_diagonal(allowed_values, 0)

        allowed_values = allowed_values.astype(int)
        np.fill_diagonal(allowed_values, 0)

        mismatch_matrix = pd.DataFrame(
            mismatch_values, index=index, columns=columns
        )
        consistent_links_matrix = pd.DataFrame(
            consistent_values, index=index, columns=columns
        )
        allowed_links_matrix = pd.DataFrame(
            allowed_values, index=index, columns=columns
        )

        self.config.logger.info(
            'Calculated mismatch and consistent_links matrixes (%dx%d)',
            mismatch_matrix.shape[0],
            mismatch_matrix.shape[1],
        )

        return (
            mismatch_matrix,
            consistent_links_matrix,
            allowed_links_matrix,
        )

    def calc_triplet_prob_matrix(
        self, prob_matrix, allowed_links_matrix, normalise_by=None
    ):
        """Calculate the probability that each spin system is assigned to a given residue,
        summed over all possible triplets, accounting for allowed sequential links.

        """
        left_matrix = allowed_links_matrix.transpose().dot(prob_matrix)
        right_matrix = allowed_links_matrix.dot(prob_matrix)

        # A spin system with no allowed neighbour gives an all-zero row.
        # Treat that as "no information" rather than "impossible".
        def fill_empty_rows(matrix):
            values = matrix.to_numpy(copy=True)
            values[~(np.nansum(values, axis=1) > 0), :] = 1.0
            return pd.DataFrame(
                values, index=matrix.index, columns=matrix.columns
            )

        left_matrix = fill_empty_rows(left_matrix)
        right_matrix = fill_empty_rows(right_matrix)

        left_matrix = left_matrix.shift(1, axis=1).fillna(1)
        right_matrix = right_matrix.shift(-1, axis=1).fillna(1)

        # Calculate the triplet probability matrix
        w = self.config.sequential_weight
        triplet_prob_matrix = (
            left_matrix**w * prob_matrix * right_matrix**w
        )
        triplet_prob_matrix.index.name = 'SS_name'

        # Do the normalisation, if needed
        if normalise_by == 'Res':
            triplet_prob_matrix = triplet_prob_matrix.div(
                triplet_prob_matrix.sum(axis=0), axis='columns'
            )
        elif normalise_by == 'SS':
            row_sums = triplet_prob_matrix.sum(axis=1).replace(0, 1)
            triplet_prob_matrix = triplet_prob_matrix.div(
                row_sums, axis='rows'
            )

        return triplet_prob_matrix

    def make_assign_df(self, obs, preds, log_prob_matrix, matching):
        """Make a dataframe with full assignment information, given a dataframe
        of SS_name and Res_name.

        Matching may have additional columns, which will also be kept.
        """
        obs = obs.copy()
        obs.index.name = (
            'name'  # Needed to avoid error when merging dataframes.
        )
        preds = preds.copy()
        log_prob_matrix = log_prob_matrix.copy()
        valid_atoms = list(self.config.atom_set)
        extra_cols = set(matching.columns).difference({'SS_name', 'Res_name'})

        if not {'SS_name', 'Res_name'}.issubset(matching.columns):
            self.config.logger.warning(
                'Cannot make assignment dataframe, as matching'
                + ' dataframe does not have the correct columns'
            )

        metadata = ['Res_N', 'Res_type', 'Pred_N', 'Pred_name', 'Dummy_res']
        observed_columns = [
            c for c in obs.columns if c in ['Dummy_SS'] + valid_atoms
        ]
        predicted_columns = [c for c in preds.columns if c in valid_atoms]
        shared = set(observed_columns).intersection(predicted_columns)
        added_columns = set(metadata + observed_columns + predicted_columns)
        added_columns.update(c + '_pred' for c in shared)
        can_gather = (
            obs['SS_name'].is_unique
            and preds['Res_name'].is_unique
            and extra_cols.isdisjoint(added_columns)
            and set(metadata).isdisjoint(observed_columns + predicted_columns)
            and {'SS_name', 'Res_name'}.issubset(matching.columns)
        )
        if can_gather:
            assign_df = matching.reset_index(drop=True)
            predicted_rows = (
                preds.set_index('Res_name')
                .reindex(assign_df['Res_name'])
                .reset_index(drop=True)
            )
            observed_rows = (
                obs.set_index('SS_name')
                .reindex(assign_df['SS_name'])
                .reset_index(drop=True)
            )
            assign_df = pd.concat(
                [assign_df, predicted_rows[metadata]], axis=1
            )
            assign_df = assign_df[
                [
                    'Res_name',
                    'Res_N',
                    'Res_type',
                    'SS_name',
                    'Pred_N',
                    'Pred_name',
                    'Dummy_res',
                ]
                + list(extra_cols)
            ]
            predicted_atoms = predicted_rows[predicted_columns].rename(
                columns={c: c + '_pred' for c in shared}
            )
            assign_df = pd.concat(
                [assign_df, observed_rows[observed_columns], predicted_atoms],
                axis=1,
            )
        else:
            assign_df = pd.merge(
                matching,
                preds.loc[
                    :,
                    [
                        'Res_N',
                        'Res_type',
                        'Res_name',
                        'Pred_N',
                        'Pred_name',
                        'Dummy_res',
                    ],
                ],
                on='Res_name',
                how='left',
            )
            assign_df = assign_df[
                [
                    'Res_name',
                    'Res_N',
                    'Res_type',
                    'SS_name',
                    'Pred_N',
                    'Pred_name',
                    'Dummy_res',
                ]
                + list(extra_cols)
            ]
            assign_df = pd.merge(
                assign_df,
                obs.loc[
                    :, obs.columns.isin(['SS_name', 'Dummy_SS'] + valid_atoms)
                ],
                on='SS_name',
                how='left',
            )
            assign_df = pd.merge(
                assign_df,
                preds.loc[:, preds.columns.isin(valid_atoms + ['Res_name'])],
                on='Res_name',
                suffixes=('', '_pred'),
                how='left',
            )

        assign_df.index = (
            assign_df.SS_name
        )  # Needed to match Log_prob to correct row.
        assign_df.index.names = ['index']
        assign_df['Log_prob'] = df_lookup(
            log_prob_matrix, assign_df['SS_name'], assign_df['Res_name']
        )
        # Careful above not to get rows/columns confused

        assign_df = assign_df.sort_values(by='Res_N')

        return assign_df

    def find_best_assignment(
        self,
        score_matrix,
        maximise=True,
        inc=None,
        exc=None,
        exc_mask=None,
        dummy_rows=[],
        dummy_cols=[],
        return_none_all_dummy=False,
    ):
        """Use the Hungarian algorithm to find the highest scoring assignment,
        with constraints. Generalised so it can be used for assigning either
        sequentially or based on predictions.

        Returns a data frame with the index and column names of the matching.

        Parameters
        score_matrix: a pandas dataframe containing the scores, and with row and
            column labels
        maximise: if True, returns the assignment with the maximum score, otherwise return
            assignment with the minimum score
        inc: a DataFrame of (row, col) pairs which must be part of the assignment.
            First column has the index names, second has the column names.
        exc: a DataFrame of (row, col) pairs which may not be part of the assignment.
        exc_mask: a DataFrame with the same size and indexes as score_matrix.
            Contains boolean values, with True meaning an assignment is to be excluded.
            Note that it is possible to provide both exc and exc_mask
        """
        score_matrix = score_matrix.copy()

        row_name = score_matrix.index.name
        col_name = score_matrix.columns.name

        self.config.logger.debug('Started linear assignment')

        if maximise:
            penalty = -2 * score_matrix.abs().max().max()
        else:
            penalty = 2 * score_matrix.abs().max().max()
        if exc_mask is not None:
            score_matrix = score_matrix.mask(exc_mask, other=penalty)

        if inc is not None:
            # Check for conflicting entries in inc
            conflicts = inc[row_name].duplicated(keep=False) | inc[
                col_name
            ].duplicated(keep=False)
            if any(conflicts):
                self.config.logger.warning(
                    'Warning: entries in inc conflict with one another - dropping conflicts'
                )
                inc = inc[~conflicts]

            if exc is not None:
                # Check constraints are consistent
                # Get rid of any entries in exc which share a Res or SS with inc
                exc_in_inc = exc[row_name].isin(inc[row_name]) | exc[
                    col_name
                ].isin(inc[col_name])
                if any(exc_in_inc):
                    self.config.logger.warning(
                        'Some values in exc are also found in inc, so are redundant.'
                    )
                    exc = exc.loc[~exc_in_inc, :]

            # Removed fixed assignments from probability matrix and obs, preds
            # dataframes. Latter is needed if inc includes any dummy SS/res,
            # and to detect if the reduced data is entirely dummies
            score_matrix_reduced = score_matrix.drop(index=inc[row_name]).drop(
                columns=inc[col_name]
            )
            self.config.logger.debug(
                '%d assignments were fixed, %d remain to be assigned'
                % (len(inc), len(score_matrix_reduced.index))
            )
        else:
            score_matrix_reduced = score_matrix

        # If the matrix consists entirely of dummy rows or columns, the
        # assignment will not be meaningful. In this case, may want to return None
        if return_none_all_dummy:
            if dummy_rows is not None:
                if set(score_matrix_reduced.index).issubset(dummy_rows):
                    self.config.logger.debug(
                        'Score matrix includes only dummy rows'
                    )
                    return None
            if dummy_cols is not None:
                if set(score_matrix_reduced.columns).issubset(dummy_cols):
                    self.config.logger.debug(
                        'Score matrix includes only dummy columns'
                    )
                    return None

        if exc is not None:
            # Penalise excluded (row, col) pairs
            if maximise:
                penalty = -2 * score_matrix.abs().max().max()
            else:
                penalty = 2 * score_matrix.abs().max().max()

            for (
                i,
                r,
            ) in (
                exc.iterrows()
            ):  # iterates over (index, row as pd.Series) tuples
                # If one side of an exclude pair is a dummy row or column,
                # exclude *all* dummy rows and columns
                if r[col_name] in dummy_cols:
                    score_matrix_reduced.loc[r[row_name], dummy_cols] = penalty
                elif r[row_name] in dummy_rows:
                    score_matrix_reduced.loc[dummy_rows, r[col_name]] = penalty
                else:
                    score_matrix_reduced.loc[
                        r[row_name], r[col_name]
                    ] = penalty

            self.config.logger.debug(
                'Penalised %d excluded row,column pairs' % len(exc.index)
            )

        bad = ~np.isfinite(score_matrix_reduced.to_numpy())
        if bad.any():
            rows = score_matrix_reduced.index[bad.any(axis=1)].tolist()
            cols = score_matrix_reduced.columns[bad.any(axis=0)].tolist()
            self.config.logger.error(
                'Non-finite entries: %d. rows=%s cols=%s',
                bad.sum(),
                rows[:10],
                cols[:10],
            )

        if maximise:
            row_ind, col_ind = linear_sum_assignment(-1 * score_matrix_reduced)
            # -1 because linear_sum_assignment() minimises sum, but we want to
            # maximise it.
        else:
            row_ind, col_ind = linear_sum_assignment(score_matrix_reduced)

        # Construct results dataframe
        matching_reduced = pd.DataFrame(
            {
                row_name: score_matrix_reduced.index[row_ind],
                col_name: score_matrix_reduced.columns[col_ind],
            }
        )

        if inc is not None:
            matching = pd.concat([inc, matching_reduced]).sort_values(
                'Res_name'
            )
            return matching.reset_index(drop=True)
        else:
            matching_reduced = matching_reduced.sort_values('Res_name')
            return matching_reduced.reset_index(drop=True)

    def preprocess_obs_preds(self, obs, preds):
        obs, preds = preprocess_obs_preds_triplet(self.config, obs, preds)
        # Remove N_m1 and N_p1, not sure why they're there in the old one and not this one but they're not good
        preds = preds.drop(['N_m1', 'N_p1'], axis=1)
        return obs, preds

    def validate_data(
        self,
        obs: pd.DataFrame,
        preds: pd.DataFrame,
        sequence: Optional[pd.DataFrame],
    ) -> None:
        if sequence is None:
            raise ValueError(
                'Triplet strategy requires sequence, please add a sequence using --sequence_file, use a nef file that contains a sequence, or use a different strategy'
            )
