"""Numerical iteration state, local to a single triplet assignment."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def normalise_triplet_values(values):
    # DataFrame.copy/to_numpy(copy=True) used column-major storage in this loop.
    values = np.array(values, dtype=float, copy=True, order='F')
    # These values remain finite and bounded after each guarded division, so
    # repeated NaN masks and copies can be avoided without changing the sums.
    bounded = (
        np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
    )
    reduce = np.sum if bounded else np.nansum
    for _ in range(20):
        sums = reduce(values, axis=0)
        sums[sums == 0] = 1
        values /= sums
        sums = reduce(values, axis=1)
        sums[sums == 0] = 1
        values /= sums[:, None]
    return values


def log_probability_values(values):
    zeroes = values == 0
    if zeroes.any():
        positive = values[values > 0]
        values[zeroes] = min(
            positive.min() if positive.size else np.nan, 1e-200
        )
    return np.log10(values)


def _pandas_sum(values, axis):
    if np.isnan(values).any():
        # pandas' missing-value mask copies the block before reduction.
        values = np.array(values, order='F' if axis == 0 else 'C', copy=True)
        values[np.isnan(values)] = 0
    return values.sum(axis=axis)


def triplet_probability_values(
    probability, allowed, weight, normalise_by=None
):
    left = np.array(allowed.T.dot(probability), order='F')
    right = np.array(allowed.dot(probability), order='F')
    left[~(np.nansum(left, axis=1) > 0)] = 1
    right[~(np.nansum(right, axis=1) > 0)] = 1
    shifted_left = np.ones_like(left)
    shifted_right = np.ones_like(right)
    shifted_left[:, 1:] = left[:, :-1]
    shifted_right[:, :-1] = right[:, 1:]
    shifted_left[np.isnan(shifted_left)] = 1
    shifted_right[np.isnan(shifted_right)] = 1
    # pandas operates on transposed blocks. Keep that layout and operation order
    # so subsequent reductions do not perturb tied assignment scores.
    result = (
        shifted_left.T**weight * probability.T * shifted_right.T**weight
    ).T
    if normalise_by == 'SS':
        sums = _pandas_sum(result, 1)
        sums[sums == 0] = 1
        result = (result.T / sums).T
    elif normalise_by == 'Res':
        result = (result.T / _pandas_sum(result, 0)[:, None]).T
    return result


@dataclass
class ArrayAssignment:
    rows: np.ndarray
    columns: np.ndarray
    free_rows: np.ndarray
    free_columns: np.ndarray
    table_order: np.ndarray
    metrics: dict = None


class TripletArrayState:
    """Prepare labels and output columns once; never shared across assign calls."""

    def __init__(
        self,
        obs,
        preds,
        probability,
        config,
        included_pairs,
        matrices,
        classify,
        table_builder,
    ):
        self.config = config
        self.classify = classify
        self.table_builder = table_builder
        self.obs_frame = obs
        self.pred_frame = preds
        self.rows = probability.index.rename('SS_name')
        self.columns = probability.columns.rename('Res_name')
        obs_order = pd.Index(obs['SS_name']).get_indexer(self.rows)
        pred_order = pd.Index(preds['Res_name']).get_indexer(self.columns)
        if (obs_order < 0).any() or (pred_order < 0).any():
            raise ValueError(
                'Probability matrix labels must match the prepared shifts'
            )
        self.observed = {c: obs[c].to_numpy()[obs_order] for c in obs.columns}
        self.predicted = {
            c: preds[c].to_numpy()[pred_order] for c in preds.columns
        }
        self.obs_dtypes = obs.dtypes.to_dict()
        self.pred_dtypes = preds.dtypes.to_dict()
        self.obs_columns = [
            c for c in obs.columns if c in config.atom_set or c == 'Dummy_SS'
        ]
        self.pred_columns = [c for c in preds.columns if c in config.atom_set]
        self.previous = self.columns.get_indexer(self.predicted['Res_name_m1'])
        self.following = self.columns.get_indexer(
            self.predicted['Res_name_p1']
        )
        self.matrices = None
        self.allowed = None
        if matrices is not None:
            self.matrices = tuple(
                m.reindex(index=self.rows, columns=self.rows).to_numpy()
                for m in matrices
            )
            self.allowed = self.matrices[2]
        self.included = None
        self.fixed_rows = np.array([], dtype=int)
        self.fixed_columns = np.array([], dtype=int)
        if included_pairs is not None:
            conflicts = included_pairs['SS_name'].duplicated(
                keep=False
            ) | included_pairs['Res_name'].duplicated(keep=False)
            if conflicts.any():
                config.logger.warning(
                    'Warning: entries in inc conflict with one another - dropping conflicts'
                )
            self.included = included_pairs.loc[~conflicts].copy()
            self.fixed_rows = self.rows.get_indexer(self.included['SS_name'])
            self.fixed_columns = self.columns.get_indexer(
                self.included['Res_name']
            )
            if (self.fixed_rows < 0).any() or (self.fixed_columns < 0).any():
                raise KeyError(
                    'Included assignment labels are absent from the prepared shifts'
                )
        self.free_rows = np.flatnonzero(
            ~np.isin(np.arange(len(self.rows)), self.fixed_rows)
        )
        self.free_columns = np.flatnonzero(
            ~np.isin(np.arange(len(self.columns)), self.fixed_columns)
        )

    def solve(self, scores):
        reduced = (
            scores
            if self.included is None
            else scores[np.ix_(self.free_rows, self.free_columns)]
        )
        r, c = linear_sum_assignment(-1 * reduced)
        free_rows, free_columns = self.free_rows[r], self.free_columns[c]
        rows = np.concatenate([self.fixed_rows, free_rows])
        columns = np.concatenate([self.fixed_columns, free_columns])
        order = np.argsort(self.columns.to_numpy()[columns], kind='quicksort')
        rows, columns = rows[order], columns[order]
        residue_numbers = self.predicted['Res_N'][columns]
        missing = pd.isna(residue_numbers)
        present = np.flatnonzero(~missing)
        table_order = np.concatenate(
            [
                present[
                    np.argsort(residue_numbers[present], kind='quicksort')
                ],
                np.flatnonzero(missing),
            ]
        )
        record = ArrayAssignment(
            rows, columns, free_rows, free_columns, table_order
        )
        self.config.logger.info(
            'Finished calculating best assignment based on predictions'
        )
        return record

    def add_consistency(self, record):
        rows, columns = (
            record.rows[record.table_order],
            record.columns[record.table_order],
        )
        if self.matrices is None:
            record.metrics = {
                'Max_mismatch_m1': np.full(len(rows), np.nan),
                'Max_mismatch_p1': np.full(len(rows), np.nan),
                'Num_good_links_m1': np.zeros(len(rows), dtype=int),
                'Num_good_links_p1': np.zeros(len(rows), dtype=int),
                'Confidence': np.full(len(rows), 'Undefined'),
            }
            return record
        assigned_rows = np.full(len(self.columns), -1, dtype=int)
        assigned_rows[record.columns] = record.rows

        def neighbour_rows(neighbours):
            positions = neighbours[columns]
            result = np.full(len(rows), -1, dtype=int)
            valid = positions >= 0
            result[valid] = assigned_rows[positions[valid]]
            return result

        previous = neighbour_rows(self.previous)
        following = neighbour_rows(self.following)

        def lookup(matrix, first, second):
            valid = (first >= 0) & (second >= 0)
            values = matrix[first[valid], second[valid]]
            if valid.all():
                return values
            result = np.full(len(rows), np.nan)
            result[valid] = values
            return result

        mismatch, consistent, allowed = self.matrices
        mismatch_m1 = lookup(mismatch, previous, rows)
        mismatch_p1 = lookup(mismatch, rows, following)
        good_m1 = lookup(consistent, previous, rows)
        good_p1 = lookup(consistent, rows, following)
        good_m1 = np.where(pd.isna(good_m1), 0, good_m1)
        good_p1 = np.where(pd.isna(good_p1), 0, good_p1)
        record.metrics = {
            'Max_mismatch_m1': mismatch_m1,
            'Max_mismatch_p1': mismatch_p1,
            'Max_mismatch': np.fmax(mismatch_m1, mismatch_p1),
            'Num_good_links_m1': good_m1,
            'Num_good_links_p1': good_p1,
            'Num_good_links': good_m1 + good_p1,
            'Confidence': self.classify(
                good_m1,
                good_p1,
                lookup(allowed, previous, rows) == 0,
                lookup(allowed, rows, following) == 0,
            ),
        }
        self.config.logger.info('Finished checking assignment consistency')
        return record

    def matching_frame(self, record):
        matching = pd.DataFrame(
            {
                'SS_name': self.rows[record.free_rows],
                'Res_name': self.columns[record.free_columns],
            }
        )
        if self.included is not None:
            matching = pd.concat([self.included, matching])
        return matching.sort_values('Res_name').reset_index(drop=True)

    def assignment_frame(self, record, base_scores):
        rows, columns = (
            record.rows[record.table_order],
            record.columns[record.table_order],
        )
        extras = (
            set()
            if self.included is None
            else set(self.included.columns).difference({'SS_name', 'Res_name'})
        )
        added = set(
            ['Res_N', 'Res_type', 'Pred_N', 'Pred_name', 'Dummy_res']
            + self.obs_columns
            + self.pred_columns
        )
        added.update(
            c + '_pred' for c in self.pred_columns if c in self.obs_columns
        )
        if extras.intersection(added):
            frame = self.table_builder(
                self.obs_frame,
                self.pred_frame,
                pd.DataFrame(
                    base_scores, index=self.rows, columns=self.columns
                ),
                self.matching_frame(record),
            )
            if self.matrices is None:
                for name, values in record.metrics.items():
                    frame[name] = values
                return frame
            metrics = pd.DataFrame(
                {
                    'SS_name': frame['SS_name'].to_numpy(),
                    'Res_name': frame['Res_name'].to_numpy(),
                    **record.metrics,
                }
            )
            return frame.merge(metrics, how='left')
        data = {
            'Res_name': self.columns[columns],
            'Res_N': self.predicted['Res_N'][columns],
            'Res_type': self.predicted['Res_type'][columns],
            'SS_name': self.rows[rows],
            'Pred_N': self.predicted['Pred_N'][columns],
            'Pred_name': self.predicted['Pred_name'][columns],
            'Dummy_res': self.predicted['Dummy_res'][columns],
        }
        if self.included is not None:
            extras = set(self.included.columns).difference(
                {'SS_name', 'Res_name'}
            )
            if extras:
                matching = self.matching_frame(record)
                data.update(
                    {
                        c: matching[c].to_numpy()[record.table_order]
                        for c in extras
                    }
                )
        data.update({c: self.observed[c][rows] for c in self.obs_columns})
        data.update(
            {
                c + '_pred'
                if c in self.obs_columns
                else c: self.predicted[c][columns]
                for c in self.pred_columns
            }
        )
        for c in ['Res_N', 'Res_type', 'Pred_N', 'Pred_name', 'Dummy_res']:
            if pd.api.types.is_extension_array_dtype(self.pred_dtypes[c]):
                data[c] = pd.array(data[c], dtype=self.pred_dtypes[c])
        for c in self.obs_columns:
            if pd.api.types.is_extension_array_dtype(self.obs_dtypes[c]):
                data[c] = pd.array(data[c], dtype=self.obs_dtypes[c])
        for c in self.pred_columns:
            if pd.api.types.is_extension_array_dtype(self.pred_dtypes[c]):
                key = c + '_pred' if c in self.obs_columns else c
                data[key] = pd.array(data[key], dtype=self.pred_dtypes[c])
        data['Log_prob'] = base_scores[rows, columns]
        overlap = set(data).intersection(record.metrics)
        if overlap:
            frame = pd.DataFrame(data)
            metrics = pd.DataFrame(
                {
                    'SS_name': data['SS_name'],
                    'Res_name': data['Res_name'],
                    **record.metrics,
                }
            )
            return frame.merge(metrics, how='left')
        data.update(record.metrics)
        frame = pd.DataFrame(data)
        if self.matrices is None:
            frame.index = pd.Index(data['SS_name'], name='index')
        return frame
