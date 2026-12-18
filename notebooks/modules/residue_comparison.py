"""Compare SNAPS and MARS assignments at each target residue.

Example (from a notebook with ``notebooks`` on sys.path)::

    from modules.residue_comparison import read_snaps, read_mars, compare_residues
    comparison = compare_residues({
        'triplet': read_snaps(triplet_path),
        'mars': read_mars(mars_assignment_aa_path),
    })

Assignment IDs must refer to the same input spin systems across runs for
agreement to be meaningful. For differently named inputs, pass an explicit
``id_map`` to either reader. Missing assignments are never counted as agreement.
"""

import re
from pathlib import Path

import pandas as pd

from modules.results import AA3, read_test_result

_COLUMNS = ['residue_number', 'residue_name', 'assignment', 'confidence']


def read_snaps(path, *, id_map=None):
    """Read a SNAPS result into one row per target residue.

    ``id_map``, if supplied, maps original spin-system names to shared IDs.
    Unassigned or dummy spin systems have a missing assignment.
    """
    result = read_test_result(Path(path))
    # Dummy_res identifies a spin system assigned to a dummy residue; Dummy_SS
    # identifies a real residue without an assigned spin system.
    result = result.loc[~result['Dummy_res']].copy()
    result['assignment'] = result['SS_name'].where(~result['Dummy_SS'])
    if id_map is not None:
        result['assignment'] = result['assignment'].map(id_map)
        missing = (
            result['SS_name'].notna()
            & ~result['Dummy_SS']
            & result['assignment'].isna()
        )
        if missing.any():
            raise ValueError(
                f"Missing spin-system IDs in id_map: {result.loc[missing, 'SS_name'].tolist()}"
            )
    result['confidence'] = result['Confidence']
    return result[_COLUMNS].reset_index(drop=True)


def read_mars(path, *, id_map=None):
    """Read MARS ``assignment_AA.out``, including unassigned residues.

    MARS peak IDs (e.g. ``AR_1_GLY``) are preserved unless ``id_map`` maps
    them to the same spin-system identifiers used by the other input.
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        target = re.fullmatch(r'([A-Za-z]{3})_(-?\d+)', fields[0])
        if not target:
            continue
        name, number = target.groups()
        assignment = (
            fields[1] if len(fields) > 1 and fields[1] != '-' else None
        )
        confidence = (
            fields[2].strip('()')
            if assignment and len(fields) > 2 and fields[2] != '-'
            else None
        )
        if assignment is not None and id_map is not None:
            if assignment not in id_map or pd.isna(id_map[assignment]):
                raise ValueError(
                    f'Missing spin-system ID in id_map: {assignment!r}'
                )
            assignment = id_map[assignment]
        rows.append((int(number), name.upper(), assignment, confidence))
    if not rows:
        raise ValueError(f'No MARS residue rows found in {path}')
    return pd.DataFrame(rows, columns=_COLUMNS)


def normalize_bmrb_spin_systems(table, source):
    """Normalize spin-system labels produced from the same BMRB NEF input.

    SNAPS uses labels such as ``4Met`` and the MARS export uses ``AR_4_MET``.
    The number and residue type identify the original spin system, not the
    target residue. This convention is specific to these BMRB input exports.
    """
    patterns = {
        'snaps': r'(-?\d+)([A-Za-z]{1,3})',
        'mars': r'AR_(-?\d+)_([A-Za-z]{3})',
    }
    if source not in patterns:
        raise ValueError(f'Unknown BMRB spin-system source: {source!r}')
    result = table.copy()

    def normalize(value):
        if pd.isna(value):
            return pd.NA
        match = re.fullmatch(patterns[source], str(value))
        if not match:
            raise ValueError(
                f'Unexpected {source} spin-system label: {value!r}'
            )
        number, residue = match.groups()
        residue = residue.upper()
        residue = AA3.get(residue, residue)
        if residue not in AA3.values():
            raise ValueError(
                f'Unknown residue in spin-system label: {value!r}'
            )
        return f'{int(number)}_{residue}'

    result['assignment'] = result['assignment'].map(normalize)
    return result


def compare_residues(results):
    """Outer-join named assignment tables and report pairwise agreement.

    Inputs are the DataFrames returned by the readers. Columns for each input
    are named ``<name>_assignment`` and ``<name>_confidence``. Pairwise status
    is ``agree``, ``disagree``, ``<name>_only``, or ``neither``. A residue
    absent from an input is treated as unassigned. Conflicting residue names
    and duplicate residue numbers are rejected instead of silently joined.
    """
    if len(results) < 2:
        raise ValueError('Provide at least two named assignment tables')
    if any(not isinstance(name, str) or not name for name in results):
        raise ValueError('Result names must be non-empty strings')
    combined = None
    names = list(results)
    for name, table in results.items():
        missing = set(_COLUMNS) - set(table.columns)
        if missing:
            raise ValueError(f'{name}: missing columns {sorted(missing)}')
        if (
            table['residue_number'].isna().any()
            or table['residue_number'].duplicated().any()
        ):
            raise ValueError(
                f'{name}: residue numbers must be present and unique'
            )
        part = (
            table[_COLUMNS]
            .copy()
            .rename(
                columns={
                    'residue_name': f'{name}_residue_name',
                    'assignment': f'{name}_assignment',
                    'confidence': f'{name}_confidence',
                }
            )
        )
        combined = (
            part
            if combined is None
            else combined.merge(
                part, on='residue_number', how='outer', validate='one_to_one'
            )
        )
    name_columns = [f'{name}_residue_name' for name in names]
    residue_names = combined[name_columns].apply(lambda col: col.str.upper())
    if residue_names.nunique(axis=1, dropna=True).gt(1).any():
        raise ValueError(
            'Conflicting residue names for the same residue number'
        )
    combined.insert(1, 'residue_name', residue_names.bfill(axis=1).iloc[:, 0])
    combined = combined.drop(columns=name_columns)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            a, b = (
                combined[f'{left}_assignment'],
                combined[f'{right}_assignment'],
            )
            status = pd.Series('neither', index=combined.index, dtype='object')
            status.loc[a.notna() & b.isna()] = f'{left}_only'
            status.loc[a.isna() & b.notna()] = f'{right}_only'
            both = a.notna() & b.notna()
            equal = a.loc[both].eq(b.loc[both])
            status.loc[equal.index[equal]] = 'agree'
            status.loc[equal.index[~equal]] = 'disagree'
            combined[f'{left}_vs_{right}'] = status
    return combined.sort_values('residue_number').reset_index(drop=True)
