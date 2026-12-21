"""
https://huggingface.co/datasets/hws-lab/rBMRB
"""

import contextlib
import os
from pathlib import Path
from typing import Optional

import pynmrstar
from Bio import Align, SeqIO
from Bio.Data.PDBData import protein_letters_3to1_extended
from Bio.PDB import PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionException
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from datasets import load_dataset

from modules.analysis import sequence_length
from modules.bmrb import BMRBProcessingError, process_bmrb, with_psipred_dir


@with_psipred_dir
def get_rbmrb(
    data_dir: Optional[Path] = None,
    number: Optional[int] = None,
    split: str = 'train',
    psipred_dir: Optional[Path] = None,
    filter: bool = True,
    print_discard_reasons: bool = False,
):
    if split not in ['train', 'validation', 'test']:
        raise ValueError("Split doesn't exist")
    dataset = load_dataset('hws-lab/rBMRB', 'PANAV', split=split)
    keys = list(
        dict.fromkeys(
            entry_id.rsplit('_', 1)[0] for entry_id in dataset['entry_ID']
        )
    )

    if number is None:
        return keys

    if data_dir is None:
        raise ValueError('Requires data_dir')

    discard_reasons = {}
    discard_details = []

    def record_discard(category: str, reason: str) -> None:
        discard_reasons[category] = discard_reasons.get(category, 0) + 1
        if print_discard_reasons:
            discard_details.append(reason)

    bmrb_ids = []
    while len(bmrb_ids) < number and len(keys) > 0:
        if len(keys) == 0:
            print(f'Warning: Only {len(bmrb_ids)} BMRB IDs collected due to lack of available keys, fewer than requested {number}')
            break
        key = keys.pop(0)
        entry_dir = data_dir / key
        discard_file = entry_dir / f'{key}_rbmrb_discard'

        if discard_file.exists() and filter:
            category, _, reason = (
                discard_file.read_text(encoding='utf-8')
                .strip()
                .partition('\n')
            )
            retry_psipred = category == 'PSIPRED failed' or (
                category == 'BMRB processing error'
                and 'runpsipred_single' in reason
                and '[Errno 2]' in reason
            )
            if not retry_psipred:
                record_discard(
                    category or 'existing R-BMRB discard marker',
                    reason
                    or f'Discarding {key} due to {category or "an existing discard marker"}',
                )
                continue

        try:
            silent_process_bmrb(
                bmrb_id=key, data_dir=entry_dir, psipred_dir=psipred_dir
            )
        except RBMRBSequenceError as exc:
            analysis_result, discard_reason, discard_type = (
                False,
                f'Discarding {key}: {exc}',
                'sequence mismatch',
            )
        except BMRBProcessingError as exc:
            message = f'Discarding {key} due to {exc.reason}'
            if exc.detail:
                message += f': {exc.detail}'
            analysis_result, discard_reason, discard_type = (
                False,
                message,
                exc.reason,
            )
        else:
            analysis_result, discard_reason, discard_type = analyse_bmrb(
                bmrb_id=key, data_dir=entry_dir
            )

        if filter and not analysis_result:
            if discard_type != 'PSIPRED failed':
                discard_file.write_text(
                    f'{discard_type}\n{discard_reason}\n', encoding='utf-8'
                )
            record_discard(discard_type, discard_reason)
            continue

        discard_file.unlink(missing_ok=True)
        bmrb_ids.append(key)

    output_message = f'Collected {len(bmrb_ids)} BMRB IDs'
    if len(discard_reasons) > 0:
        output_message += f' (discarded: {sum(discard_reasons.values())})'
        for discard_type, count in discard_reasons.items():
            output_message += f'\n  - {count} discarded due to {discard_type}'

    if len(bmrb_ids) < number:
        output_message += f'\nWarning: Only {len(bmrb_ids)} BMRB IDs collected, fewer than requested {number}'

    if discard_details:
        output_message += '\n' + '\n'.join(discard_details)

    print(output_message)
    return bmrb_ids


def analyse_bmrb(
    bmrb_id: str,
    data_dir: Path,
) -> tuple[bool, Optional[str], Optional[str]]:

    # Analyse bmrb data and discard useless results
    # Checks:
    # 1) If there are significantly less 15N chemical shifts than expected, discard

    sequence = next(SeqIO.parse(data_dir / f'{bmrb_id}.fasta', 'fasta')).seq
    length = sequence_length(data_dir / f'{bmrb_id}.fasta')
    n_length = length
    n_length -= sequence.count(
        'P'
    )   # Remove prolines from length (they don't have nitrogen shifts as they are imino acids)
    n_length -= 1   # Remove N-terminal residue from length (it doesn't have a nitrogen shift as it is an amino acid)
    cb_length = length - sequence.count('G')  # Glycine has no Cβ atom.
    entry = pynmrstar.Entry.from_file(data_dir / f'{bmrb_id}.nef')
    count_n_residues = set()
    count_ca_residues = set()
    count_cb_residues = set()
    for loop in entry.get_loops_by_category('nef_chemical_shift'):
        tags = [tag.rsplit('.', 1)[-1].lower() for tag in loop.tags]

        chain_i = tags.index('chain_code')
        sequence_i = tags.index('sequence_code')
        atom_i = tags.index('atom_name')
        value_i = tags.index('value')
        isotope_i = tags.index('isotope_number')

        for row in loop.data:
            if row[value_i].strip() in ('', '.', '?'):
                continue

            chain = row[chain_i].strip()
            sequence_code = row[sequence_i].strip()
            atom = row[atom_i].strip().upper()
            isotope = row[isotope_i].strip()

            if isotope == '15' and atom == 'N':
                count_n_residues.add((chain, sequence_code))
            elif isotope == '13' and atom == 'CA':
                count_ca_residues.add((chain, sequence_code))
            elif isotope == '13' and atom == 'CB':
                count_cb_residues.add((chain, sequence_code))

    if len(count_n_residues) < n_length * 0.9:
        return (
            False,
            f'Discarding {bmrb_id} due to insufficient 15N chemical shifts ({len(count_n_residues)}/{n_length})',
            '15N',
        )

    if len(count_ca_residues) < length * 0.9:
        return (
            False,
            f'Discarding {bmrb_id} due to insufficient 13CA chemical shifts ({len(count_ca_residues)}/{length})',
            '13CA',
        )

    if len(count_cb_residues) < cb_length * 0.9:
        return (
            False,
            f'Discarding {bmrb_id} due to insufficient 13CB chemical shifts ({len(count_cb_residues)}/{cb_length})',
            '13CB',
        )

    from modules.analysis import read_psipred

    # Read psipred and discard anything > 10% random coil
    psipred_file = data_dir / f'{bmrb_id}_psipred.tab'
    if psipred_file.exists():
        psipred_data = read_psipred(psipred_file)
        num_random_coil = len(
            [x for x in psipred_data if x['secondary_structure'] == 'C']
        )

        if num_random_coil / len(psipred_data) > 0.4:
            return (
                False,
                f'Discarding {bmrb_id} due to excessive random coil ({num_random_coil}/{len(psipred_data)})',
                'random_coil',
            )

    return (True, None, None)


def _compare_pdb_sequence(
    pdb_file: Path, nef_fasta: Path, pdb_fasta: Path
) -> float:
    """Write chain A's coordinate sequence and return its normalized edit distance."""
    structure = PDBParser(QUIET=True).get_structure(pdb_file.stem, pdb_file)
    model = next(structure.get_models(), None)
    if model is None or 'A' not in model:
        raise ValueError(f'Expected one nonempty PDB chain A in {pdb_file}')
    pdb_sequence = ''.join(
        protein_letters_3to1_extended.get(residue.resname, 'X')
        for residue in model['A']
        if residue.id[0] == ' '
        or residue.resname in protein_letters_3to1_extended
    )
    if not pdb_sequence:
        raise ValueError(f'Expected one nonempty PDB chain A in {pdb_file}')
    record = SeqRecord(
        Seq(pdb_sequence), id=f'{pdb_file.stem}:A', description=''
    )
    SeqIO.write(record, pdb_fasta, 'fasta')
    nef_records = list(SeqIO.parse(nef_fasta, 'fasta'))
    if len(nef_records) != 1 or not nef_records[0].seq:
        raise ValueError(f'Expected one nonempty NEF sequence in {nef_fasta}')
    nef_sequence = str(nef_records[0].seq).upper()
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 0
    aligner.mismatch_score = -1
    aligner.open_gap_score = -1
    aligner.extend_gap_score = -1
    return -aligner.score(pdb_sequence, nef_sequence) / max(
        len(pdb_sequence), len(nef_sequence)
    )


class RBMRBSequenceError(ValueError):
    """The trimmed structure failed the R-BMRB sequence check."""


def _validate_structure(files: dict[str, Path]) -> None:
    nef_fasta = files['fasta_file']
    pdb_fasta = nef_fasta.with_name(f'{nef_fasta.stem}_pdb.fasta')
    try:
        difference = _compare_pdb_sequence(
            files['trimmed_pdb_file'], nef_fasta, pdb_fasta
        )
    except (OSError, ValueError, PDBConstructionException) as exc:
        raise RBMRBSequenceError(f'cannot compare sequences: {exc}') from exc
    if difference > 0.10:
        raise RBMRBSequenceError(
            f'trimmed PDB and NEF sequences differ by {difference:.1%} (maximum 10%)'
        )


def silent_process_bmrb(
    bmrb_id: str,
    data_dir: Path,
    psipred_dir: Optional[Path] = None,
):
    try:
        with open(os.devnull, 'w') as f:
            with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                return process_bmrb(
                    bmrb_id=bmrb_id,
                    data_dir=data_dir,
                    psipred_dir=psipred_dir,
                    validate_structure=_validate_structure,
                    raise_on_failure=True,
                    quiet=True,
                )

    except (RBMRBSequenceError, BMRBProcessingError):
        raise
    except Exception as exc:
        raise BMRBProcessingError('BMRB processing error', str(exc)) from exc
