"""
https://huggingface.co/datasets/hws-lab/rBMRB
"""

import contextlib
import os
from pathlib import Path
from typing import Optional

import Bio
import pynmrstar
from datasets import load_dataset

from modules.analysis import sequence_length
from modules.bmrb import process_bmrb, with_psipred_dir


@with_psipred_dir
def get_rbmrb(
    data_dir: Optional[Path] = None,
    number: Optional[int] = None,
    split: str = 'train',
    psipred_dir: Optional[Path] = None,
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

    bmrb_ids = []
    while len(bmrb_ids) < number and len(keys) > 0:
        key = keys.pop(0)

        if not silent_process_bmrb(
            bmrb_id=key, data_dir=data_dir / key, psipred_dir=psipred_dir
        ):
            continue

        if not analyse_bmrb(bmrb_id=key, data_dir=data_dir / key):
            continue

        bmrb_ids.append(key)

    return bmrb_ids


def analyse_bmrb(
    bmrb_id: str,
    data_dir: Path,
):
    # Analyse bmrb data and discard useless results
    # Checks:
    # 1) If there are significantly less 15N chemical shifts than expected, discard

    sequence = next(
        Bio.SeqIO.parse(data_dir / f'{bmrb_id}.fasta', 'fasta')
    ).seq
    length = sequence_length(data_dir / f'{bmrb_id}.fasta')
    n_length = length
    n_length -= sequence.count(
        'P'
    )   # Remove prolines from length (they don't have nitrogen shifts as they are imino acids)
    n_length -= 1   # Remove N-terminal residue from length (it doesn't have a nitrogen shift as it is an amino acid)
    ca_length = length
    cb_length = length
    cb_length -= sequence.count(
        'G'
    )   # Remove glycines from length (they don't have CB shifts as they are achiral)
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

    # if len(count_n_residues) < n_length * 0.9:
    #     print(f"Discarding {bmrb_id} due to insufficient 15N chemical shifts ({len(count_n_residues)}/{n_length})")
    #     return False

    # if len(count_ca_residues) < length * 0.9:
    #     print(f"Discarding {bmrb_id} due to insufficient 13C chemical shifts ({len(count_ca_residues)}/{length})")
    #     return False

    # if len(count_cb_residues) < length * 0.9:
    #     print(f"Discarding {bmrb_id} due to insufficient 13C chemical shifts ({len(count_cb_residues)}/{length})")
    #     return False

    if len(count_n_residues) < n_length * 0.1:
        print(
            f'Discarding {bmrb_id} due to insufficient 15N chemical shifts ({len(count_n_residues)}/{n_length})'
        )
        return False

    if len(count_ca_residues) < ca_length * 0.1:
        print(
            f'Discarding {bmrb_id} due to insufficient 13C chemical shifts ({len(count_ca_residues)}/{ca_length})'
        )
        return False

    if len(count_cb_residues) < cb_length * 0.1:
        print(
            f'Discarding {bmrb_id} due to insufficient 13C chemical shifts ({len(count_cb_residues)}/{cb_length})'
        )
        return False

    return True


def silent_process_bmrb(
    bmrb_id: str,
    data_dir: Path,
    psipred_dir: Optional[Path] = None,
):
    try:
        with open(os.devnull, 'w') as f:
            with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                return process_bmrb(
                    bmrb_id=bmrb_id, data_dir=data_dir, psipred_dir=psipred_dir
                )

    except Exception as e:
        print(f'Error processing {bmrb_id}: {e}')
        return False
