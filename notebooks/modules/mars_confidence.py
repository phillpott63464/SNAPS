"""Run the MARS confidence variants on the same benchmark inputs."""

import contextlib
import os
from pathlib import Path

import numpy as np
from refactor.SNAPSconfig import build_config
from refactor.SNAPSpipeline import run_pipeline
from tqdm import tqdm

from modules.bmrb import process_bmrb

STRATEGIES = (
    'mars',
    'mars-confidence-triplet',
    'mars-confidence-non-diagonal',
    'mars-confidence-triplet-non-diagonal',
)


def run_mars_confidence_set(bmrb_ids, data_dir: Path, output_dir: Path):
    """Return files in the structure expected by ``assignment_table``.

    Each strategy starts from the same per-protein seed. Results are cached in
    a dedicated directory, distinct from the old post-analyzed benchmark.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = {}
    for bmrb_id in tqdm(bmrb_ids, desc='Proteins'):
        bmrb_id = str(bmrb_id)
        output[bmrb_id] = {}
        files = process_bmrb(bmrb_id, data_dir / bmrb_id)
        if files is None:
            continue
        for strategy in STRATEGIES:
            result_file = output_dir / bmrb_id / f'{strategy}.txt'
            result_file.parent.mkdir(parents=True, exist_ok=True)
            output[bmrb_id][strategy] = {'result_file': result_file, **files}
            if result_file.exists():
                continue
            config = build_config(
                cli_overrides={
                    'obs_file': files['nef_file'],
                    'pred_file': f'{files["shiftx2_file"]}:shiftx2',
                    'sequence_file': files['fasta_file'],
                    'SS_num': True,
                    'output_type': 'snaps',
                    'strategy': strategy,
                    'non_diagonal': False,
                    'seq_link_threshold_ca': 0.0180,
                    'seq_link_threshold_cb': 0.0116,
                    'seq_link_threshold_co': 0.0285,
                    'sequential_weight': 3.51,
                    'output_file': result_file,
                }
            )
            # Preserve the calling notebook's random state.
            random_state = np.random.get_state()
            try:
                np.random.seed(int(bmrb_id))
                with open(os.devnull, 'w') as devnull:
                    with contextlib.redirect_stdout(
                        devnull
                    ), contextlib.redirect_stderr(devnull):
                        run_pipeline(config)
            finally:
                np.random.set_state(random_state)
    return output
