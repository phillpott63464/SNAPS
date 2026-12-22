import sys
import subprocess
from pathlib import Path

import pytest
from Bio import SeqIO
from Bio.Data.IUPACData import protein_letters_1to3
from pynmrstar import Entry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules import rbmrb
from modules.bmrb import process_bmrb
from modules.rbmrb import _compare_pdb_sequence, silent_process_bmrb


def test_psipred_uses_installed_directory_without_downloading(
    tmp_path, monkeypatch
):
    from modules import bmrb

    installed = tmp_path / 'installed'
    override = tmp_path / 'override'
    monkeypatch.setenv('SNAPS_PSIPRED_DIR', str(installed))

    def unexpected_download(*args, **kwargs):
        pytest.fail('installed PSIPRED should not be downloaded')

    monkeypatch.setattr(bmrb, 'urlopen', unexpected_download)

    @bmrb.with_psipred_dir
    def selected(psipred_dir):
        return psipred_dir

    assert selected() == installed
    assert selected(psipred_dir=override) == override


def test_run_mars_set_invokes_wrapper_without_shebang(tmp_path, monkeypatch):
    from modules import bmrb

    notebook_dir = tmp_path / 'notebooks/modules'
    notebook_dir.mkdir(parents=True)
    wrapper_dir = tmp_path / 'scripts/mars'
    wrapper_dir.mkdir(parents=True)
    wrapper = wrapper_dir / 'mars-podman'
    wrapper.write_text(
        'printf "assignment for %s\\n" "$2" > assignment_AA.out\n'
    )
    data_dir = tmp_path / 'data'
    entry_dir = data_dir / '5471'
    entry_dir.mkdir(parents=True)
    monkeypatch.setattr(bmrb, '__file__', str(notebook_dir / 'bmrb.py'))
    monkeypatch.setattr(bmrb, 'process_bmrb', lambda *a, **kw: {})

    result = bmrb.run_mars_set(['5471'], data_dir, psipred_dir=tmp_path)

    assert result['II']['5471']['assignment_AA'].read_text() == (
        'assignment for 5471.inp\n'
    )


def pdb_coordinates(sequence, chain='A'):
    return ''.join(
        f'ATOM  {index:5}  CA  {protein_letters_1to3[residue].upper()} '
        f'{chain}{index:4}    {index:8.3f}  12.000  13.000  1.00 20.00           C\n'
        for index, residue in enumerate(sequence, 1)
    )


def write_inputs(path, sequence, trimmed_sequence='ACDEFGHIKL'):
    (path / '123.nef').write_text('cached')
    (path / '123.inp').write_text('cached')
    (path / '123.fasta').write_text(f'>chain_A\n{sequence}\n')
    (path / '123.pdb').write_text(pdb_coordinates('ACDEFGHIKLGGG'))
    if trimmed_sequence is not None:
        (path / '123_aligned_trimmed.pdb').write_text(
            'SEQRES   1 A   13  ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU GLY GLY GLY\n'
            + pdb_coordinates(trimmed_sequence)
        )


@pytest.mark.parametrize(
    'sequence, expected',
    [
        ('ACDEFGHIKL', 0.0),
        ('ACDEFGHIKM', 0.1),
        ('ACDEFGHIK', 0.1),
        ('ACDEFGHIMM', 0.2),
    ],
)
def test_compare_sequences(tmp_path, sequence, expected):
    write_inputs(tmp_path, sequence)
    output = tmp_path / 'pdb.fasta'
    assert _compare_pdb_sequence(
        tmp_path / '123_aligned_trimmed.pdb', tmp_path / '123.fasta', output
    ) == pytest.approx(expected)
    assert str(SeqIO.read(output, 'fasta').seq) == 'ACDEFGHIKL'


def test_rbmrb_discards_mismatch_before_predictions(
    tmp_path, monkeypatch, capsys
):
    data_dir = tmp_path / '123'
    data_dir.mkdir()
    write_inputs(data_dir, 'ACDEFGHIMM')
    monkeypatch.setattr(
        rbmrb, 'load_dataset', lambda *a, **kw: {'entry_ID': ['123_A']}
    )
    assert (
        rbmrb.get_rbmrb(
            data_dir=tmp_path,
            number=1,
            psipred_dir=tmp_path,
            print_discard_reasons=True,
        )
        == []
    )
    assert not (data_dir / '123_break').exists()
    assert (data_dir / '123_pdb.fasta').exists()
    assert not (data_dir / '123-shiftx2.nef').exists()
    discard_file = data_dir / '123_rbmrb_discard'
    category, detail = discard_file.read_text().splitlines()
    assert category == 'sequence mismatch'
    assert '20.0%' in detail
    output = capsys.readouterr().out
    assert output.startswith('Collected 0 BMRB IDs (discarded: 1)')
    assert '20.0%' in output
    assert '1 discarded due to sequence mismatch' in output

    (data_dir / '123.fasta').write_text('>chain_A\nACDEFGHIKL\n')
    (data_dir / '123-shiftx2.nef').write_text('cached')
    (data_dir / '123_psipred.tab').write_text('cached')
    monkeypatch.setattr(rbmrb, 'analyse_bmrb', lambda **kw: (True, None, None))
    discard_file.unlink()
    assert rbmrb.get_rbmrb(
        data_dir=tmp_path, number=1, psipred_dir=tmp_path
    ) == ['123']
    assert not discard_file.exists()


def test_rbmrb_records_shiftx2_timeout(tmp_path, monkeypatch, capsys):
    from modules import bmrb

    data_dir = tmp_path / '123'
    data_dir.mkdir()
    write_inputs(data_dir, 'ACDEFGHIKL')
    monkeypatch.setattr(
        rbmrb, 'load_dataset', lambda *a, **kw: {'entry_ID': ['123_A']}
    )

    def timeout(command, **kwargs):
        assert kwargs['timeout'] == 300
        raise subprocess.TimeoutExpired(command, kwargs['timeout'])

    monkeypatch.setattr(bmrb.subprocess, 'run', timeout)
    assert rbmrb.get_rbmrb(
        data_dir=tmp_path, number=1, psipred_dir=tmp_path,
        print_discard_reasons=True,
    ) == []
    assert (data_dir / '123_rbmrb_discard').read_text().splitlines() == [
        'local SHIFTX2 timed out',
        'Discarding 123 due to local SHIFTX2 timed out: Prediction exceeded 5 minutes',
    ]
    assert '1 discarded due to local SHIFTX2 timed out' in capsys.readouterr().out
    assert not (data_dir / '123_break').exists()


def test_rbmrb_accepts_threshold_with_cached_outputs(tmp_path):
    write_inputs(tmp_path, 'ACDEFGHIKM')
    (tmp_path / '123-shiftx2.nef').write_text('cached')
    (tmp_path / '123_psipred.tab').write_text('cached')
    assert silent_process_bmrb('123', tmp_path, psipred_dir=tmp_path)
    assert (tmp_path / '123_pdb.fasta').exists()
    assert not (tmp_path / '123_break').exists()


def test_rbmrb_counts_new_and_cached_bmrb_breaks(
    tmp_path, monkeypatch, capsys
):
    from modules import bmrb

    missing_pdb = tmp_path / '123'
    missing_pdb.mkdir()
    (missing_pdb / '123.nef').write_text('cached')
    legacy = tmp_path / '456'
    legacy.mkdir()
    (legacy / '456_break').write_text('Gibberish')
    downloads = []

    def no_linked_pdb(bmrb_id, data_dir, output_file, *, quiet=False):
        downloads.append(bmrb_id)
        return False

    monkeypatch.setattr(bmrb, 'download_first_pdb_for_bmrb', no_linked_pdb)
    monkeypatch.setattr(
        rbmrb,
        'load_dataset',
        lambda *a, **kw: {'entry_ID': ['123_A', '456_A']},
    )
    for print_details in (True, False, True):
        assert (
            rbmrb.get_rbmrb(
                data_dir=tmp_path,
                number=1,
                psipred_dir=tmp_path,
                print_discard_reasons=print_details,
            )
            == []
        )
        output = capsys.readouterr().out
        assert output.startswith('Collected 0 BMRB IDs (discarded: 2)')
        assert (
            'Discarding 123 due to no linked PDB' in output
        ) == print_details
        assert '1 discarded due to no linked PDB' in output
        assert '1 discarded due to existing BMRB break marker' in output

    assert downloads == ['123']
    assert (missing_pdb / '123_rbmrb_discard').read_text().splitlines()[
        0
    ] == 'no linked PDB'
    assert (legacy / '456_rbmrb_discard').read_text().splitlines()[
        0
    ] == 'existing BMRB break marker'
    assert process_bmrb('123', missing_pdb, psipred_dir=tmp_path) is None


def test_rbmrb_skips_cached_missing_psipred_and_mismatches(
    tmp_path, monkeypatch
):
    for key in ('123', '456'):
        (tmp_path / key).mkdir()
    old_marker = tmp_path / '123/123_rbmrb_discard'
    old_marker.write_text(
        'BMRB processing error\nDiscarding 123: [Errno 2] No such file '
        "or directory: '/tmp/psipred/runpsipred_single'\n"
    )
    mismatch = tmp_path / '456/456_rbmrb_discard'
    mismatch.write_text('sequence mismatch\nDiscarding 456\n')
    monkeypatch.setattr(
        rbmrb,
        'load_dataset',
        lambda *a, **kw: {'entry_ID': ['456_A', '123_A']},
    )
    calls = []
    monkeypatch.setattr(
        rbmrb, 'silent_process_bmrb', lambda **kw: calls.append(kw['bmrb_id'])
    )
    monkeypatch.setattr(rbmrb, 'analyse_bmrb', lambda **kw: (True, None, None))
    assert rbmrb.get_rbmrb(
        data_dir=tmp_path, number=1, psipred_dir=tmp_path
    ) == []
    assert calls == []
    assert old_marker.exists()
    assert mismatch.exists()


def test_rbmrb_caches_psipred_failures(tmp_path, monkeypatch):
    from modules.bmrb import BMRBProcessingError

    entry = tmp_path / '123'
    entry.mkdir()
    monkeypatch.setattr(
        rbmrb, 'load_dataset', lambda *a, **kw: {'entry_ID': ['123_A']}
    )

    calls = []

    def fail(**kwargs):
        calls.append(kwargs['bmrb_id'])
        raise BMRBProcessingError('PSIPRED failed', 'missing executable')

    monkeypatch.setattr(rbmrb, 'silent_process_bmrb', fail)
    assert (
        rbmrb.get_rbmrb(data_dir=tmp_path, number=1, psipred_dir=tmp_path)
        == []
    )
    assert (entry / '123_rbmrb_discard').read_text().startswith('PSIPRED failed\n')
    assert rbmrb.get_rbmrb(data_dir=tmp_path, number=1, psipred_dir=tmp_path) == []
    assert calls == ['123']


def test_pdb_without_seqres_uses_coordinates(tmp_path):
    write_inputs(tmp_path, 'AC')
    (tmp_path / '123.pdb').write_text(
        'ATOM      1  CA  ALA A   1      11.000  12.000  13.000  1.00 20.00           C\n'
        'ATOM      2  CA  CYS A   2      12.000  12.000  13.000  1.00 20.00           C\n'
        'END\n'
    )
    assert (
        _compare_pdb_sequence(
            tmp_path / '123.pdb',
            tmp_path / '123.fasta',
            tmp_path / 'pdb.fasta',
        )
        == 0
    )


def test_rbmrb_rejects_missing_chain_a(tmp_path):
    write_inputs(tmp_path, 'ACDEFGHIKL')
    (tmp_path / '123_aligned_trimmed.pdb').write_text(
        pdb_coordinates('GGG', 'B')
    )
    with pytest.raises(rbmrb.RBMRBSequenceError, match='chain A'):
        silent_process_bmrb('123', tmp_path, psipred_dir=tmp_path)


@pytest.mark.parametrize('rbmrb_entry', [False, True])
def test_process_aligns_and_trims_before_shiftx2(
    tmp_path, monkeypatch, rbmrb_entry
):
    from modules import bmrb

    sequence = 'ACDEFGHIKL' if rbmrb_entry else 'ACDEFGHIMM'
    write_inputs(tmp_path, sequence, trimmed_sequence=None)
    (tmp_path / '123.nef').write_text(
        'data_123\n\nsave_nef_molecular_system\n'
        '_nef_molecular_system.sf_category nef_molecular_system\n'
        '_nef_molecular_system.sf_framecode nef_molecular_system\nsave_\n'
    )
    (tmp_path / '123_psipred.tab').write_text('cached')
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if Path(command[0]).name == 'shiftx2.sh':
            kwargs['stdout'].write(b'NUM,RES,ATOMNAME,SHIFT\n1,A,CA,52.0\n')
            return
        output = Path(command[command.index('--out') + 1])
        sequence = 'ACDEFGHIKLGGG' if command[2] == 'align' else 'ACDEFGHIKL'
        output.write_text(pdb_coordinates(sequence))

    monkeypatch.setattr(bmrb.subprocess, 'run', run)
    process = silent_process_bmrb if rbmrb_entry else process_bmrb
    result = process('123', tmp_path, psipred_dir=tmp_path)
    assert result is not None
    align, trim, predict = commands
    assert align[2] == 'align'
    assert trim[2] == 'trim'
    assert Path(predict[0]).name == 'shiftx2.sh'
    assert Path(predict[1]) == result['trimmed_pdb_file'].resolve()
    pdb_fasta = tmp_path / '123_pdb.fasta'
    if rbmrb_entry:
        assert str(SeqIO.read(pdb_fasta, 'fasta').seq) == sequence
    else:
        assert not pdb_fasta.exists()
    entry = Entry.from_file(result['shiftx2_file'])
    assert (
        entry.get_saveframe_by_name('nef_molecular_system').name
        == 'nef_molecular_system'
    )
    shifts = entry.get_saveframe_by_name('nef_chemical_shift_list_shiftx2')
    assert shifts.get_loop('nef_chemical_shift').data == [
        ['A', '1', 'ALA', 'CA', '52.0', '.', '.', '.'],
    ]


@pytest.mark.parametrize('quiet', [True, False])
def test_process_bmrb_controls_subprocess_and_failure_output(
    tmp_path, monkeypatch, capsys, quiet
):
    from modules import bmrb

    write_inputs(tmp_path, 'ACDEFGHIKL', trimmed_sequence=None)
    seen = []

    def fail(command, **kwargs):
        seen.append(kwargs['stderr'])
        raise OSError('alignment failed')

    monkeypatch.setattr(bmrb.subprocess, 'run', fail)
    kwargs = {} if quiet else {'quiet': False}
    assert process_bmrb('123', tmp_path, psipred_dir=tmp_path, **kwargs) is None
    assert seen == [bmrb.subprocess.DEVNULL if quiet else None]
    output = capsys.readouterr()
    assert output.out == ''
    assert ('alignment failed' in output.err) is not quiet


def test_outer_psipred_setup_is_silent(tmp_path, monkeypatch):
    import io
    from unittest.mock import MagicMock

    from modules import bmrb

    monkeypatch.delenv('SNAPS_PSIPRED_DIR', raising=False)
    monkeypatch.setattr(bmrb, 'urlopen', lambda *a, **kw: io.BytesIO(b'archive'))
    digest = MagicMock()
    digest.hexdigest.return_value = bmrb.PSIPRED_SHA256
    monkeypatch.setattr(bmrb.hashlib, 'sha256', lambda *a: digest)
    archive = MagicMock()
    monkeypatch.setattr(bmrb.tarfile, 'open', lambda *a, **kw: archive)
    commands = []
    monkeypatch.setattr(
        bmrb.subprocess, 'run', lambda command, **kwargs: commands.append(kwargs)
    )

    @bmrb.with_psipred_dir
    def outer(psipred_dir):
        return psipred_dir

    outer()
    assert len(commands) == 2
    assert all(
        command['stdout'] == bmrb.subprocess.DEVNULL
        and command['stderr'] == bmrb.subprocess.DEVNULL
        for command in commands
    )
