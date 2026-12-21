"""Reproduce the MARS comparison on the public SNAPS test set.

The notebook deliberately keeps orchestration and presentation here. Parsers,
downloaders, statistics, and plotting live in ``notebooks.modules`` so they can
be reused by other analyses.
"""

import marimo

__generated_with = '0.25.2'
app = marimo.App(width='medium')


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    from modules.analysis import compare_results, plot_comparisons_big
    from modules.mars import get_mars_data
    from modules.rbmrb import get_rbmrb
    from modules.results import assignment_table
    from modules.test_sets import run_snaps_mars_triplet_confidence_strategy

    return (
        Path,
        assignment_table,
        compare_results,
        get_mars_data,
        get_rbmrb,
        mo,
        plot_comparisons_big,
        run_snaps_mars_triplet_confidence_strategy,
    )


@app.cell
def _(Path, get_rbmrb):
    DATA_DIR = Path(__file__).resolve().parent / 'mars_test_set'
    OUTPUT_DIR = Path(__file__).resolve().parent / 'mars_test_result'
    BMRB_IDS = [
        # 5471,
        # 4354,
        # 4384,
        # 4022,
        # 4106,
        # 4457,
        # 4402,
        # 4341,
        # 547,
        # 4082,
        # 4136,
        # 5387,
        # 19714,
    ] + get_rbmrb(data_dir=DATA_DIR, number=100, print_discard_reasons=False)
    BMRB_IDS = [str(bmrb_id) for bmrb_id in BMRB_IDS]
    BMRB_IDS = BMRB_IDS
    BMRB_NAMES = {}
    # BMRB_NAMES = {
    #     5471: 'Malate synthase G',
    #     4354: 'Maltose binding protein',
    #     4384: 'Rous Sarcoma Virus capsid',
    #     4022: 'Human carbonic anhydrase I',
    #     4106: 'N-terminal domain of enzyme I (EIN)',
    #     4457: 'E-cadherin domains II and III',
    #     4402: 'Human prion protein',
    #     4341: 'Superoxide dismutase',
    #     547: 'Calmodulin/M13',
    #     4082: 'Profilin',
    #     4136: 'E. coli EmrE',
    #     5387: 'Human ubiquitin',
    # }
    for key in BMRB_IDS:
        BMRB_NAMES.setdefault(key, str(key))
    return BMRB_IDS, BMRB_NAMES, DATA_DIR, OUTPUT_DIR


@app.cell
def _(BMRB_NAMES):
    print(BMRB_NAMES)


@app.cell
def _(
    BMRB_IDS,
    BMRB_NAMES,
    DATA_DIR,
    OUTPUT_DIR,
    assignment_table,
    run_snaps_mars_triplet_confidence_strategy,
):
    # Published MARS counts used in the original benchmark.

    snaps_test_files = run_snaps_mars_triplet_confidence_strategy(
        bmrb_ids=BMRB_IDS, DATA_DIR=DATA_DIR, OUTPUT_DIR=OUTPUT_DIR / 'mars'
    )
    snaps_results_high = assignment_table(
        snaps_test_files, BMRB_NAMES, 'snaps', good_confidences=['High']
    )
    snaps_results_high_med = assignment_table(
        snaps_test_files,
        BMRB_NAMES,
        'snaps',
        good_confidences=['High', 'Medium'],
    )
    return snaps_results_high, snaps_results_high_med, snaps_test_files


@app.cell
def _(snaps_results_high):
    print(len(snaps_results_high['bmrb_id'].unique()))


@app.cell
def _(BMRB_IDS, BMRB_NAMES, DATA_DIR, get_mars_data):
    mars_results = get_mars_data(BMRB_IDS, BMRB_NAMES, DATA_DIR)
    return (mars_results,)


@app.cell
def _(mars_results):
    print(len(mars_results['bmrb_id'].unique()))


@app.cell
def _(mars_results):
    print(mars_results.columns)


@app.cell
def _(
    compare_results,
    mars_results,
    plot_comparisons_big,
    snaps_results_high,
    snaps_results_high_med,
):
    comparison_high = compare_results(snaps_results_high, mars_results)
    comparison_high_med = compare_results(snaps_results_high_med, mars_results)
    plots_high = plot_comparisons_big(comparison_high)
    plots_high_med = plot_comparisons_big(comparison_high_med)
    return comparison_high, comparison_high_med, plots_high, plots_high_med


@app.cell
def _(comparison_high):
    print(len(comparison_high['protein_snaps'].unique()))


@app.cell
def _(mo, plots_high):
    mo.vstack([mo.as_html(plot) for plot in plots_high.values()])


@app.cell
def _(mo, plots_high_med):
    mo.vstack([mo.as_html(plot) for plot in plots_high_med.values()])


@app.cell
def _(plots_high_med):
    list(plots_high_med.values())[0].savefig('test.svg')


@app.cell
def _(comparison_high_med):
    comparison_high_med.to_clipboard()


@app.cell
def _(comparison_high):
    print(comparison_high.columns)


@app.cell
def _(comparison_high):
    comparison_high[comparison_high['correct_frac_snaps'] < 0.2]['key']


@app.cell
def _(comparison_high):
    comparison_high.columns


@app.cell
def _(comparison_high):
    worst_errors_snaps = comparison_high.loc[
        comparison_high['err_rate_snaps']
        > comparison_high['err_rate_snaps'].mean(),
        [
            'key',
            'err_rate_snaps',
            'errors_snaps',
            'errors_MARS-run',
            'correct_snaps',
            'correct_MARS-run',
        ],
    ].nlargest(10, 'err_rate_snaps')
    return (worst_errors_snaps,)


@app.cell
def _(worst_errors_snaps):
    worst_errors_snaps


@app.cell
def _(comparison_high):
    comparison_high.loc[
        (
            comparison_high['correct_frac_snaps']
            - comparison_high['correct_frac_MARS-run']
        )
        .nsmallest(10)
        .index
    ]


@app.cell
def _(comparison_high):
    comparison_high.loc[
        (
            comparison_high['err_rate_MARS-run']
            - comparison_high['err_rate_snaps']
        )
        .nsmallest(10)
        .index
    ]


@app.cell
def _(DATA_DIR, mars_results, mo, snaps_test_files, worst_errors_snaps):
    # Wait for the MARS benchmark runs before looking for their output files.
    _ = mars_results
    residue_comparison_ids = [
        bmrb_id
        for bmrb_id, results in snaps_test_files.items()
        if 'default' in results
        and results['default']['result_file'].is_file()
        and (DATA_DIR / str(bmrb_id) / 'assignment_AA.out').is_file()
        and bmrb_id in list(worst_errors_snaps['key'])
    ]
    residue_protein = mo.ui.dropdown(
        options=residue_comparison_ids,
        value=residue_comparison_ids[0] if residue_comparison_ids else None,
        label='BMRB ID for SNAPS vs MARS residue comparison',
    )
    residue_protein
    return (residue_protein,)


@app.cell
def _(DATA_DIR, mo, residue_protein, snaps_test_files):
    from modules.residue_comparison import (
        compare_residues,
        normalize_bmrb_spin_systems,
        read_mars,
        read_snaps,
    )

    mo.stop(
        residue_protein.value is None,
        mo.md('No paired SNAPS and MARS results available.'),
    )
    _bmrb_id = residue_protein.value
    _snaps = read_snaps(snaps_test_files[_bmrb_id]['default']['result_file'])
    _mars = read_mars(DATA_DIR / str(_bmrb_id) / 'assignment_AA.out')
    residue_comparison = compare_residues(
        {
            'snaps': normalize_bmrb_spin_systems(_snaps, 'snaps'),
            'mars': normalize_bmrb_spin_systems(_mars, 'mars'),
        }
    )
    # BMRB input spin-system labels encode the reference residue identity.
    _reference = (
        residue_comparison['residue_number'].astype(str)
        + '_'
        + residue_comparison['residue_name']
    )
    residue_comparison['snaps_correct'] = (
        residue_comparison['snaps_assignment']
        .astype('string')
        .eq(_reference)
        .fillna(False)
        .astype(bool)
    )
    residue_comparison[
        (residue_comparison['snaps_vs_mars'] != 'agree')
        & (residue_comparison['snaps_confidence'] == 'High')
        & (residue_comparison['snaps_correct'] != True)
    ]


@app.cell
def _():
    return


if __name__ == '__main__':
    app.run()
