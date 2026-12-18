"""Compare four MARS-style SNAPS strategies with MARS on 100 rBMRB proteins."""

import marimo

__generated_with = '0.25.2'
app = marimo.App(width='medium')


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    from modules.analysis import compare_results, plot_comparisons_big
    from modules.mars import get_mars_data
    from modules.mars_confidence import run_mars_confidence_set
    from modules.rbmrb import get_rbmrb
    from modules.results import assignment_table

    return (
        Path,
        assignment_table,
        compare_results,
        get_mars_data,
        get_rbmrb,
        mo,
        pd,
        plot_comparisons_big,
        run_mars_confidence_set,
    )


@app.cell
def _(mo):
    mo.md(
        """
    # MARS confidence strategies versus MARS

    Compare reliable (High) assignments on 100 filtered rBMRB proteins.
    Each SNAPS strategy starts with the same per-protein random seed. The three
    confidence variants require High in every solution at the discovery stage;
    optional final non-diagonal analysis is disabled for all four strategies.
    Results are cached separately from the original SNAPS versus MARS notebook.
    """
    )


@app.cell
def _(Path, get_rbmrb):
    DATA_DIR = Path(__file__).resolve().parent / 'mars_test_set'
    OUTPUT_DIR = (
        Path(__file__).resolve().parent
        / 'mars_test_result'
        / 'mars_confidence'
    )
    BMRB_IDS = [
        str(value)
        for value in get_rbmrb(
            data_dir=DATA_DIR, number=100, print_discard_reasons=False
        )
    ]
    BMRB_NAMES = {value: value for value in BMRB_IDS}
    return BMRB_IDS, BMRB_NAMES, DATA_DIR, OUTPUT_DIR


@app.cell
def _(BMRB_IDS, DATA_DIR, OUTPUT_DIR, run_mars_confidence_set):
    snaps_files = run_mars_confidence_set(BMRB_IDS, DATA_DIR, OUTPUT_DIR)
    return (snaps_files,)


@app.cell
def _(BMRB_NAMES, assignment_table, snaps_files):
    snaps_results = assignment_table(
        snaps_files, BMRB_NAMES, 'snaps', good_confidences=['High']
    )
    return (snaps_results,)


@app.cell
def _(BMRB_IDS, BMRB_NAMES, DATA_DIR, get_mars_data):
    mars_results = get_mars_data(BMRB_IDS, BMRB_NAMES, DATA_DIR)
    return (mars_results,)


@app.cell
def _(compare_results, mars_results, snaps_results):
    comparison = compare_results(snaps_results, mars_results)
    return (comparison,)


@app.cell
def _(comparison, pd):
    # Paired proteins only; counts are summed, so rates are residue-weighted.
    _summary = []
    for _strategy, _rows in comparison.groupby('condition'):
        for _method, _suffix in [(_strategy, 'snaps'), ('MARS', 'MARS-run')]:
            _reliable = _rows[f'reliable_{_suffix}'].sum()
            _errors = _rows[f'errors_{_suffix}'].sum()
            _summary.append(
                {
                    'strategy': _strategy,
                    'method': _method,
                    'proteins': len(_rows),
                    'correct': _rows[f'correct_{_suffix}'].sum(),
                    'reliable': _reliable,
                    'errors': _errors,
                    'error_rate': _errors / _reliable
                    if _reliable
                    else float('nan'),
                    'correct_fraction': _rows[f'correct_{_suffix}'].sum()
                    / _rows['N'].sum(),
                }
            )
    summary = pd.DataFrame(_summary)
    summary
    return (summary,)


@app.cell
def _(comparison):
    comparison


@app.cell
def _(comparison, mo, plot_comparisons_big):
    plots = plot_comparisons_big(comparison)
    mo.vstack([mo.as_html(plot) for plot in plots.values()])


if __name__ == '__main__':
    app.run()
