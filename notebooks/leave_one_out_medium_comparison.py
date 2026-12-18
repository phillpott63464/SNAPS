import marimo

__generated_with = '0.25.2'
app = marimo.App(width='medium')


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from pathlib import Path

    from modules.analysis import compare_results, plot_comparisons_big
    from modules.rbmrb import get_rbmrb
    from modules.results import assignment_table
    from modules.test_sets import run_leave_one_out_test_set

    return (
        Path,
        assignment_table,
        compare_results,
        get_rbmrb,
        plot_comparisons_big,
        run_leave_one_out_test_set,
    )


@app.cell
def _(Path, get_rbmrb):
    DATA_DIR = Path(__file__).resolve().parent / 'mars_test_set'
    OUTPUT_DIR = (
        Path(__file__).resolve().parent / 'mars_test_result' / 'leave_one_out'
    )
    BMRB_IDS = get_rbmrb(DATA_DIR, 200)
    BMRB_NAMES = {}
    for bmrb_id in BMRB_IDS:
        BMRB_NAMES.setdefault(bmrb_id, str(bmrb_id))
    return BMRB_IDS, BMRB_NAMES, DATA_DIR, OUTPUT_DIR


@app.cell
def _(
    BMRB_IDS,
    BMRB_NAMES,
    DATA_DIR,
    OUTPUT_DIR,
    assignment_table,
    compare_results,
    plot_comparisons_big,
    run_leave_one_out_test_set,
):
    modes = ('res_unique', 'ss_unique', 'either')
    results = {}
    for mode in modes:
        files = run_leave_one_out_test_set(
            bmrb_ids=BMRB_IDS,
            DATA_DIR=DATA_DIR,
            OUTPUT_DIR=OUTPUT_DIR,
            medium_mode=mode,
        )
        for confidence_set, accepted in (('Medium', ['Medium']),):
            results[mode, confidence_set] = assignment_table(
                files,
                BMRB_NAMES,
                f'{mode}: {confidence_set}',
                good_confidences=accepted,
            )
    comparisons = {}
    plots = {}
    for confidence_set in ('Medium',):
        for mode in ('res_unique', 'ss_unique'):
            key = (mode, confidence_set)
            comparisons[key] = compare_results(
                results[key], results['either', confidence_set]
            )
            plots[key] = plot_comparisons_big(comparisons[key])
    return comparisons, plots, results


@app.cell
def _(mo):
    mo.md(
        """
    ## Leave-one-out Medium confidence comparison

    `res_unique` calls Medium only when the residue has a unique spin-system
    match. `ss_unique` calls Medium only when the spin system has a unique
    residue match. `either` preserves the current rule and is the baseline
    for each comparison. The plots compare correct assignment coverage and
    error rate for Medium-confidence assignments only.

    The leave-one-out assignment work is expensive. Results are cached as
    separate output files for each mode, so rerunning the notebook skips
    completed proteins.
    """
    )


@app.cell
def _(comparisons, mo, plots):
    mo.vstack(
        [
            mo.vstack(
                [
                    mo.md(f'### {mode}: {confidence_set} vs either'),
                    comparisons[mode, confidence_set],
                    *[mo.as_html(plot) for plot in mode_plots.values()],
                ]
            )
            for (mode, confidence_set), mode_plots in plots.items()
        ]
    )


@app.cell
def _(results):
    results


@app.cell
def _(comparisons):
    comparisons[('res_unique', 'Medium')]['err_rate_res_unique: Medium'].mean()
    comparisons[('res_unique', 'Medium')][
        'correct_frac_res_unique: Medium'
    ].mean()
    comparisons[('ss_unique', 'Medium')]['err_rate_ss_unique: Medium'].mean()
    comparisons[('ss_unique', 'Medium')][
        'correct_frac_ss_unique: Medium'
    ].mean()
    comparisons[('either', 'Medium')]['err_rate_either: Medium'].mean()
    comparisons[('either', 'Medium')]['correct_frac_either: Medium'].mean()


@app.cell
def _(comparisons):
    (comparisons[('res_unique', 'Medium')])


@app.cell
def _():
    return


if __name__ == '__main__':
    app.run()
