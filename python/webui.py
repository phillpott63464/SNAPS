import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
async def _(mo):
    import sys

    if sys.platform == "emscripten":
        import micropip

        # This is going to be brittle
        await micropip.install(
            ["numpy", "pandas", "scipy", "pydantic", "requests", "bokeh", 'click', 'typer',
            "biopython", "tabulate", "tqdm", "pyyaml"]
        )
        # Also brittle
        await micropip.install(
            str(mo.notebook_location() / "public" / "pynmrstar-3.6.2-cp314-cp314-pyemscripten_2026_0_wasm32.whl"),
            deps=False,
        )
        # Also brittle
        await micropip.install(
            str(mo.notebook_location() / "public" / "snaps-0.1.0-py3-none-any.whl"),
            deps=False,  # your pyproject lists many deps that won't install in Pyodide
        )
    deps_ready = True
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    from typing import Literal, Union, Optional, Set, get_args, get_origin, Dict
    import logging
    from refactor.SNAPSconfig import SNAPSConfig
    from pathlib import Path
    from annotated_types import Ge, Gt, Le, Lt

    def create_uis():
        uis = {}
        for field_name, field in SNAPSConfig.model_fields.items():
            if field_name in ['obs_file', 'pred_file', 'sequence_file']:
                uis[field_name] = (
                    mo.ui.file(
                        label = f'{field_name}: {field.description} (default: {field.default})',
                    )
                )
            elif field_name in ['output_file', 'hsqc_plot_file', 'strip_plot_file', 'log_file']:
                pass
            elif get_origin(field.annotation) is Literal:
                options = get_args(field.annotation)
                uis[field_name] = (
                    mo.ui.radio(
                        options = options,
                        value = field.default,
                        label = f'{field_name}: {field.description} (default: {field.default})',
                    )
                )
            elif get_origin(field.annotation) is Union and field.annotation == Optional[Path]:
                uis[field_name] = (
                    mo.ui.file(
                        label = f'{field_name}: {field.description} (default: {field.default})',
                    )
                )
            elif (get_origin(field.annotation) is Union and field.annotation == Optional[str]) or field.annotation is str:
                default = field.default if field.default is not None else ""
                uis[field_name] = (
                    mo.ui.text(
                        value = default,
                        label = f'{field_name}: {field.description} (default: {field.default})',
                    )
                )
            elif field.annotation is logging.Logger or field.annotation is Set[str] or field.annotation == Dict[str, float]:
                pass
            elif (get_origin(field.annotation) is Union and field.annotation == Optional[float]) or field.annotation is float:
                constraints = {
                    type(item): item
                    for item in field.metadata
                }

                ge = constraints.get(Ge)
                gt = constraints.get(Gt)

                start = gt.gt if gt is not None else (ge.ge if gt is not None else 0)

                le = constraints.get(Le)
                lt = constraints.get(Lt)
                end = lt.lt if lt is not None else (le.le if le is not None else None)

                uis[field_name] = (
                    mo.ui.number(start=start, stop=end, step=0.001, value=field.default, label=f'{field_name}: {field.description}')
                )
            elif field.annotation is int:
                constraints = {
                    type(item): item
                    for item in field.metadata
                }

                ge = constraints.get(Ge)
                gt = constraints.get(Gt)

                start = gt.gt if gt is not None else (ge.ge if gt is not None else 0)

                le = constraints.get(Le)
                lt = constraints.get(Lt)
                end = lt.lt if lt is not None else (le.le if le is not None else None)
                uis[field_name] = mo.ui.number(start=start, stop=end, step=1, value=field.default, label=f'{field_name}: {field.description}')
            elif field.annotation is bool:
                uis[field_name] = mo.ui.checkbox(value=field.default, label=f'{field_name}: {field.description}')
            else:
                print('Default')
                print(field.annotation)
                print(get_origin(field.annotation))
                print(f"Field: {field_name}, Type: {type(field.annotation)}, Default: {field.default}")

        return uis

    uis = create_uis()
    return Path, uis


@app.cell
def _(mo):
    advanced = mo.ui.checkbox(value=False, label='Enable advanced/all options?')
    return (advanced,)


@app.cell
def _():
    from refactor.SNAPS import COMMON_OPTIONS

    COMMON_OPTIONS = ['obs_file', 'pred_file', 'sequence_file'] + list(COMMON_OPTIONS)
    return (COMMON_OPTIONS,)


@app.cell
def _(advanced):
    advanced
    return


@app.cell
def _(COMMON_OPTIONS, advanced, mo, uis):
    if advanced.value:
        output = mo.vstack([mo.md('# Options')] + [uis[option] for option in COMMON_OPTIONS if option in uis.keys()] + [mo.md('# Advanced options')] + [uis[option] for option in uis.keys() if option not in COMMON_OPTIONS])
    else:
        output = mo.vstack([mo.md('# Options')] + [uis[option] for option in COMMON_OPTIONS if option in uis.keys()])
    return (output,)


@app.cell
def _(output):
    output
    return


@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="Run function")
    run_btn
    return (run_btn,)


@app.cell
def _(mo, run_btn, uis):

    mo.stop(not run_btn.value)
    from refactor.SNAPSconfig import build_config
    cli_overrides = {}
    for field_name, field_value in uis.items():
        cli_overrides[field_name] = field_value.value
    print(cli_overrides)
    # config = build_config(cli_overrides=cli_overrides)
    return (build_config,)


@app.cell
def _(Path, build_config, uis):
    print(uis['obs_file'])

    obs_upload = uis['obs_file'].value[0]
    pred_upload = uis['pred_file'].value[0]
    from tempfile import TemporaryDirectory
    from refactor.SNAPSpipeline import run_pipeline
    with TemporaryDirectory() as temp:
        work = Path(temp)
        obs_path = work / obs_upload.name
        pred_path = work / pred_upload.name
        output_path = work / 'output.txt'

        obs_path.write_bytes(obs_upload.contents)
        pred_path.write_bytes(pred_upload.contents)

        config = build_config(cli_overrides={
            "obs_file": obs_path,
            "pred_file": pred_path,
            "output_file": output_path,
        })

        result = run_pipeline(config)
        output_text = output_path.read_text(encoding="utf-8")
    return (output_text,)


@app.cell
def _(mo, output_text):
    mo.download(
            data=output_text.encode("utf-8"),
            filename="snaps-assignments.txt",
            mimetype="text/plain",
            label="Download assignments",
        )
    return


if __name__ == "__main__":
    app.run()
