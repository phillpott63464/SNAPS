import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="SNAPS")


@app.cell
async def _(mo):
    import sys

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(
            str(
                mo.notebook_location()
                / "public"
                / "pynmrstar-3.6.2-cp314-cp314-pyemscripten_2026_0_wasm32.whl"
            ),
            deps=False,
        )
        await micropip.install(
            str(mo.notebook_location() / 'public' / 'tornado-6.6.2-cp311-abi3-pyemscripten_2026_0_wasm32.whl'),
            deps=False
        )
        await micropip.install(
            str(mo.notebook_location() / "public" / "snaps-0.1.0-py3-none-any.whl"),
            deps=True,
        )
    deps_ready = True
    return (deps_ready,)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # SNAPS

    **Simple NMR Assignments from Predicted Shifts** helps assign protein NMR
    spectra by comparing observed chemical shifts with predicted shifts. Upload
    the observed and predicted shifts below to generate assignments.

    [SNAPS on GitHub](https://github.com/phillpott63464/SNAPS) · First load can
    take about 30 seconds while the Python runtime and packages initialize.

    The default values should be the ideal. If they are not, please [raise an issue](https://github.com/phillpott63464/SNAPS/issues).
    """)
    return


@app.cell
def _(deps_ready, mo):
    import logging
    import types
    from pathlib import Path as FilePath
    from typing import Dict, Literal, Set, Union, get_args, get_origin

    from annotated_types import Ge, Gt, Le, Lt
    from refactor.SNAPSconfig import SNAPSConfig

    assert deps_ready
    union_origins = (Union, getattr(types, "UnionType", Union))

    output_fields = {
        "output_file",
        "shift_output_file",
        "hsqc_plot_file",
        "strip_plot_file",
        "log_file",
    }

    def create_uis():
        widgets = {}
        for field_name, field in SNAPSConfig.model_fields.items():
            annotation = field.annotation
            title = field.title or field_name.replace("_", " ").capitalize()
            label = (
                f"**{title}** — {field.description}"
                if field.description
                else title
            )
            origin = get_origin(annotation)
            annotation_args = get_args(annotation)
            is_optional = (
                origin in union_origins and type(None) in annotation_args
            )
            non_none_args = tuple(
                arg for arg in annotation_args if arg is not type(None)
            )
            inner_annotation = (
                non_none_args[0]
                if is_optional and len(non_none_args) == 1
                else annotation
            )
            literal_origin = get_origin(inner_annotation)

            if field_name in output_fields:
                continue
            if inner_annotation is FilePath:
                widgets[field_name] = mo.ui.file(kind="area", label=label)
            elif literal_origin is Literal:
                options = {
                    str(option): option
                    for option in get_args(inner_annotation)
                }
                if is_optional:
                    options.setdefault("None", None)
                widgets[field_name] = mo.ui.dropdown(
                    options=options,
                    value=str(field.default),
                    allow_select_none=False,
                    label=label,
                )
            elif (
                inner_annotation is str
            ):
                default = field.default if field.default is not None else ""
                widgets[field_name] = mo.ui.text(value=default, label=label)
            elif (
                inner_annotation is logging.Logger
                or inner_annotation is Set[str]
                or inner_annotation == Dict[str, float]
            ):
                continue
            elif (
                inner_annotation is float
            ):
                constraints = {type(item): item for item in field.metadata}
                step = 0.001
                gt = constraints.get(Gt)
                ge = constraints.get(Ge)
                lt = constraints.get(Lt)
                le = constraints.get(Le)
                start = (
                    gt.gt + step
                    if gt is not None
                    else ge.ge if ge is not None else None
                )
                end = (
                    lt.lt - step
                    if lt is not None
                    else le.le if le is not None else None
                )
                widgets[field_name] = mo.ui.number(
                    start=start,
                    stop=end,
                    step=step,
                    value=field.default,
                    label=label,
                )
            elif inner_annotation is int:
                constraints = {type(item): item for item in field.metadata}
                gt = constraints.get(Gt)
                ge = constraints.get(Ge)
                lt = constraints.get(Lt)
                le = constraints.get(Le)
                start = (
                    gt.gt + 1
                    if gt is not None
                    else ge.ge if ge is not None else None
                )
                end = (
                    lt.lt - 1
                    if lt is not None
                    else le.le if le is not None else None
                )
                widgets[field_name] = mo.ui.number(
                    start=start,
                    stop=end,
                    step=1,
                    value=field.default,
                    label=label,
                )
            elif inner_annotation is bool:
                widgets[field_name] = mo.ui.checkbox(value=field.default, label=label)

        return widgets

    uis = create_uis()
    defaults = {
        key: field.default for key, field in SNAPSConfig.model_fields.items()
    }
    return defaults, uis


@app.cell
def _(deps_ready):
    assert deps_ready

    from refactor.SNAPS import COMMON_OPTIONS

    common_options = ["obs_file", "pred_file", "sequence_file"] + list(
        COMMON_OPTIONS
    )
    return (common_options,)


@app.cell
def _(common_options, mo, uis):
    common = mo.ui.dictionary(
        {key: uis[key] for key in common_options if key in uis}
    )
    extra = mo.ui.dictionary(
        {key: widget for key, widget in uis.items() if key not in common_options}
    )
    run_btn = mo.ui.run_button(label="Run SNAPS")
    mo.vstack(
        [
            *common.values(),
            mo.accordion(
                {"Advanced options": mo.vstack(list(extra.values()))}
            ),
            run_btn,
            mo.md("Changing options after a run clears the displayed results."),
        ]
    )
    return common, extra, run_btn


@app.cell
def _(common, defaults, deps_ready, extra, mo, run_btn):
    import traceback
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from refactor.SNAPSconfig import build_config
    from refactor.SNAPSpipeline import run_pipeline
    import html

    assert deps_ready
    mo.stop(not run_btn.value)
    options = {**common.value, **extra.value}
    mo.stop(
        not options.get("obs_file") or not options.get("pred_file"),
        mo.callout(
            "Please upload both an observed and a predicted shift file.",
            kind="warn",
        ),
    )

    error_message = None
    error_detail = None
    output_text = None
    output_name = None
    assignments = None
    try:
        with TemporaryDirectory() as temp_dir:
            work = Path(temp_dir)
            overrides = {}
            for key, value in options.items():
                if isinstance(value, (list, tuple)):
                    if value:
                        upload = value[0]
                        if key == 'obs_file':
                            output_name = Path(upload.name).stem
                        upload_path = work / f"{key}-{Path(upload.name).name}"
                        upload_path.write_bytes(upload.contents)
                        overrides[key] = upload_path
                elif value != "" and value != defaults.get(key):
                    overrides[key] = value

            overrides['hsqc_plot_file'] = work / f'{output_name}-hsqc.html'
            overrides['strip_plot_file'] = work / f'{output_name}-strip.html'
        
            output_path = work / "output.txt"
            overrides["output_file"] = output_path
            config = build_config(cli_overrides=overrides)

            with mo.status.spinner("Running SNAPS…"):
                result = run_pipeline(config)
            output_text = output_path.read_text(encoding="utf-8")
            hsqc_path = Path(overrides["hsqc_plot_file"])
            strip_path = Path(overrides["strip_plot_file"])
        
            hsqc_html = None
            if hsqc_path.is_file():
                hsqc_file = hsqc_path.read_text(encoding="utf-8")
                hsqc_html = (
                    '<iframe style="width:100%; height:800px; border:0" '
                    f'srcdoc="{html.escape(hsqc_file, quote=True)}"></iframe>'
                )
        
            strip_html = None
            if strip_path.is_file():
                strip_file = strip_path.read_text(encoding="utf-8")
                strip_html = (
                    '<iframe style="width:100%; height:800px; border:0" '
                    f'srcdoc="{html.escape(strip_file, quote=True)}"></iframe>'
                )
            assignments = result.assign_df
    except Exception as exc:  # noqa: BLE001
        error_message = f"{type(exc).__name__}: {exc}"
        error_detail = traceback.format_exc()
    return (
        assignments,
        error_detail,
        error_message,
        hsqc_html,
        output_name,
        output_text,
        overrides,
        strip_file,
        strip_html,
    )


@app.cell
def _(
    assignments,
    error_detail,
    error_message,
    hsqc_html,
    mo,
    output_name,
    output_text,
    overrides,
    strip_file,
    strip_html,
    txt,
):
    if error_message:
        result_view = mo.vstack(
            [
                mo.callout(
                    error_message,
                    kind="danger",
                    title="SNAPS could not complete",
                ),
                mo.accordion(
                    {
                        "Details (for bug reports)": mo.plain_text(
                            error_detail or ""
                        )
                    }
                ),
            ]
        )
    else:
        outputs = [
                mo.md("## Assignments"),
                mo.ui.table(assignments, selection=None),
                mo.download(
                    data=output_text.encode("utf-8"),
                    filename=f'{output_name}-SNAPS.{"nef" if overrides["output_type"] == "nef" else txt}',
                    mimetype="text/plain",
                    label="Download assignments",
                ),
            ]
        if hsqc_html:
            outputs += [
                mo.md("## Labelled HSQC Plot"),
                mo.Html(hsqc_html),
            ]
        if strip_html:
            outputs += [
                mo.md("## Strip plot"),
                mo.Html(strip_html),
                mo.download(
                    data=strip_file.encode("utf-8"),
                    filename=f'{output_name}-hsqc.html',
                    mimetype='text/plain',
                    label='Download strip plot'
               )
            ]
        result_view = mo.vstack(outputs)
    result_view
    return


@app.cell(hide_code=True)
def _():
    return


if __name__ == "__main__":
    app.run()
