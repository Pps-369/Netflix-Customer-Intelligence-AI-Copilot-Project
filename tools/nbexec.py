"""Tiny notebook builder + executor (no Jupyter needed).

Builds .ipynb files (nbformat 4) from a list of ("md" | "code", source) cells,
executes the code cells in order in one namespace with the notebook folder as
the working directory, and stores real outputs: printed text, the value of the
last expression (DataFrames as HTML tables) and every matplotlib figure as PNG.
Figures with a `_save_as` attribute are also written to reports/figures/.

    python -m tools.build_notebooks      # (re)build all six notebooks with outputs

You can of course open and re-run the notebooks in Jupyter instead.
"""
from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
FIG_DIR = ROOT / "reports" / "figures"


def _src(text: str) -> list[str]:
    lines = text.strip("\n").split("\n")
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def _display(value) -> dict:
    data = {"text/plain": repr(value)}
    if isinstance(value, (pd.DataFrame, pd.Series)):
        frame = value.to_frame() if isinstance(value, pd.Series) else value
        data["text/html"] = frame.to_html(max_rows=25, max_cols=20, border=0, classes="dataframe")
        data["text/plain"] = frame.to_string(max_rows=25, max_cols=20)
    return data


def execute(cells: list[tuple[str, str]], name: str) -> dict:
    ns: dict = {"__name__": "__main__"}
    nb_cells, count = [], 0
    cwd = os.getcwd()
    os.chdir(NB_DIR)
    try:
        for kind, text in cells:
            if kind == "md":
                nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": _src(text)})
                continue
            count += 1
            outputs = []
            buf = io.StringIO()
            tree = ast.parse(text)
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            body = ast.Module(body=tree.body[:-1] if last else tree.body, type_ignores=[])
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(buf):
                exec(compile(body, f"<{name} cell {count}>", "exec"), ns)
                value = eval(compile(ast.Expression(last.value), f"<{name} cell {count}>", "eval"), ns) if last else None
            if buf.getvalue():
                outputs.append({"output_type": "stream", "name": "stdout", "text": _src(buf.getvalue())})
            for num in plt.get_fignums():
                fig = plt.figure(num)
                png = io.BytesIO()
                fig.savefig(png, format="png", dpi=110, bbox_inches="tight")
                save_as = getattr(fig, "_save_as", None)
                if save_as:
                    FIG_DIR.mkdir(parents=True, exist_ok=True)
                    fig.savefig(FIG_DIR / save_as, dpi=110, bbox_inches="tight")
                outputs.append({"output_type": "display_data", "metadata": {},
                                "data": {"image/png": base64.b64encode(png.getvalue()).decode(),
                                         "text/plain": f"<Figure {fig.get_size_inches()}>"}})
            plt.close("all")
            if value is not None:
                outputs.append({"output_type": "execute_result", "execution_count": count, "metadata": {},
                                "data": _display(value)})
            nb_cells.append({"cell_type": "code", "execution_count": count, "metadata": {}, "outputs": outputs,
                             "source": _src(text)})
            print(f"  {name}: cell {count} ok ({time.perf_counter() - t0:.1f}s)")
    finally:
        os.chdir(cwd)
    return {"cells": nb_cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10+"}}, "nbformat": 4, "nbformat_minor": 5}


def build(name: str, cells: list[tuple[str, str]]) -> Path:
    nb = execute(cells, name)
    path = NB_DIR / f"{name}.ipynb"
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return path
