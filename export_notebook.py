"""Execute the report-only notebook and export HTML. Never trains models."""
import argparse
import os
from pathlib import Path


def export(results, output, notebook=None):
    import nbformat
    from nbconvert import HTMLExporter
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    project = Path(__file__).resolve().parent
    results, output = Path(results).resolve(), Path(output).resolve()
    if not (results / "metrics.json").is_file():
        raise FileNotFoundError("Run assignment2.py run first; metrics.json is missing.")
    from reporting import create_report
    create_report(results)
    nb = nbformat.read(notebook or project / "workbook.ipynb", as_version=4)
    nbformat.validate(nb)
    previous_results = os.environ.get("A2_RESULTS_DIR")
    previous_directory = Path.cwd()
    shell = InteractiveShell.instance()
    try:
        # These report cells run in this Python process, without local TCP sockets
        # or a separately installed Jupyter kernel. Rich display outputs are captured.
        os.environ["A2_RESULTS_DIR"] = str(results)
        os.chdir(project)
        count = 0
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            count += 1
            with capture_output() as captured:
                executed = shell.run_cell(cell.source, store_history=False)
            error = executed.error_before_exec or executed.error_in_exec
            if error:
                raise RuntimeError(f"Notebook code cell {count} failed: {error}") from error
            cell.execution_count = count
            cell.outputs = []
            for name, text in [("stdout", captured.stdout), ("stderr", captured.stderr)]:
                if text:
                    cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=text))
            cell.outputs.extend(
                nbformat.v4.new_output("display_data", data=entry.data, metadata=entry.metadata)
                for entry in captured.outputs
            )
    finally:
        os.chdir(previous_directory)
        if previous_results is None:
            os.environ.pop("A2_RESULTS_DIR", None)
        else:
            os.environ["A2_RESULTS_DIR"] = previous_results
    nbformat.validate(nb)
    document, _ = HTMLExporter().from_notebook_node(nb)
    document = document.lstrip()
    if not document.startswith("<!DOCTYPE html>"):
        raise ValueError("Export did not produce the required HTML doctype.")
    output.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, output / "workbook_executed.ipynb")
    (output / "workbook.html").write_text(document, encoding="utf-8")
    print(f"Notebook: {output / 'workbook_executed.ipynb'}")
    print(f"Submission HTML: {output / 'workbook.html'}")
    return output / "workbook.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    export(args.results, args.output)
