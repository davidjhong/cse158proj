"""Render saved experiment outputs. This module never trains or opens input data."""
import base64
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_results(output):
    output = Path(output)
    path = output / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No completed experiment in {output}. Run assignment2.py run first."
        )
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if metrics.get("status") != "complete":
        raise ValueError("Experiment is incomplete.")
    main = pd.read_csv(output / "main_results.csv")
    return metrics, main


def result_table(main):
    table = main[["model", "validation_accuracy", "test_accuracy",
                  "final_fit_seconds", "test_scoring_seconds"]].copy()
    table.columns = ["Method", "Validation accuracy", "Test accuracy",
                     "Final fit (s)", "Test scoring (s)"]
    table.loc[table["Method"] == "Random reference",
              ["Final fit (s)", "Test scoring (s)"]] = np.nan
    return table


def comparison_table(metrics):
    return pd.DataFrame([
        {"Comparison": name.replace("_", " "), **values}
        for name, values in metrics["comparisons"].items()
    ])


def interpretation(metrics):
    c = metrics["comparisons"]["hybrid_minus_bpr"]
    delta, lo, hi = c["delta_pp"], c["ci95_low_pp"], c["ci95_high_pp"]
    if lo > 0:
        evidence = "The interval favors the hybrid on these sampled test pairs."
    elif hi < 0:
        evidence = "The interval favors BPR on these sampled test pairs."
    else:
        evidence = "The interval does not establish an improvement over BPR."
    return (
        f"Hybrid minus BPR: {delta:+.3f} percentage points "
        f"(paired bootstrap 95% interval [{lo:+.3f}, {hi:+.3f}]). "
        f"{evidence} Selected recent-history weight: {metrics['selected_weights']['recent']:g}. "
        "This interval conditions on the trained models and fixed candidates. "
        "It does not capture training-seed uncertainty."
    )


def make_plots(output, main):
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, max(3.4, len(main) * 0.65)))
    y = np.arange(len(main))
    ax.barh(y - 0.18, main.validation_accuracy, height=0.35, label="Validation")
    ax.barh(y + 0.18, main.test_accuracy, height=0.35, label="Test")
    ax.set(yticks=y, yticklabels=main.model, xlim=(0, 1), xlabel="Pairwise accuracy",
           title="Model comparison (random row is an analytical reference)")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figures / "accuracy.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, name, title in zip(axes, ["user_history", "item_popularity"],
                               ["Training history length", "Training item popularity"]):
        d = pd.read_csv(output / f"eda_{name}.csv")
        ax.scatter(d["count"], d.frequency, s=16, alpha=0.7)
        ax.set(xscale="log", yscale="log", xlabel="Interaction count", ylabel="Frequency",
               title=title)
    fig.tight_layout()
    fig.savefig(figures / "training_distributions.png", dpi=150)
    plt.close(fig)
    subgroups = pd.read_csv(output / "subgroup_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, axis, title in zip(axes, ["history_group", "popularity_group"],
                              ["Accuracy by history length", "Accuracy by target popularity"]):
        d = subgroups[subgroups.axis == axis]
        pivot = d.pivot(index="group", columns="model_key", values="accuracy")
        wanted = ["1-5", "6-20", "21+"] if axis == "history_group" else ["unseen", "low", "middle", "high"]
        pivot = pivot.reindex([x for x in wanted if x in pivot.index])
        pivot.plot.bar(ax=ax, ylim=(0, 1), rot=0)
        ax.set(title=title, xlabel="", ylabel="Test accuracy")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "subgroups.png", dpi=150)
    plt.close(fig)
    return ["accuracy.png", "training_distributions.png", "subgroups.png"]


def create_report(output):
    output = Path(output)
    metrics, main = load_results(output)
    plots = make_plots(output, main)
    table = result_table(main)
    summary = interpretation(metrics)
    table_html = table.to_html(index=False, float_format=lambda x: f"{x:.4f}", border=0, na_rep="N/A")
    subgroup = pd.read_csv(output / "subgroup_results.csv")
    sections = [
        "<h1>Next-book prediction</h1>",
        f"<p><strong>{html.escape(metrics['label'])}</strong></p>",
        "<h2>Main results</h2>", table_html,
        "<p>Accuracy is a fraction (0.80 = 80%); higher is better. "
        "Ties receive half credit. All methods share each phase's candidate pairs.</p>",
        "<p>BPR-derived rows share the same BPR fit, so their training times must not be added. "
        "The fit column shows final refit time, not validation plus final training. "
        "Scoring times sum shared component measurements and are approximate. "
        "Random-reference times show N/A because no random predictor was run.</p>",
        "<h2>Primary comparison</h2>", f"<p>{html.escape(summary)}</p>",
        comparison_table(metrics).to_html(index=False, float_format=lambda x: f"{x:.4f}", border=0),
        "<h2>Protocol and audit</h2>",
        "<p>Per-user last-two holdout. Validation chooses the weight; a fresh BPR fit "
        "on training plus validation is used for final testing. Negatives are sampled "
        "proportionally to observed training item frequency, excluding the target and "
        "the user's available history. This differs from Assignment 1's leaderboard protocol. "
        "It is not a global-time split or a full-catalog retrieval benchmark.</p>",
        f"<pre>{html.escape(json.dumps(metrics['audit'], indent=2))}</pre>",
        "<h2>Fallback and ties</h2>",
        main[["model", "test_tie_rate", "test_fallback_fraction"]].to_html(
            index=False, float_format=lambda x: f"{x:.4f}", border=0, na_rep="N/A"),
        "<p>If either candidate is unseen, or a needed embedding is unusable, "
        "collaborative methods use the popularity comparison for that pair. "
        "An unseen positive therefore loses to a known negative under this policy. "
        "The subgroup tables make this limitation visible.</p>",
        "<h2>Figures</h2>",
    ]
    for filename in plots:
        encoded = base64.b64encode((output / "figures" / filename).read_bytes()).decode("ascii")
        sections.append(f'<img alt="{html.escape(filename)}" src="data:image/png;base64,{encoded}">')
    sections += [
        "<h2>Subgroup results and sample sizes</h2>",
        subgroup.to_html(index=False, float_format=lambda x: f"{x:.4f}", border=0),
        "<h2>Configuration</h2>",
        f"<pre>{html.escape(json.dumps(metrics['config'], indent=2))}</pre>",
        "<p>This results viewer is not the required notebook export. "
        "Export workbook.ipynb for the assignment submission, and complete its discussion.</p>",
    ]
    document = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Assignment 2 results</title><style>
body{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui;color:#16233a}
h1,h2{line-height:1.2}h2{margin-top:36px}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:9px;border-bottom:1px solid #dce3eb;text-align:left}
th{background:#edf3fa}pre{background:#f4f6f9;padding:16px;overflow:auto}
img{max-width:100%;display:block;margin:22px auto}</style></head><body>"""
    (output / "report.html").write_text(document + "\n".join(sections) + "</body></html>", encoding="utf-8")
    cells = [list(table.columns)] + [
        ["N/A" if pd.isna(x) else f"{x:.4f}" if isinstance(x, float) else str(x) for x in row]
        for row in table.itertuples(index=False, name=None)
    ]
    markdown = ["| " + " | ".join(cells[0]) + " |", "| " + " | ".join(["---"] * len(cells[0])) + " |"]
    markdown += ["| " + " | ".join(row) + " |" for row in cells[1:]]
    (output / "main_results.md").write_text("\n".join(markdown) + "\n\n" + summary + "\n", encoding="utf-8")
    (output / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Open in your browser: {(output / 'report.html').resolve()}", flush=True)
    return output / "report.html"
