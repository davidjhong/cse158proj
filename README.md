# Assignment 2: next-book prediction

This project tests whether recent interaction history improves on long-term personalized ranking. It uses the **UCSD Goodreads genre datasets** (all eight genres), pooled for a random sample of 100,000 users.

## Current pipeline (pooled Goodreads genres)

Run these from the project folder with the pinned environment (`requirements.txt`, plus `orjson` and `pyarrow` for the data step):

1. **Download.** Use `download.ipynb` to fetch `goodreads_interactions_<genre>.json.gz` and `goodreads_books_<genre>.json.gz` for all eight genres into `genre/` (about 13 GB; the review files are not needed).
2. **Parse once** (about 5 min): `python genre_eda.py parse --data genre`
3. **EDA tables** (about 5 min): `python genre_eda.py summarize --data genre --output results_genre_eda`
4. **Pooled dataset** (about 2 min): `python genre_eda.py pool --data genre --output data --users 100000`
5. **Experiment** (about 47 min on one thread): `python assignment2.py run --data data/goodreads_pooled.csv --output results --ablation`
6. **Jaccard baseline** (about 2 min): `python jaccard_baseline.py --results results`
7. **Notebook:** `python export_notebook.py --results results --output .` writes `workbook.html`, the file to submit.

The earlier run on the Assignment 1 Task 5 file is kept in `results_task5/`. The rest of this README describes `assignment2.py` in general; anywhere it says `task_5_train.csv`, use `data/goodreads_pooled.csv`.

The supplied automated tests use 72 fabricated interactions, never real data.

## 1. Install

Use **64-bit Python 3.12** and extract the ZIP. Open a terminal inside the extracted assignment2_project folder, where assignment2.py and requirements.txt are located.

### Windows PowerShell

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Calling the environment's Python directly avoids PowerShell activation-policy issues.

### macOS / Linux

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
~~~

The requirements pin the versions used for synthetic verification on Linux. Windows and macOS were not executed here. If pip reports no compatible wheel, first verify that you are using 64-bit Python 3.12 and keep the complete installation error for diagnosis.

## 2. Put the data in place

Create a data folder and place task_5_train.csv inside it.

The default columns are **user**, **item**, and **timestamp**, matching the existing Assignment 1 code. Other columns, including ratings, are not read.

If your header differs, use the --user-col, --item-col, and --time-col options. The program preserves IDs as strings, rejects missing IDs and repeated user/item pairs, and reports users excluded for having fewer than three interactions.

Timestamps may be finite numbers or parseable datetime strings. Numeric units are not inferred because only ordering is used. If the course guarantees chronological row order and timestamps are unusable, explicitly choose --order file. Do not use this option simply to suppress an unexplained timestamp error.

## 3. Run the experiment once

### Windows

~~~powershell
.\.venv\Scripts\python.exe assignment2.py run --data "data\task_5_train.csv" --output results --ablation
~~~

### macOS / Linux

~~~bash
.venv/bin/python assignment2.py run --data data/task_5_train.csv --output results --ablation
~~~

This command performs:

1. One CSV load, validation, EDA summaries, and a per-user last-two holdout.
2. One BPR fit on initial training data.
3. Validation scoring and selection of the hybrid weight from cached scores.
4. One BPR refit after adding validation interactions back to training.
5. One final test evaluation for all comparison methods, followed by tables and plots.

There are **two BPR fits total**, not a separate fit for every table row. Default settings are 64 factors, 100 epochs, seed 2026, and one training thread. The --ablation flag adds recent-only and full-history comparisons using the same fitted embeddings. Omit it for only popularity, BPR, and the recent-history hybrid, plus the analytical random reference.

One thread favors reproducibility. You may set --threads 4 before your first final experiment for parallel training, but parallel updates can change results across runs. Runtime and memory use on the full CSV have not been measured here.

The results directory must be empty or absent. This prevents accidentally overwriting a completed experiment. An interrupted run leaves its partial files for diagnosis; it does not support resuming model training. Choose a new output directory for a deliberate rerun. Once test results are inspected, tuning on them would make them no longer an untouched test.

## 4. View the results without training again

Double-click **results/report.html**. It is a self-contained browser report with the main table, figures, confidence intervals, data audit, and subgroup analysis.

Other useful files:

| File | What to use it for |
|---|---|
| results/main_results.csv | Open in Excel or another spreadsheet application; authoritative main table. |
| results/main_results.md | Copy the formatted table into your written discussion. |
| results/summary.txt | Read the hybrid-versus-BPR effect and confidence interval. |
| results/metrics.json | Detailed metrics, settings, timings, fallback rates, and package versions. |
| results/validation_search.csv | Show how the hybrid weight was chosen. |
| results/subgroup_results.csv | Compare history-length/popularity groups with their sample sizes. |
| results/figures/ | PNG figures for slides. |
| results/test_predictions.csv | Per-user outcomes for diagnosis; no additional training required. |
| results/split_assignments.csv | Audit exactly which original rows entered each partition. |

To regenerate the browser report, run:

~~~powershell
.\.venv\Scripts\python.exe assignment2.py report --output results
~~~

On macOS/Linux, replace the Python executable with .venv/bin/python. The report command never loads the input CSV or trains a model.

## 5. Mapping to the proposal's main result table

With --ablation, main_results.csv has all six proposed rows:

| Proposal row | model_key in CSV | How it is produced |
|---|---|---|
| Random reference | random | Expected accuracy 0.5, not a trained model. |
| Popularity | popularity | Compares training item frequencies. |
| BPR | bpr | Long-term user/item factors with item bias. |
| Recent-history similarity | recent | Mean cosine similarity to the last five books, using BPR item embeddings. |
| BPR + full-history similarity | full_hybrid | BPR plus similarity to all observed history; recency ablation. |
| BPR + recent-history similarity | hybrid | Main proposed approach. |

| Proposal column | Output column | Interpretation |
|---|---|---|
| Validation accuracy | validation_accuracy | Accuracy used for weight selection. |
| Test accuracy | test_accuracy | Final held-out accuracy after refitting. |
| Training time | final_fit_seconds | Time for final fit only; shared BPR times are repeated for context, not additional fits. |
| Scoring time | test_scoring_seconds | Approximate sum of measured scoring components for the test pairs. |

Accuracy is a fraction: 0.8500 means 85.00%. Ties receive half credit. The main comparison is **hybrid test accuracy minus bpr test accuracy**. summary.txt expresses this in percentage points and provides a paired bootstrap interval. For example, 0.85 minus 0.83 is **+2 percentage points**, not a 2% relative gain.

If the interval includes zero, describe the improvement as uncertain. If the selected alpha is zero, validation did not favor adding recent history. Compare hybrid with full_hybrid to assess whether a gain is specifically associated with recency.

Fit times exclude CSV loading and the shared profile construction. Preparation/profile times are recorded separately in metrics.json. Scoring times are approximate component measurements, not deployment latency benchmarks. The random row's zero timing means no random prediction run was needed.

## 6. Export the notebook for submission

After the experiment finishes:

~~~powershell
.\.venv\Scripts\python.exe export_notebook.py --results results
~~~

Or on macOS/Linux:

~~~bash
.venv/bin/python export_notebook.py --results results
~~~

This reads saved results and executes the **report-only** workbook.ipynb. It creates:

- **workbook.html**, the actual notebook export required for submission.
- **workbook_executed.ipynb**, an editable notebook containing the captured outputs.

Open workbook.html in a browser. You do not need to install JupyterLab to export or view it. To edit the narrative, use a notebook editor such as VS Code's Jupyter extension, edit workbook.ipynb, then export again. Report regeneration and notebook export do not retrain.

The exporter executes the report cells with IPython in the same Python process, captures their actual rich outputs, then uses nbconvert to generate HTML. It needs no local TCP sockets or separately registered Jupyter kernel. Errors stop the export rather than becoming a silently incomplete submission.

Before submitting, add your name/group, confirm the course extract's provenance, and complete the conclusion with your actual results and one or two subgroup observations. The notebook contains the modeling and evaluation code walkthrough, not just a command that runs an opaque script.

Submit workbook.html and video_url.txt, where the latter contains your presentation link. Do not submit report.html instead of the notebook export. The presentation and later peer-grading responses.txt remain separate work.

## 7. Evaluation limitations

The split reserves the last two provided interactions per eligible user. It is not a global time split. Validation and test target positions can therefore overlap in calendar time across users.

Negatives are sampled according to training item frequency, excluding the target and books already observed for that user. This differs from Assignment 1's original candidate construction. **Do not compare these local accuracies directly with the old 0.9187 leaderboard score.**

All methods use the same candidate pairs within each phase. A sampled negative is an unobserved comparison item, not a verified dislike. Two-candidate accuracy is not full-catalog ranking quality.

Unseen candidates or unusable embeddings trigger a common popularity fallback for collaborative models. An unseen positive consequently loses to a known negative. Fallback rates and unseen-target subgroup results expose this behavior rather than removing those cases.

## 8. Optional synthetic tests and file guide

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

These tests create a tiny dataset in a temporary directory. They cover chronological splitting, ties, invalid input, unread negatives, saturated catalogs, score symmetry, fallback behavior, weight selection, bootstrap intervals, table mapping, report generation, and notebook export. They do not assess performance on the course data.

| Source file | Responsibility |
|---|---|
| assignment2.py | Data preparation, BPR, history scores, selection, and evaluation. |
| reporting.py | Cached-result plots, tables, and standalone browser report. |
| workbook.ipynb | Course-facing narrative, code walkthrough, and result displays. |
| export_notebook.py | Execute the report notebook and export submission HTML. |
| tests/test_assignment2.py | Synthetic edge-case and integration checks. |
| requirements.txt | Reproducible package versions. |

No trained models, course CSVs, or synthetic benchmark scores are included in this ZIP.
