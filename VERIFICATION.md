# Verification

The implementation was checked using synthetic data only. No course CSV was opened, scanned, or used for training or evaluation during development.

Eleven synthetic tests passed:

- Seven tests cover chronological splits, short histories, timestamp ties, invalid inputs, fixed unread-negative sampling, no eligible negative, score symmetry and ties, fallback behavior, validation weight selection, and bootstrap calculations.
- Four integration tests cover the actual implicit BPR backend and table mapping, overwrite protection, cached report generation without access to the input CSV, and execution/export of every notebook code cell.

The integration fixture contains 72 fabricated user/book interactions. Its BPR fits use four latent factors and two epochs. Those runs check functionality, not predictive quality. Synthetic scores are not included as project results.

Syntax compilation and the command-line help path also passed. Notebook export produced valid HTML beginning with the assignment's required doctype and captured the executed cells' rich outputs.

Verification used Linux and Python 3.12 with the versions in requirements.txt. Windows/macOS execution, full-data runtime, memory consumption, and accuracy remain unmeasured. Run locally to obtain the main result table.

The first notebook-export attempt encountered this environment's restrictions on local sockets. The delivered exporter uses IPython within the Python process and passed the export test without requiring sockets.
