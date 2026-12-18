# Changelog

## 1.0.1

This release produced the results reported in the paper. It was validated by
running the complete extraction, feature selection, probing and audience
analysis on the study corpus (see [`extract/VALIDATION.md`](extract/VALIDATION.md)).

### Fixed

- **Text features for Korean, Japanese and Chinese.** TextDescriptives binds
  its spaCy extensions to the first language pipeline loaded in a process. A
  Korean, Japanese or Chinese text processed after another language failed in
  the syllable counter; in the reverse order, English texts lost the
  syllable-based measures. The components are now rebuilt whenever the
  language changes (`linguistic.py`).
- **Volatility of a constant series** is now 0 instead of NaN (`acoustic.py`).
- **Angular deviation of identical angles** is now 0 instead of NaN. Rounding
  had pushed the mean resultant length above 1; it is now clipped (`motion.py`).
- **Memory leak.** A MediaPipe hand detector was created for every video and
  never closed. It is now closed, and worker processes are replaced after 25
  videos (`appearance_measures.py`, `project.py`).
- **LCO dependencies.** `qwen-omni-utils` imports `audioread` without declaring
  it and needs librosa 0.11; both are now pinned in the `lco` extra.

### Changed

- **Duration source.** `duration_source="metadata"` exports the duration
  YouTube reports in the yt-dlp `.info.json` sidecar instead of the measured
  file duration. The default stays `"file"`; the feature dictionary describes
  the source used. Videos without a reported duration (livestreams) are
  excluded and counted by `mavic select` instead of stopping it.
- **Words per minute** is now the TextDescriptives `doc_length` (all spaCy
  tokens) per minute of the exported duration; unit "tokens/min".
- **Candidate order.** The greedy correlation filter keeps the earlier of two
  correlated features, so column order decides ties. The feature registry now
  uses the order that yields the 133-feature MAVIC v1 vocabulary, and gains a
  `display_name` column.
- **One environment for all platforms.** The extractor pins mediapipe 0.10.18
  and spaCy 3.8.7 everywhere; the analysis lock file records scikit-learn 1.10.0.

### Added

- `run(stage, workers=N)` processes videos in parallel. Each worker slot is
  replaced after 25 videos and finished videos are skipped before they reach a
  worker; parallel and sequential results are identical (test).
- `mavic_extract.transcripts.import_transcripts` imports existing
  language-screening and transcription results; imported records are never
  overwritten.
- `candidates_linguistic.csv` export, the linguistic input of `mavic select`.
- Selection audits: `row_filter_audit.csv` counts missing and too-short
  durations, and the SD-over-volatility preference records whether each pair
  exceeds the correlation threshold.
- `build_correlation_appendix_table.py --selection-audit --feature-dictionary`
  builds the feature-selection table from `mavic select` output;
  `reproduce_figures.py --results-dir` regenerates the figures from any
  results folder.
- Pipeline figure and module table in the README; refitting instructions for
  the Zenodo dataset in `assess/docs/reproduction.md`.
- The literature review behind the candidate features (30 publications, 434
  coded mentions) in `docs/literature-review/`, as CSV and spreadsheet.
- Tests: extraction 14 (9 new), assessment 130 (3 new).

### Results

The aggregate results and figures in `assess/paper/` were regenerated with this
release.

## 1.0.0

Initial public release, accompanying the preprint.
