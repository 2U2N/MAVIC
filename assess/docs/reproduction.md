# Reproduction

## Scope

This folder permits four levels of verification:

1. **Unit and synthetic workflow tests.** These generate deterministic
   feature tables and embedding arrays at runtime and exercise selection,
   alignment, probing, and plotting without restricted inputs.
2. **Reference-pipeline inspection.** OpenCLIP, LCO, and F2LLM loaders,
   batching, sharding, resumption, validation, and consolidation are tested with
   mocks. No model weights or GPU are required.
3. **Aggregate paper reproduction.** Identifier-free score tables regenerate
   the supplied manuscript figures and appendix table.
4. **Refitting from the released dataset.** The video-level candidate features
   and the three reference embeddings on Zenodo reproduce the feature selection
   and all coverage scores.

The videos, transcripts and donor data are not released, so the extraction
itself and the donor-level audience analysis cannot be rerun on the study
corpus.

## Validation without restricted inputs

```bash
python -m pip install -e '.[test,analysis]'
pytest -m "not integration and not model and not lco_model"
```

## Figure and table regeneration

From the repository root:

```bash
python -m paper.analysis.reproduce_figures
```

The scripts read from `paper/results/` and write regenerated copies below
`paper/generated/`. They do not access private data or refit embeddings.

## Refitting from the released dataset

Download the dataset from Zenodo
([DOI 10.5281/zenodo.DATASET-DOI](https://doi.org/10.5281/zenodo.DATASET-DOI))
into `mavic-dataset/` and check it with `shasum -a 256 -c SHA256SUMS` in that
folder. From the `assess/` folder, with the package installed:

```bash
mavic select --full-candidates mavic-dataset/candidates.csv \
  --linguistic-candidates mavic-dataset/candidates_linguistic.csv \
  --config config/mavic-v1-selection.yaml --output-dir refit/selected

mavic probe --full-features refit/selected/decorrelated_df_full-dataset.csv \
  --linguistic-features refit/selected/decorrelated_df_linguistic-dataset.csv \
  --representation OpenCLIP=mavic-dataset/embeddings/openclip.npz \
  --representation LCO=mavic-dataset/embeddings/lco.npz \
  --representation F2LLM=mavic-dataset/embeddings/f2llm.npz \
  --output-dir refit/coverage
```

`refit/coverage/coverage_scores_long.csv` then matches
`paper/results/coverage_scores_long.csv`. The selection reproduces the 133
features of `mavic_v1.csv`, and the probing cohorts contain 18,521 and 10,339
videos. Fold assignment depends on the sorted video identifiers; the dataset's
identifiers keep the order used in the study, so the folds are identical.

## Full-data input sequence

With the extractor's exports and embedding runs, the same commands apply:

```bash
mavic select --full-candidates exports/candidates.csv \
  --linguistic-candidates exports/candidates_linguistic.csv \
  --config config/mavic-v1-selection.yaml --output-dir selected

mavic probe --full-features selected/decorrelated_df_full-dataset.csv \
  --linguistic-features selected/decorrelated_df_linguistic-dataset.csv \
  --representation NAME=/path/to/representation.npz \
  --output-dir coverage
```

The appendix table is built from the selection audit with display names from
the extractor's feature dictionary:

```bash
python -m paper.analysis.build_correlation_appendix_table \
  --selection-audit selected/correlation_audit.csv \
  --feature-dictionary exports/feature_dictionary.csv --output-dir tables
```

Reference embedding configuration is recorded in
`config/reference-representations.yaml`. Real model runs are deliberately not
part of CPU acceptance.
