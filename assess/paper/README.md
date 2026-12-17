# Paper reproduction layer

This directory contains:

- `analysis/` contains the submitted paper's analysis and plotting code.
- `results/` contains aggregate, identifier-free score tables and correlation
  audits.
- `figures/` contains the supplied manuscript figures.
- `configs/` records the exact feature-selection, probing, representation, and
  figure settings.

The released aggregate tables are sufficient to regenerate every supplied
figure and the correlation appendix table:

```bash
python -m paper.analysis.reproduce_figures
```

By default, regenerated files are written below `paper/generated/`, leaving
the verified submission artifacts unchanged.

The feature selection and the coverage scores can be recomputed from the
video-level features and embeddings in the Zenodo dataset
([DOI 10.5281/zenodo.DATASET-DOI](https://doi.org/10.5281/zenodo.DATASET-DOI));
see `../docs/reproduction.md`. The donor-level analysis code is included for
inspection and synthetic tests; running it requires the donor demographics and
watch events, which are not distributed. Neither this folder nor the dataset
contains participant IDs, donor metadata, or any link between donors and videos.

The wide `coverage_scores.csv` is retained to trace the submitted figures.
`coverage_scores_long.csv` is the equivalent tidy representation used by the
reusable interface: one row per feature and representation.
