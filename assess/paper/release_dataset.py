"""Build the Zenodo dataset of video-level MAVIC features and embeddings.

Run from the ``assess/`` folder in the analysis environment::

    python -m paper.release_dataset \\
        --exports EXTRACT_PROJECT/exports \\
        --representation openclip=REPRESENTATIONS/openclip \\
        --representation lco=REPRESENTATIONS/lco \\
        --representation f2llm=REPRESENTATIONS/f2llm \\
        --output mavic-dataset

Videos are identified by their YouTube video IDs. The output contains no donor
information. Rows are sorted by video ID, so nothing about the order in which
videos were sampled from donors remains. The probing assigns folds in the
sorted order of the IDs, so ``mavic select`` and ``mavic probe`` on the
released files reproduce the published coverage scores exactly.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from mavic.io import load_representation, parse_representation_specs

TABLES = (
    "candidates.csv",
    "candidates_linguistic.csv",
    "cohorts.csv",
    "missing.csv",
)
DICTIONARY = "feature_dictionary.csv"


CARD = """# MAVIC video-level features and embeddings

Video-level candidate features and video embeddings of the {n_videos:,} YouTube
videos analysed in Wegmann, Olesen, Nielbo and Bechmann, *Probing Computational
Video Representations with MAVIC: A Multimodal Assessment Vocabulary for
Interpretability and Coverage*. Code: https://github.com/2U2N/MAVIC
(https://doi.org/10.5281/zenodo.24113207), version 1.0.1.

The videos were sampled from watch histories donated by Danish YouTube users,
20 per donor. This dataset contains no information about the donors and no link
between donors and videos. Rows are sorted by identifier.

## Identifiers

Videos are identified by their YouTube video IDs (`video_id`), so each video's
page is at `https://www.youtube.com/watch?v=<video_id>`. All videos were
public when they were sampled; some may have been removed since. `mavic probe`
assigns cross-validation folds in the sorted order of the IDs, so refitting
reproduces the published coverage scores exactly.

## Files

| File | Content |
| --- | --- |
{file_rows}

Column definitions, units, sampling and aggregation are in
`feature_dictionary.csv`. `missing.csv` explains empty cells. Embeddings are
float32 arrays `embeddings` aligned with the string array `video_ids`; load
them with `numpy.load(path)`. Check the download with `shasum -a 256 -c SHA256SUMS`.

## Reproducing the coverage scores

Install the `assess` package of MAVIC 1.0.1 and follow "Refitting from the
released dataset" in `assess/docs/reproduction.md`.

## Not included

Watch histories, donor demographics, video files, video metadata and
transcripts cannot be shared for reasons of participant privacy and copyright.

## Licence

CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Please cite the
article and this dataset.
"""

DESCRIPTIONS = {
    "candidates.csv": "271 candidate features for every video (input of `mavic select`)",
    "candidates_linguistic.csv": "the same columns for videos with linguistic measurements",
    "cohorts.csv": "per video: complete audiovisual and linguistic measurements, and which are missing",
    "missing.csv": "reason for every empty cell",
    "feature_dictionary.csv": "definition, unit, sampling and aggregation of every feature",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--representation", action="append", default=[], required=True,
                        help="NAME=PATH to an NPZ or embedding-run directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} is not empty")

    # round_trip keeps every value exactly as exported.
    tables = {name: pd.read_csv(args.exports / name, dtype={"video_id": str},
                                float_precision="round_trip")
              for name in TABLES if (args.exports / name).is_file()}
    for name in ("candidates.csv", "candidates_linguistic.csv"):
        if name not in tables:
            parser.error(f"{args.exports / name} is missing")
    representations = [load_representation(name, path)
                       for name, path in parse_representation_specs(args.representation)]

    ids = set()
    for frame in tables.values():
        ids.update(frame["video_id"].tolist())
    for representation in representations:
        ids.update(representation.video_ids.tolist())
    ids = sorted(ids)

    output.mkdir(parents=True, exist_ok=True)
    files = []
    for name, frame in tables.items():
        frame = frame.sort_values("video_id", kind="mergesort").reset_index(drop=True)
        frame.to_csv(output / name, index=False)
        files.append(output / name)
    dictionary = pd.read_csv(args.exports / DICTIONARY)
    dictionary.to_csv(output / DICTIONARY, index=False)
    files.append(output / DICTIONARY)
    shapes, name_of = {}, {}
    for representation in representations:
        video_ids = np.asarray(representation.video_ids.tolist(), dtype=np.str_)
        order = np.argsort(video_ids, kind="stable")
        # Flat file names, because Zenodo records have no folders.
        target = output / f"embeddings_{representation.name.lower()}.npz"
        np.savez_compressed(target, video_ids=video_ids[order],
                            embeddings=np.asarray(representation.embeddings, dtype=np.float32)[order])
        shapes[representation.name] = representation.embeddings.shape
        name_of[target.name] = representation.name
        files.append(target)

    rows = [f"| `{path.relative_to(output).as_posix()}` | "
            + (DESCRIPTIONS.get(path.name)
               or "{} embeddings, {:,} videos × {:,} dimensions".format(
                   name_of[path.name], *shapes[name_of[path.name]]))
            + " |" for path in files]
    card = CARD.format(n_videos=len(ids), file_rows="\n".join(rows))
    (output / "README.md").write_text(card, encoding="utf-8")
    files.append(output / "README.md")

    with (output / "SHA256SUMS").open("w", encoding="utf-8") as handle:
        for path in files:
            handle.write(f"{sha256(path)}  {path.relative_to(output).as_posix()}\n")

    print(f"Wrote {output}")
    print(f"  videos: {len(ids)}")
    for name in tables:
        print(f"  {name}: {len(tables[name])} rows")
    for name, shape in shapes.items():
        print(f"  embeddings_{name.lower()}.npz: {shape[0]} x {shape[1]}")
    if "missing.csv" in tables:
        # Reasons come from extraction logs; check that none names a local path.
        print("  reasons in missing.csv:")
        for reason, count in tables["missing.csv"]["reason"].value_counts().items():
            print(f"    {count:>8}  {reason}")


if __name__ == "__main__":
    main()
