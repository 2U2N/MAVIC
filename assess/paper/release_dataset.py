"""Build the Zenodo dataset of video-level MAVIC features and embeddings.

Run from the ``assess/`` folder in the analysis environment::

    python -m paper.release_dataset \\
        --exports EXTRACT_PROJECT/exports \\
        --metadata-dir VIDEO_FOLDER \\
        --representation openclip=REPRESENTATIONS/openclip \\
        --representation lco=REPRESENTATIONS/lco \\
        --representation f2llm=REPRESENTATIONS/f2llm \\
        --ids hybrid --min-views 100 \\
        --output mavic-dataset --report id_screen_report.csv

The output contains no donor information. Rows are sorted by identifier, so
nothing about the order in which videos were sampled from donors remains.

Identifier policies (``--ids``):

``real``
    YouTube video IDs.
``pseudonymous``
    ``v00001`` ... in the sorted order of the YouTube IDs.
``hybrid`` (default)
    YouTube IDs, except for videos that were not public at download, had fewer
    than ``--min-views`` views, or have no metadata. Each of those gets a
    placeholder made of the preceding released ID, ``~`` and a counter.

All three policies keep the sorted order of the identifiers, which the probing
uses to assign folds, so ``mavic select`` and ``mavic probe`` on the released
files reproduce the published coverage scores exactly.

The screening report (``--report``) lists each flagged YouTube ID with the
reason. It is for the authors only and must not be published; the script
refuses to write it inside the output folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


def screen(ids: list[str], metadata_dir: Path, min_views: int) -> pd.DataFrame:
    """Return one row per ID with availability, view count and the flag reason."""
    rows = []
    for video_id in ids:
        path = metadata_dir / f"{video_id}.info.json"
        availability = views = None
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                info = json.load(handle)
            availability = info.get("availability")
            views = info.get("view_count")
            reason = ""
            if availability not in (None, "public"):
                reason = f"availability={availability}"
            elif views is not None and views < min_views:
                reason = f"view_count<{min_views}"
        else:
            reason = "no metadata"
        rows.append(dict(video_id=video_id, availability=availability,
                         view_count=views, reason=reason))
    return pd.DataFrame(rows)


def mapping(ids: list[str], policy: str, flagged: set[str]) -> dict[str, str]:
    """Map YouTube IDs to released IDs without changing their sorted order."""
    ordered = sorted(ids)
    if policy == "real":
        result = {video_id: video_id for video_id in ordered}
    elif policy == "pseudonymous":
        width = len(str(len(ordered)))
        result = {video_id: f"v{rank:0{width}d}" for rank, video_id in enumerate(ordered, 1)}
    else:
        result, previous, counter = {}, "!", 0
        for video_id in ordered:
            if video_id in flagged:
                counter += 1
                result[video_id] = f"{previous}~{counter:03d}"
            else:
                result[video_id] = previous = video_id
                counter = 0
    released = [result[video_id] for video_id in ordered]
    if released != sorted(released) or len(set(released)) != len(released):
        raise RuntimeError("identifier mapping does not preserve the sorted order")
    return result


ID_TEXT = {
    "real": "Videos are identified by their YouTube video IDs.",
    "pseudonymous": (
        "Videos are identified by pseudonymous IDs (v00001, ...) assigned in the "
        "sorted order of their YouTube IDs. The mapping is not released."
    ),
    "hybrid": (
        "Videos are identified by their YouTube video IDs, except {flagged} videos "
        "that were not public when they were downloaded, had fewer than {min_views} "
        "views, or lack metadata. Their ID is replaced by the preceding released ID "
        "followed by ~ and a counter."
    ),
}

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

{id_text} All identifiers keep the sorted order of the YouTube IDs, which
`mavic probe` uses to assign cross-validation folds, so refitting reproduces
the published coverage scores exactly.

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
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--representation", action="append", default=[], required=True,
                        help="NAME=PATH to an NPZ or embedding-run directory")
    parser.add_argument("--ids", choices=("hybrid", "real", "pseudonymous"), default="hybrid")
    parser.add_argument("--min-views", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)

    output = args.output.resolve()
    if output in args.report.resolve().parents:
        parser.error("--report must be outside the output folder")
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} is not empty")

    tables = {name: pd.read_csv(args.exports / name, dtype={"video_id": str})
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

    screened = screen(ids, args.metadata_dir, args.min_views)
    flagged = set(screened.loc[screened["reason"] != "", "video_id"])
    if args.ids == "real" and flagged:
        print(f"Note: {len(flagged)} videos would be flagged under --ids hybrid.")
    released = mapping(ids, args.ids, flagged)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    screened["view_count"] = screened["view_count"].astype("Int64")
    screened.assign(released_id=screened["video_id"].map(released)).loc[
        screened["reason"] != ""].to_csv(args.report, index=False)

    output.mkdir(parents=True, exist_ok=True)
    (output / "embeddings").mkdir()
    files = []
    for name, frame in tables.items():
        frame = frame.assign(video_id=frame["video_id"].map(released))
        frame = frame.sort_values("video_id", kind="mergesort").reset_index(drop=True)
        frame.to_csv(output / name, index=False)
        files.append(output / name)
    dictionary = pd.read_csv(args.exports / DICTIONARY)
    dictionary.to_csv(output / DICTIONARY, index=False)
    files.append(output / DICTIONARY)
    shapes = {}
    for representation in representations:
        new_ids = np.asarray([released[v] for v in representation.video_ids.tolist()], dtype=np.str_)
        order = np.argsort(new_ids, kind="stable")
        target = output / "embeddings" / f"{representation.name.lower()}.npz"
        np.savez_compressed(target, video_ids=new_ids[order],
                            embeddings=np.asarray(representation.embeddings, dtype=np.float32)[order])
        shapes[representation.name] = representation.embeddings.shape
        files.append(target)

    rows = [f"| `{path.relative_to(output).as_posix()}` | "
            + (DESCRIPTIONS.get(path.name)
               or "{} embeddings, {:,} videos × {:,} dimensions".format(
                   path.stem, *shapes[[n for n in shapes if n.lower() == path.stem][0]]))
            + " |" for path in files]
    card = CARD.format(
        n_videos=len(ids),
        id_text=ID_TEXT[args.ids].format(flagged=len(flagged), min_views=args.min_views),
        file_rows="\n".join(rows),
    )
    (output / "README.md").write_text(card, encoding="utf-8")
    files.append(output / "README.md")

    with (output / "SHA256SUMS").open("w", encoding="utf-8") as handle:
        for path in files:
            handle.write(f"{sha256(path)}  {path.relative_to(output).as_posix()}\n")

    counts = screened["reason"].replace("", "released as YouTube ID").value_counts()
    print(f"Wrote {output}")
    print(f"  identifiers: {len(ids)} ({args.ids}); screening:")
    for reason, count in counts.items():
        print(f"    {reason}: {count}")
    for name in tables:
        print(f"  {name}: {len(tables[name])} rows")
    for name, shape in shapes.items():
        print(f"  embeddings/{name.lower()}.npz: {shape[0]} x {shape[1]}")
    print(f"  screening report (do not publish): {args.report}")


if __name__ == "__main__":
    main()
