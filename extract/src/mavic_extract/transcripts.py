"""Import existing language screening results and transcripts instead of running Whisper.

The imported records take the place of the language and transcription stages, so the
text stage and the exports treat them exactly like Whisper output. They are marked as
imported and are never overwritten by a later run of those stages.
"""
import math

import pandas as pd

from .project import VERSION, atomic, number, signed
from .speech import eligible

REQUIRED = ("video_id", "language", "lang_confidence", "text")

def import_transcripts(project, table, *, device="cpu", source=""):
    """Write language and transcription records from a table of earlier results.

    table: DataFrame or CSV path with columns video_id, language (Whisper code),
    lang_confidence (screening probability of that language) and text (the full
    original-language transcript). Videos absent from the table, or without a confidence,
    are recorded as not eligible for transcription. device only labels the records.
    Returns a per-video summary.
    """
    frame = pd.read_csv(table, dtype={"video_id": "string"}, keep_default_na=False, na_values=[""]) if not isinstance(table, pd.DataFrame) else table.copy()
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError("Transcript table is missing columns: " + ", ".join(missing))
    frame["video_id"] = frame["video_id"].astype(str)
    if frame["video_id"].duplicated().any():
        raise ValueError("Transcript table contains duplicate video IDs")
    lookup = frame.set_index("video_id")
    unknown = sorted(set(lookup.index) - {row["video_id"] for row in project.manifest})
    if unknown:
        raise ValueError(f"{len(unknown)} transcript IDs are not in the project, e.g. {unknown[:3]}")
    project.verify_inputs()
    options = dict(device=device)
    summary = []
    for row in project.manifest:
        entry = lookup.loc[row["video_id"]] if row["video_id"] in lookup.index else None
        language = _language_record(row, entry, options, source)
        atomic(project._file(row, "language"), language)
        transcription = _transcription_record(row, entry, language, options, source)
        atomic(project._file(row, "transcription"), transcription)
        summary.append({"video_id": row["video_id"], "eligible": bool(language["detail"].get("eligible")),
                        "transcript": bool(transcription["detail"].get("text")),
                        "reason": transcription["detail"].get("reason", "")})
    return pd.DataFrame(summary)

def _base(row, options, parent=None):
    return dict(version=VERSION, input=row["sha256"], parent=parent, options=options, values={}, detail={}, ok=False)

def _language_record(row, entry, options, source):
    item = _base(row, options)
    if row["error"]:
        item["detail"] = {"reason": row["error"], "imported": True, "source": source}
        return signed(item)
    confidence = number(entry["lang_confidence"]) if entry is not None else None
    if row.get("has_audio") is False:
        detail = {"reason": "No audio stream", "eligible": False}
    elif confidence is None:
        detail = {"language": None, "eligible": False,
                  "reason": "Imported: no language confidence above .98 recorded"}
    else:
        language = str(entry["language"]).strip()
        if not language:
            raise ValueError(f"{row['video_id']}: a confidence was given without a language")
        detail = {"language": language, "eligible": eligible(confidence)}
        item["values"] = {"lang_confidence": confidence}
    detail.update(imported=True, source=source)
    item.update(ok=True, detail=detail)
    return signed(item)

def _transcription_record(row, entry, language, options, source):
    item = _base(row, options, parent=language.get("signature"))
    if not language["ok"]:
        item["detail"] = {"reason": "Complete the language stage first", "imported": True, "source": source}
        return signed(item)
    screening = language["detail"]
    if not screening.get("eligible"):
        detail = {"reason": screening.get("reason", "Language confidence did not exceed .98")}
    else:
        text = entry["text"]
        text = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text).strip()
        if not text:
            item["detail"] = {"reason": "Imported transcript is empty", "imported": True, "source": source}
            return signed(item)
        detail = {"text": text, "language": screening["language"]}
    detail.update(imported=True, source=source)
    item.update(ok=True, detail=detail)
    return signed(item)
