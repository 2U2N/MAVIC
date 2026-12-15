from functools import lru_cache
from importlib import metadata
import subprocess
import sys

def pipeline_language(code):
    return "nb" if code == "no" else code

def install_models(names):
    for name in names:
        try:
            if metadata.version(name) == "3.8.0":
                continue
        except metadata.PackageNotFoundError:
            pass
        filename = f"{name}-3.8.0-py3-none-any.whl"
        url = f"https://github.com/explosion/spacy-models/releases/download/{name}-3.8.0/{filename}"
        subprocess.run([sys.executable, "-m", "pip", "install", url], check=True)

GROUPS = ("quality","descriptive_stats","readability","pos_proportions","dependency_distance")
_active = {"name": None, "extensions": None}

@lru_cache(maxsize=None)  # keep every language's spaCy model loaded
def _model(name):
    import spacy
    if metadata.version(name) != "3.8.0":
        raise ValueError(f"Expected {name} version 3.8.0")
    return spacy.load(name)

def _extension_tables():
    from spacy.tokens.underscore import Underscore
    return Underscore.doc_extensions, Underscore.span_extensions, Underscore.token_extensions

def pipeline(name):
    """The spaCy model `name` with the TextDescriptives components added.

    TextDescriptives registers its Doc, Span and Token extensions once per process, bound to the
    components of the first pipeline that adds them. Several languages in one process would then
    use the first language's settings: a Korean text after an English one fails in the syllable
    counter, and an English text after a Korean one gets no syllable-based measures. So when the
    language changes, the previous components and their extensions are removed and rebuilt here.
    """
    import textdescriptives  # registers the component factories
    nlp = _model(name)
    if _active["name"] == name:
        return nlp
    if _active["name"] is not None:
        previous = _model(_active["name"])
        for group in GROUPS:
            previous.remove_pipe(f"textdescriptives/{group}")
        for table, names in zip(_extension_tables(), _active["extensions"]):
            for key in names:
                table.pop(key, None)
    before = [set(table) for table in _extension_tables()]
    for group in GROUPS:
        nlp.add_pipe(f"textdescriptives/{group}")
    _active.update(name=name, extensions=[set(table) - old for table, old in zip(_extension_tables(), before)])
    return nlp

def measure(transcription, duration, names):
    import textdescriptives
    item = transcription["detail"]
    if not item.get("text"):
        return {}, {"reason":item.get("reason","No transcript")}
    lang = pipeline_language(item["language"])
    name = next((n for n in names if n.startswith(lang + "_")), None)
    if name is None:
        return {}, {"reason":f"No selected pipeline for {lang}"}
    doc = pipeline(name)(item["text"])
    result = textdescriptives.extract_df(doc, include_text=False).iloc[0].to_dict()
    # As in the study: transcript length (TextDescriptives doc_length, all spaCy tokens)
    # per minute of the exported duration.
    count = len(doc)
    result["words_per_minute"] = 60 * count / duration if duration else None
    return result, {"pipeline":name,"doc_length":count}
