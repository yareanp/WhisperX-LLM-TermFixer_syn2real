"""Score plain Whisper on the Eka tuning set, from the files transcribe_eka.py saved.

    python score_eka.py

Drug names found, in two ways:
    top 1     the name is in Whisper's first transcript (plain Whisper)
    any of 10 the name is in at least one transcript: the most that choosing a transcript could reach
A name counts only if it is spelled exactly right, ignoring capitals, punctuation and hyphens.
Every drug is also written to runs/drugs_tuning_<model>.csv, to look at the mistakes.
"""
import json
import re
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein


def words_of(text):
    return re.findall(r"[a-z0-9]+", str(text).lower().replace("'", ""))


def has_name(name, words):
    parts = name.split()
    if len(parts) == 1:
        return name in words
    joined = "".join(parts)      # "zerodol sp" also matches "ZerodolSP"
    return any("".join(words[i:i + n]) == joined
               for i in range(len(words)) for n in range(1, len(parts) + 1))


def percent(series):
    return f"{100 * series.mean():.1f}%" if len(series) else "-"


def report(model, clips, kinds):
    path = Path("runs") / f"whisper_tuning_{model}.jsonl"
    saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    segments = {s["clip_id"]: s["segments"] for s in saved}
    done = clips[clips["clip_id"].isin(segments)]
    print(f"\n{'=' * 64}\n{model}: {len(done)} of {len(clips)} tuning clips")

    drugs, errors, length, silent = [], 0, 0, 0
    for c in done.itertuples():
        segs = segments[c.clip_id]
        silent += not segs
        top = words_of(" ".join(s["texts"][0] for s in segs))
        every = [words_of(t) for s in segs for t in s["texts"]]
        reference = words_of(c.text)
        errors += Levenshtein.distance(reference, top)
        length += len(reference)
        for name in json.loads(c.drugs):
            in_top = has_name(name, top)
            kind = {"both": "generic", "variant": "brand"}.get(kinds.get(name), kinds.get(name, "not in lexicon"))
            drugs.append({
                "clip_id": c.clip_id, "speaker": c.speaker, "recording": c.recording_context,
                "drugs_in_clip": "several" if c.n_drugs > 1 else "one", "kind": kind, "drug": name,
                "top1": in_top, "any10": in_top or any(has_name(name, w) for w in every),
                "whisper": " ".join(s["texts"][0] for s in segs), "reference": c.text})
    d = pd.DataFrame(drugs)
    print(f"Word error rate: {100 * errors / length:.1f}%   Clips where no speech was detected: {silent}")

    rows = [("all drugs", d)]
    for column in ("recording", "drugs_in_clip", "kind"):
        rows += [(f"{column}: {value}", part) for value, part in d.groupby(column)]
    table = pd.DataFrame([(n, len(x), percent(x["top1"]), percent(x["any10"])) for n, x in rows],
                         columns=["", "drugs", "top 1", "any of 10"])
    print(table.to_string(index=False))
    per_speaker = d.dropna(subset=["speaker"]).groupby("speaker")[["top1", "any10"]].mean()
    print(f"Average per speaker ({len(per_speaker)} speakers): top 1 {percent(per_speaker['top1'])}, "
          f"any of 10 {percent(per_speaker['any10'])}")
    several = d[d["drugs_in_clip"] == "several"].groupby("clip_id")[["top1", "any10"]].all()
    print(f"Clips with several drugs where all are right ({len(several)} clips): top 1 {percent(several['top1'])}")
    d.to_csv(Path("runs") / f"drugs_tuning_{model}.csv", index=False, encoding="utf-8")


def main():
    clips = pd.read_csv("data/eka/tuning.csv")
    if set(clips["split"]) != {"tuning"}:
        raise SystemExit("tuning.csv contains clips from another set. Stop and check.")
    lexicon = pd.read_csv("lexicon/drug_lexicon.csv", keep_default_na=False)
    kinds = dict(zip(lexicon["term"], lexicon["kind"]))
    models = [p.stem.replace("whisper_tuning_", "") for p in Path("runs").glob("whisper_tuning_*.jsonl")]
    for model in sorted(models, reverse=True):
        report(model, clips, kinds)


if __name__ == "__main__":
    main()
