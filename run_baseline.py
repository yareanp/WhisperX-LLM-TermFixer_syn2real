"""Replay the authors' correction on saved Eka tuning hypotheses, without audio.

    python run_baseline.py --model small --limit 20 --no-lm
    python run_baseline.py --model large-v3

Each output line holds the first hypothesis (plain), the authors' selection
(chosen) and the corrected transcript (final), joined across a clip's segments.
"""
import argparse
import json
import math
import time
from collections import defaultdict
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from rapidfuzz.distance import Levenshtein

from score_eka import has_name, words_of


RUNS = Path("runs")
STAGES = ["plain", "chosen", "final"]
K = 10
# The overnight drugs_tuning CSVs contain one row per (clip, drug).
# Use their top1 counts only as a cross-check, never for choosing hypotheses.
EXPECTED_TOP1 = {"small": (243, 1133), "large-v3": (395, 1133)}


def plain_text(segments):
    return " ".join(s["texts"][0] for s in segments)


def check_plain(model, labels, saved):
    """Catch the wrong model or a changed tuning set before a full GPU run."""
    hits = total = 0
    for cid, segments in saved.items():
        words = words_of(plain_text(segments))
        drugs = labels[cid].drugs
        hits += sum(has_name(name, words) for name in drugs)
        total += len(drugs)
    expected_hits, expected_total = EXPECTED_TOP1[model]
    if (hits, total) != (expected_hits, expected_total):
        raise ValueError(f"{model}: plain Whisper found {hits}/{total} drugs. "
                         f"Expected {expected_hits}/{expected_total}. Check the saved run and tuning labels.")
    print(f"Plain Whisper check passed: {hits}/{total} ({hits / total:.1%})")


def load_inputs(model):
    clips = pd.read_csv("data/eka/tuning.csv")
    if set(clips["split"]) != {"tuning"} or clips["clip_id"].duplicated().any():
        raise ValueError("Expected unique tuning clips only. Check data/eka/tuning.csv.")
    clips["drugs"] = clips["drugs"].map(json.loads)
    if (clips["drugs"].map(len) != clips["n_drugs"]).any():
        raise ValueError("Drug counts disagree with the tuning labels.")
    clips["recording_context"] = clips["recording_context"].fillna("unknown")
    clips["text"] = clips["text"].fillna("")
    labels = {c.clip_id: c for c in clips.itertuples()}

    # transcribe_eka.py already shuffled the clips. Keep its order for --limit.
    saved = {}
    path = RUNS / f"whisper_tuning_{model}.jsonl"
    with path.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            cid, segments = item["clip_id"], item["segments"]
            if cid not in labels or cid in saved:
                raise ValueError(f"{path}: unexpected or duplicate clip {cid}")
            for s in segments:  # An empty segment list is a valid silent clip.
                texts, scores = s["texts"], s["scores"]
                if not (len(texts) == len(scores) == K and
                        all(isinstance(t, str) for t in texts) and
                        all(math.isfinite(v) for v in scores)):
                    raise ValueError(f"{path}: expected {K} texts and scores per segment in {cid}")
            saved[cid] = segments
    if not saved:
        raise ValueError(f"No saved clips in {path}")

    # Like score_eka.report, score only clips saved by transcribe_eka.py.
    # A missing record is an unscored clip. A record with [] segments is scored as silence.
    missing = labels.keys() - saved.keys()
    missing_drugs = sum(labels[cid].n_drugs for cid in missing)
    print(f"Whisper coverage: {len(saved)}/{len(labels)} tuning clips. "
          f"Missing from JSONL: {len(missing)} clips, {missing_drugs} drug targets.")
    return labels, saved


class SavedWhisper:
    """Only the part of Whisper that FasterWhisperPipeline._forward calls."""

    def __init__(self):
        self.segments = []

    def generate_segment_batched(self, inputs, tokenizer, options, num_hypotheses):
        return ([s["texts"] for s in self.segments], [s["scores"] for s in self.segments])


def build_pipeline(asr, terms, use_lm):
    # The authors catch load failures and print the exception. Keep it for diagnostics.
    with redirect_stdout(StringIO()) as messages:
        pipeline = asr.FasterWhisperPipeline(
            model=SavedWhisper(), vad=None, vad_params={}, options=None,
            tokenizer=SimpleNamespace(language_code="en", task="transcribe"), device="cpu",
            lexicon_terms=terms, num_hypotheses=K, use_lm=use_lm, deep_lm=True,
            lm_name="BSC-LT/salamandra-2b", lm_threshold=0.01,
        )
    if use_lm and (pipeline.lm_model is None or pipeline.lm_tokenizer is None):
        raise RuntimeError(f"LLM loading failed. Stopping before correction.\n{messages.getvalue()}")
    pipeline._normalize = lru_cache(maxsize=None)(pipeline._normalize)
    return pipeline


def correct_clip(pipeline, cid, segments):
    pipeline.model.segments = segments
    chosen, corrected = [], []
    replace = pipeline._phonetic_lexicon_replace

    def record(text, *args, **kwargs):
        result = replace(text, *args, **kwargs)
        chosen.append(text)
        corrected.append(result)
        return result

    # The original _forward owns selection, tie-breaking, replacement and LM decisions.
    # Keep what the authors print: every suggestion, and the ones that were accepted.
    log = StringIO()
    with patch.object(pipeline, "_phonetic_lexicon_replace", record), redirect_stdout(log):
        final = pipeline._forward({"inputs": None})["text"]
    if len(chosen) != len(segments) or corrected != final:
        raise RuntimeError(f"Unexpected correction output for clip {cid}")
    return {"clip_id": cid, "plain": plain_text(segments),
            "chosen": " ".join(chosen), "final": " ".join(final),
            "log": log.getvalue()}


def read_progress(path, saved):
    """Only repair an interrupted last write. Never discard a malformed complete row."""
    done = {}
    if not path.exists():
        return done
    with path.open("r+b") as f:
        while line := f.readline():
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise
                f.truncate(f.tell() - len(line))
                print(f"Removed an incomplete last line from {path}")
                break
            cid = row["clip_id"]
            if cid not in saved or cid in done or not all(isinstance(row[k], str) for k in STAGES):
                raise ValueError(f"{path}: invalid or duplicate result for {cid}")
            if row["plain"] != plain_text(saved[cid]):
                raise ValueError(f"{path}: saved plain text differs for {cid}. Check the input files.")
            done[cid] = row
            if not line.endswith(b"\n"):
                f.seek(0, 2)
                f.write(b"\n")
                break
    return done


def run_correction(saved, selected, terms, use_lm, path, done):
    todo = [cid for cid in selected if cid not in done]
    print(f"{len(selected) - len(todo)} clips already saved, {len(todo)} to process", flush=True)
    if not todo:
        return

    from whisperx import asr

    pipeline = build_pipeline(asr, terms, use_lm)
    cached_metaphone = lru_cache(maxsize=None)(asr.phonetics.metaphone)
    times = []
    with patch.object(asr.phonetics, "metaphone", cached_metaphone), path.open("a", encoding="utf-8") as f:
        for i, cid in enumerate(todo, 1):
            start = time.perf_counter()
            row = correct_clip(pipeline, cid, saved[cid])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[cid] = row
            times.append(time.perf_counter() - start)
            print(f"  {i}/{len(todo)}  {cid}  {times[-1]:.2f} s", flush=True)

    # Estimate from this VM's actual speed, excluding the first clip's warm-up.
    steady = times[1:] or times
    seconds = sum(steady) / len(steady)
    print(f"Mean processing time: {seconds:.2f} s/clip")
    if len(done) < len(saved):
        remaining = len(saved) - len(done)
        print(f"Estimate for the remaining {remaining} clips of this model: {remaining * seconds / 60:.0f} min")


def index_names(terms):
    """Index only for scoring insertions. Leave the correction lexicon untouched."""
    index = defaultdict(set)
    max_words = 0
    for term in terms:
        parts = words_of(term)
        if parts:
            index["".join(parts)].add(" ".join(parts))
            max_words = max(max_words, len(parts))
    return index, max_words


def names_in(words, index, max_words):
    # Retrieve possible names cheaply, then use the same joined-word rule as score_eka.
    candidates = set()
    for i in range(len(words)):
        joined = ""
        for word in words[i:i + max_words]:
            joined += word
            candidates.update(index.get(joined, ()))
    return {name for name in candidates if has_name(name, words)}


def report(labels, results, terms):
    index, max_words = index_names(terms)
    errors = dict.fromkeys(STAGES, 0)
    insertions = dict.fromkeys(STAGES, 0)
    length = 0
    drugs = []
    for cid, row in results.items():
        c = labels[cid]
        reference = words_of(c.text)
        length += len(reference)
        texts = {stage: words_of(row[stage]) for stage in STAGES}
        # Count a distinct introduced name once per clip, including clips with no drug tags.
        allowed = names_in(reference, index, max_words) | names_in(texts["plain"], index, max_words)
        for stage, words in texts.items():
            errors[stage] += Levenshtein.distance(reference, words)
            if stage != "plain":
                insertions[stage] += len(names_in(words, index, max_words) - allowed)
        for name in c.drugs:
            drugs.append({
                "clip_id": cid, "speaker": c.speaker, "context": c.recording_context,
                "group": "one drug" if c.n_drugs == 1 else "several drugs",
                **{stage: has_name(name, words) for stage, words in texts.items()},
            })

    d = pd.DataFrame(drugs, columns=["clip_id", "speaker", "context", "group", *STAGES])
    rows = []

    def rates(label, group):
        values = [f"{group[s].mean():.1%}" if len(group) else "-" for s in STAGES]
        rows.append([label, len(group), *values])

    rates("All drugs", d)
    for context, part in d.groupby("context"):
        rates(f"Drugs in {context}", part)
    rates("Drugs in one-drug clips", d[d["group"] == "one drug"])
    multi = d[d["group"] == "several drugs"]
    rates("Drugs in multi-drug clips", multi)
    speakers = d.dropna(subset=["speaker"]).groupby("speaker")[STAGES].mean()
    rates("Mean recall per speaker", speakers)
    rates("Multi-drug clips with all names found", multi.groupby("clip_id")[STAGES].all())
    rows.append(["WER (reference words)", length,
                 *[f"{errors[s] / length:.1%}" if length else "-" for s in STAGES]])
    rows.append(["Wrong insertions (count across clips)", len(results), *[insertions[s] for s in STAGES]])
    print(pd.DataFrame(rows, columns=["Metric", "N", *STAGES]).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=EXPECTED_TOP1)
    parser.add_argument("--no-lm", action="store_true", help="apply phonetic correction without the LLM")
    parser.add_argument("--limit", type=int, help="score the first N saved clips, including resumed ones")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    mode = "nolm" if args.no_lm else "lm"
    path = RUNS / f"baseline_{args.model}_{mode}.jsonl"
    print(f"Baseline {args.model} ({mode}) -> {path}", flush=True)
    labels, saved = load_inputs(args.model)
    if args.limit is None:
        check_plain(args.model, labels, saved)
    elif args.limit > len(saved):
        parser.error(f"Requested {args.limit} clips, only {len(saved)} were saved")
    selected = list(saved)[:args.limit]
    terms = pd.read_csv("lexicon/drug_lexicon.csv", keep_default_na=False)["term"].tolist()
    done = read_progress(path, saved)
    run_correction(saved, selected, terms, not args.no_lm, path, done)
    print(f"\n{args.model} ({mode}): scoring {len(selected)}/{len(saved)} saved clips")
    report(labels, {cid: done[cid] for cid in selected}, terms)


if __name__ == "__main__":
    main()
