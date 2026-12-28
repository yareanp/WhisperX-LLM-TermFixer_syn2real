"""Run Whisper on the Eka tuning set and save all 10 transcripts of every clip.

    python transcribe_eka.py --model small
    python transcribe_eka.py --model large-v3 --limit 30     # quick check with a time estimate

Uses the authors' own pipeline (whisperx/asr.py, unchanged) with their settings, but without a
lexicon or LLM, so the output is exactly what their first step has to choose from.
Writes one line per clip to runs/whisper_tuning_<model>.jsonl. Run it again to continue.
"""
import argparse
import contextlib
import io
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pandas as pd
import torch

import whisperx

HYPOTHESES = 10
MAX_ERRORS = 20


def finished_clips(path):
    """IDs already saved. A half-written last line (after a crash) is removed."""
    if not path.exists():
        return set()
    good, ids = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            ids.add(json.loads(line)["clip_id"])
            good.append(line)
        except (json.JSONDecodeError, KeyError):
            pass
    path.write_text("".join(line + "\n" for line in good), encoding="utf-8")
    return ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=None, help="only the first N clips")
    args = p.parse_args()

    clips = pd.read_csv("data/eka/tuning.csv")
    if set(clips["split"]) != {"tuning"}:
        raise SystemExit("tuning.csv contains clips from another set. Stop and check.")
    # Mixed order, so that a small sample gives a fair time estimate.
    clips = clips.sample(frac=1, random_state=0)
    total = len(clips)
    if args.limit:
        clips = clips.head(args.limit)

    out = Path("runs") / f"whisper_tuning_{args.model}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = finished_clips(out)
    todo = [c for c in clips["clip_id"] if c not in done]
    print(f"{args.model}: {len(done)} clips already done, {len(todo)} to do", flush=True)
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = whisperx.load_model(
        args.model, device, compute_type="float16" if device == "cuda" else "int8", language="en",
        num_hypotheses=HYPOTHESES, asr_options={"beam_size": 10},
        vad_options={"vad_onset": 0.15, "vad_offset": 0.20})

    # The pipeline returns only one transcript, so keep a copy of all of them as they are generated.
    captured = []
    generate = pipe.model.generate_segment_batched

    def generate_and_keep(*a, **k):
        texts, scores = generate(*a, **k)
        captured.extend(zip(texts, scores))
        return texts, scores

    pipe.model.generate_segment_batched = generate_and_keep

    errors, times = 0, []
    with out.open("a", encoding="utf-8") as f:
        for i, clip_id in enumerate(todo, 1):
            start = time.time()
            captured.clear()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    result = pipe.transcribe(f"data/eka/audio/{clip_id}.m4a", language="en", batch_size=8)
                if len(captured) != len(result["segments"]):
                    raise RuntimeError("number of segments does not match")
            except Exception as e:
                errors += 1
                print(f"  failed on {clip_id}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                if errors >= MAX_ERRORS:
                    raise SystemExit("Too many failures. Stopping.")
                continue
            segments = [{"start": s["start"], "end": s["end"], "texts": [t.strip() for t in texts],
                         "scores": [round(float(x), 5) for x in scores]}
                        for s, (texts, scores) in zip(result["segments"], captured)]
            f.write(json.dumps({"clip_id": clip_id, "segments": segments}, ensure_ascii=False) + "\n")
            f.flush()
            times.append(time.time() - start)
            if i % 200 == 0:
                left = (len(todo) - i) * sum(times) / len(times) / 60
                print(f"  {i}/{len(todo)} clips, about {left:.0f} min left", flush=True)

    # The first clip is slower because the GPU is warming up.
    steady = times[1:] or times
    if steady:
        each = sum(steady) / len(steady)
        print(f"{args.model}: {each:.2f} s per clip", flush=True)
        if args.limit:
            print(f"ESTIMATE {args.model}: {each * (total - args.limit) / 60:.0f} min for the other "
                  f"{total - args.limit} clips", flush=True)
    print(f"{args.model}: finished, {errors} clips failed", flush=True)


if __name__ == "__main__":
    main()
