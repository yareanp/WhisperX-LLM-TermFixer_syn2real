"""Download the English part of Eka and split it into a tuning set and a test set.

    pip install "numpy<2" pandas huggingface_hub wordfreq pyarrow==23.0.0
    python prepare_eka.py

Writes (data/ is not in Git):
    data/eka/audio/<clip_id>.m4a
    data/eka/tuning.csv, data/eka/test.csv
    splits/eka_split.csv      <- commit this one: it keeps the split identical for everyone

If splits/eka_split.csv already exists, it is reused and never changed.
Only counts are printed for the test set, so its contents stay unseen.
"""
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from wordfreq import zipf_frequency

REPO = "ekacare/eka-medical-asr-evaluation-dataset"
LEXICON = Path("lexicon/drug_lexicon.csv")
OUT = Path("data/eka")
SPLIT_FILE = Path("splits/eka_split.csv")

TEST_SHARE = 0.30
SEED = 0
TRIES = 3000      # random splits to compare; the best balanced one is kept
COMMON = 3.0      # same cut-off as build_lexicon.py

# Eka's "drugs" tags also cover strengths, forms, company names, drug classes and some symptoms.
# These rules were written by looking at the tuning set only.
NOT_NAME = set("""
tablet tablets tab tabs capsule capsules cap caps injection injections syrup suspension cream drop
drops gel ointment solution lotion spray powder inhaler sachet vaccine lozenge lozenges infusion kit
soap shampoo transpules respules redicaps rotacaps mouth wash eye ear nasal oral topical liquid dry
dusting sterile sugar free flavour flavor elixir
mg mcg gm g ml iu gram grams milligram milligrams microgram micrograms unit units
per percent slash by bar weight volume w v
""".split())
COMPANY = re.compile(r"\b(limited|ltd|pvt|private|laborator(y|ies)|labs?|pharma\w*|healthcare|lifesciences?"
                     r"|lifecare|industries|biotech|remedies|zydus cadila)\b")
DRUG_CLASS = re.compile(
    r"\b(\w*inhibitors?|\w*antagonists?|\w*agonists?|\w*blockers?|\w*diuretics?|statins?|\w*steroids?|nsaids?"
    r"|ssris?|anti|anti(biotic|fungal|viral|histamin|coagulant|platelet|depressant|psychotic|epileptic|acid|diabet"
    r"|hypertens|arrhythm|cholinerg|allerg|thrombot|bacteri|estrogen)\w*|antacids?|benzodiazepines?|sedatives?"
    r"|\w*analgesics?|opioids?|laxatives?|\w*dilators?|supplements?|medicines?|medications?|drugs?|class|agents?"
    r"|therapy|treatment|relaxants?|\w*suppress\w*|stimulants?|moisturi[sz]ers?|sulfonylureas?|macrolides?"
    r"|cephalosporins?|\w*quinolones?|biguanides?|barbiturates?|triptans?|hormones?|thinners?|enzymes?|emulsion"
    r"|vitamins|multivitamins?|probiotics?|relievers?|relaxers?|inhalers?|chemotherapy|angiotensin|prostaglandins?"
    r"|\w+ type|teca)\b")
SYMPTOM = re.compile(r"\b(\w*(itis|osis|pathy|pathic|algia|aemia|emia|tism|uria)|simplex|polyp|milia)\b")


def entity_list(value):
    """medical_entities is text: [["azithromycin", "drugs", [[51, 63]]], ...]"""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def clean_drug(tag, kinds):
    """'Ecosprin Av 150 by 20 Capsule' -> 'ecosprin av'; 'Lupin Limited' and 'statins' -> ''

    kinds maps each lexicon term to brand, variant, generic or both.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", str(tag).lower().replace("'", ""))
             if w not in NOT_NAME and not re.fullmatch(r"\d+(mg|mcg|gm|g|ml|iu)?", w)]
    text = " ".join(words)
    if not words or COMPANY.search(str(tag).lower()):
        return ""
    if text in kinds and not DRUG_CLASS.fullmatch(text):
        return text
    starts_with_brand = kinds.get(words[0]) == "brand" and not DRUG_CLASS.fullmatch(words[0])
    if DRUG_CLASS.search(text) and not starts_with_brand:
        return ""

    def distinctive(w):
        return len(w) >= 4 and (zipf_frequency(w, "en") < COMMON or kinds.get(w) in ("generic", "both"))

    # The longest lexicon name at the start of the tag, or one distinctive word anywhere in it.
    for n in range(min(5, len(words)), 0, -1):
        name = " ".join(words[:n])
        if name in kinds and any(distinctive(w) for w in words[:n]):
            return name
    for w in words:
        if w in kinds and distinctive(w):
            return w
    # Not in the lexicon: keep short names that contain an uncommon word.
    if len(words) > 3 or SYMPTOM.search(text) or not any(distinctive(w) for w in words):
        return ""
    return text


def clip_drugs(tags, kinds):
    """All different drugs in a clip. 'zerodol' is dropped if 'zerodol sp' is there too."""
    names = list(dict.fromkeys(d for d in (clean_drug(t, kinds) for t in tags) if d))
    return [n for n in names if not any(n != m and f" {n} " in f" {m} " for m in names)]


def group_clips(df):
    """Clips that share a session, a speaker or identical audio get the same group number."""
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for col in ("session_id", "speaker", "md5_audio"):
        first = {}
        for i, v in enumerate(df[col]):
            if isinstance(v, str) and v.strip() and v.lower() not in ("none", "null", "nan"):
                parent[find(i)] = find(first.setdefault(v, i))
    return np.array([find(i) for i in range(len(df))])


def choose_split(df):
    """Whole groups go to test, about 30% of clips, balanced by drug count and recording type."""
    kinds = df["drug_group"] + " / " + df["recording_context"].fillna("unknown").astype(str)
    table = pd.crosstab(df["group"], kinds)
    counts, totals = table.to_numpy(), table.to_numpy().sum(axis=0)
    size = counts.sum(axis=1)
    rng = np.random.default_rng(SEED)
    best, best_error = None, np.inf
    for _ in range(TRIES):
        order = rng.permutation(len(table))
        running = np.cumsum(size[order])
        chosen = order[: np.searchsorted(running, TEST_SHARE * size.sum()) + 1]
        shares = counts[chosen].sum(axis=0) / totals
        error = np.average(np.abs(shares - TEST_SHARE), weights=np.sqrt(totals))
        if error < best_error:
            best, best_error = chosen, error
    in_test = df["group"].isin(table.index[best])
    return np.where(in_test, "test", "tuning")


def main():
    lexicon = pd.read_csv(LEXICON, keep_default_na=False)
    all_terms = set(lexicon["term"])
    kinds = dict(zip(lexicon["term"], lexicon["kind"]))

    print("Downloading Eka (about 280 MB the first time)...")
    folder = Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=["en/*.parquet"]))
    shards = sorted(folder.glob("en/*.parquet"))
    if not shards:
        raise SystemExit("No English parquet files were found. Has the dataset layout changed?")
    df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    downloaded = len(df)
    df = df.drop_duplicates(["md5_audio", "md5_text"]).reset_index(drop=True)
    df["clip_id"] = df["md5_audio"].str[:12] + "_" + df["md5_text"].str[:4]
    if df["clip_id"].duplicated().any():
        raise SystemExit("Two clips got the same clip_id. Stop and check the data.")
    print(f"{downloaded} clips downloaded, {downloaded - len(df)} exact duplicates removed")

    entities = df["medical_entities"].map(entity_list)
    df["drugs_raw"] = entities.map(lambda es: [e[0] for e in es if e[1] == "drugs"])
    df["drugs"] = df["drugs_raw"].map(lambda tags: clip_drugs(tags, kinds))
    df["n_drugs"] = df["drugs"].map(len)
    df["drug_group"] = df["n_drugs"].map(lambda n: "none" if n == 0 else "single" if n == 1 else "multi")
    df["group"] = group_clips(df)

    if SPLIT_FILE.exists():
        saved = pd.read_csv(SPLIT_FILE).set_index("clip_id")["split"]
        df["split"] = df["clip_id"].map(saved)
        if df["split"].isna().any() or len(saved) != len(df):
            raise SystemExit(f"{SPLIT_FILE} does not match the downloaded data. Stop and check.")
        print(f"Using the existing split in {SPLIT_FILE}")
    else:
        df["split"] = choose_split(df)
        SPLIT_FILE.parent.mkdir(exist_ok=True)
        df[["clip_id", "split"]].sort_values("clip_id").to_csv(SPLIT_FILE, index=False, lineterminator="\n")
        print(f"New split saved to {SPLIT_FILE}")
    if df.groupby("group")["split"].nunique().max() > 1:
        raise SystemExit("A session or speaker is in both sets. Stop and check.")

    audio_dir = OUT / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for clip_id, audio in zip(df["clip_id"], df["audio"]):
        path = audio_dir / f"{clip_id}.m4a"
        if not path.exists():
            path.write_bytes(audio)

    table = df[["clip_id", "split", "session_id", "speaker", "group", "duration", "recording_context",
                "type_concept", "text", "n_drugs", "drug_group"]].copy()
    table["drugs"] = df["drugs"].map(json.dumps)
    table["drugs_in_lexicon"] = df["drugs"].map(lambda ds: json.dumps([d in all_terms for d in ds]))
    table["drugs_raw"] = df["drugs_raw"].map(json.dumps)
    for name in ("tuning", "test"):
        table[table["split"] == name].to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")

    print("\nClips per set, by number of different drugs:")
    print(pd.crosstab(df["split"], df["drug_group"], margins=True).to_string())
    print("\nClips per set, by recording type:")
    print(pd.crosstab(df["split"], df["recording_context"].fillna("unknown")).to_string())
    print("\nSpeakers per set and clips of the five biggest speakers:")
    for name, part in df.groupby("split"):
        print(f"  {name}: {part['speaker'].nunique()} speakers,", part["speaker"].value_counts().head(5).tolist())
    print("\nHours per set:", (df.groupby("split")["duration"].sum() / 3600).round(2).to_dict())
    print("Largest group of linked clips:", f"{df['group'].value_counts(normalize=True).iloc[0]:.0%} of all clips")

    tuning = df[df["split"] == "tuning"]
    named = pd.Series([d for ds in tuning["drugs"] for d in ds], dtype=object)
    if len(named):
        print(f"\nTuning set only: {len(named)} drug mentions, {named.nunique()} different drugs,",
              f"{named.isin(all_terms).mean():.0%} of mentions are in the lexicon")
        dropped = [t for tags in tuning["drugs_raw"] for t in tags if not clean_drug(t, kinds)]
        print("Most common tags left out as 'not a name':",
              pd.Series(dropped, dtype=object).str.lower().value_counts().head(15).to_dict())


if __name__ == "__main__":
    main()
