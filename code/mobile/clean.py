"""Replay private mixed cohorts after audited sample exclusions.

python clean.py ROOT PRIVATE ORIGINAL_SHEET RESPONSES EXCLUSIONS OUT
Run confirm.py and mixed.py first. EXCLUSIONS is a private CSV keyed by rpid
with a UTF-8 comment sha256 and one mutually exclusive reason per row.
Only filtered.json is safe to publish. No training or threshold changes.
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from adjudicate import POLICIES, join
from confirm import score
from evaluate import metrics
from mixed import load, prepare
from train import HERE, read

REASONS = {
    "assistant": "Video assistant answer, generated summary or delivery receipt (not requests)",
    "ad_review": "Ad flagged in the private review",
    "ad_duplicate": "Duplicate of a reviewed ad",
    "ad_referral": "Referral code, signup reward or affiliate link",
    "ad_offer": "Sales, shared subscriptions or contact solicitation",
    "ad_promo": "Product, service or resource promotion and traffic solicitation",
    "ad_handle": "Direct commercial solicitation in the displayed name",
}


def selection(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def validate(rows, exclusions):
    index = {r["rpid"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate sample")
    excluded = {}
    for entry in exclusions:
        key = entry["rpid"]
        if key in excluded or key not in index or entry["reason"] not in REASONS:
            raise ValueError("Invalid or duplicate exclusion")
        if hashlib.sha256(index[key]["text"].encode()).hexdigest() != entry["sha256"]:
            raise ValueError("Exclusion content mismatch")
        excluded[key] = entry["reason"]
    return excluded


def replay(frames, source, excluded, folder, group, prefix="filtered-"):
    # Keep non-evaluation peers for context. Remove exclusions before aggregation.
    target = {r["rpid"] for r in source} - excluded
    found = {}
    for name, rows in frames.items():
        keys = {
            (r["uid"], r["bvid"], r["username"]) for r in rows if r["rpid"] in target
        }
        selected = [
            r.copy()
            for r in rows
            if r["rpid"] not in excluded
            and (r["uid"], r["bvid"], r["username"]) in keys
        ]
        if not selected:
            continue
        score(folder, prefix + name, selected, group)
        for r in selected:
            if r["rpid"] in target:
                if r["rpid"] in found:
                    raise ValueError("Duplicate prediction")
                found[r["rpid"]] = r
    if found.keys() != target:
        raise ValueError("Missing evaluation row")
    output = []
    for r in source:
        if r["rpid"] in excluded:
            continue
        prediction = found[r["rpid"]]
        if (
            any(
                r[k] != prediction[k]
                for k in ("uid", "username", "bvid", "text", "source_name")
            )
            or list(prediction["profile"]) != r["profile"]
        ):
            raise ValueError("Stale prediction inputs")
        output.append({**prediction, "gold": r["gold"], "reviewed": r["reviewed"]})
    return output


def summarize(rows):
    result = {}
    for policy in POLICIES:
        subset = [r for r in rows if policy != "known" or r["reviewed"] is not None]
        gold = np.array(
            [
                r["gold"] if policy == "raw" or r["reviewed"] is None else r["reviewed"]
                for r in subset
            ],
            bool,
        )
        pred = np.array([r["new"] for r in subset], bool)
        result[policy] = {"n": len(subset), **metrics(gold, pred, np.ones(len(subset)))}
    return result


def main(args):
    if not __debug__:
        raise RuntimeError("Do not disable audit assertions")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.private / "all-mixed-private.json")
    meta = load(args.private / "mixed.json")
    if selection(r["rpid"] for r in rows) != meta["group"]["all"]["selection_sha256"]:
        raise ValueError("Source changed")
    revised, _ = join(rows, read(args.sheet), read(args.responses))
    for r, label in zip(rows, revised, strict=True):
        r["reviewed"] = label
    excluded = validate(rows, read(args.exclusions))
    frames, counts = prepare(args.root.resolve(), args.private)
    if counts != meta["source_counts"]:
        raise ValueError("Context frame changed")
    subprocess.run(
        [
            "javac",
            "--release",
            "8",
            "-encoding",
            "UTF-8",
            "-d",
            args.out,
            *sorted(HERE.glob("*.java")),
        ],
        check=True,
    )
    original = {r["rpid"]: r for r in rows}
    group = replay(frames, rows, set(excluded), args.out, True)
    single = replay(frames, rows, set(excluded), args.out, False)
    alternative = replay(
        frames,
        rows,
        {k for k, v in excluded.items() if v != "ad_handle"},
        args.out,
        True,
        prefix="sensitivity-",
    )
    result = {
        "description": "Filtered retrospective cohort. Only original group disagreements were reviewed. Not independent.",
        "source_selection_sha256": selection(original),
        "selection_sha256": selection(r["rpid"] for r in group),
        "model_sha256": meta["model_sha256"],
        "classifier_sha256": meta["classifier_sha256"],
        "assumptions": POLICIES,
        "reasons": REASONS,
        "excluded": dict(Counter(excluded.values())),
        "excluded_original_disagreements": sum(
            r["new"] != r["gold"] for r in rows if r["rpid"] in excluded
        ),
        "remaining_original_negatives": sum(not r["gold"] for r in group),
        "remaining_original_positives": sum(r["gold"] for r in group),
        "changed_group_predictions": sum(
            original[r["rpid"]]["new"] != r["new"] for r in group
        ),
        "group": summarize(group),
        "single": summarize(single),
        "group_keep_ad_handles": summarize(alternative),
    }
    for name, data in (("group", group), ("single", single)):
        (args.out / (name + "-private.json")).write_text(
            json.dumps(data, ensure_ascii=False), "utf8"
        )
    (args.out / "filtered.json").write_bytes(
        (json.dumps(result, indent=2) + "\n").encode()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "private", "sheet", "responses", "exclusions", "out"):
        parser.add_argument(field, type=Path)
    main(parser.parse_args())
