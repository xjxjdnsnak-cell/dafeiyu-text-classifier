"""Apply a disagreement-only review without changing scoring or original labels.

python adjudicate.py <private replay directory> <private review sheet CSV> <returned CSV>
The sheet must preserve the original row IDs and comment permalinks. Publish only aggregates.
This selective review cannot measure errors hidden among agreements.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate import metrics
from mixed import load
from train import read

LABELS = {"真人": 0, "AI": 1, "不确定": None, "": None}
POLICIES = {
    "raw": "original labels",
    "known": "omit undecided, retaining all unaudited agreements",
    "retain": "keep original labels on undecided rows",
}


def join(group, sheet, decisions):
    by_code = {r["编号"]: r for r in decisions}
    if len(by_code) != len(decisions) or len(sheet) != len(decisions):
        raise ValueError("Duplicate or missing response")
    remaining = {
        f"https://www.bilibili.com/video/{r['bvid']}/#reply{r['rpid']}": i
        for i, r in enumerate(group)
        if r["gold"] != r["new"]
    }
    if len(remaining) != sum(r["gold"] != r["new"] for r in group):
        raise ValueError("Duplicate disagreement permalink")
    revised = [r["gold"] for r in group]
    counts = Counter()
    for row in sheet:
        item = by_code.pop(row["编号"], None)
        idx = remaining.pop(row["原评论"], None)
        if idx is None or item is None:
            raise ValueError("Unknown, duplicate or non-disagreement entry")
        kind = "误拦" if group[idx]["gold"] == 0 else "漏判"
        if not (
            row["类别"] == item["原分类"] == kind
            and row["原标签依据"] == item["原标签依据"]
        ):
            raise ValueError("Inconsistent review metadata")
        decision = item["我的判断"]
        if decision not in LABELS:
            raise ValueError("Invalid review label")
        revised[idx] = LABELS[decision]
        if revised[idx] is None:
            counts["不确定" if decision else "未填写"] += 1
        else:
            counts[
                "原标签改判" if revised[idx] != group[idx]["gold"] else "确认" + kind
            ] += 1
    if remaining or by_code:
        raise ValueError("Incomplete disagreement review")
    return revised, counts


def aggregate(group, single, sheet, responses, metadata):
    if len(group) != len(single) or any(
        (a["rpid"], a["gold"]) != (b["rpid"], b["gold"])
        for a, b in zip(group, single, strict=True)
    ):
        raise ValueError("Misaligned predictions")
    revised, counts = join(group, sheet, responses)
    result = {
        "description": "Only group disagreements were reviewed. No independent accuracy estimate.",
        "assumptions": POLICIES,
        "review_counts": dict(counts),
        "unverified_agreements": len(group) - len(sheet),
        "selection_sha256": metadata["group"]["all"]["selection_sha256"],
        "model_sha256": metadata["model_sha256"],
        "classifier_sha256": metadata["classifier_sha256"],
    }
    known = np.array([v is not None for v in revised])
    original = np.array([r["gold"] for r in group], bool)
    retained = np.where(known, np.array(revised, bool), original)
    for name, rows, key in (
        ("group", group, "new"),
        ("single", single, "new"),
        ("prior_group", group, "old"),
    ):
        pred = np.array([r[key] for r in rows], bool)
        result[name] = {}
        for policy, labels in (
            ("raw", original),
            ("retain", retained),
            ("known", retained),
        ):
            mask = known if policy == "known" else np.ones(len(group), bool)
            n = int(mask.sum())
            result[name][policy] = {
                "n": n,
                **metrics(labels[mask], pred[mask], np.ones(n)),
            }
    for name in ("group", "single"):
        expected = metadata[name]["all"]["new"]
        if any(expected[k] != result[name]["raw"][k] for k in ("tp", "fp", "tn", "fn")):
            raise ValueError("Baseline confusion matrix changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("private", type=Path)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("responses", type=Path)
    args = parser.parse_args()
    report = aggregate(
        load(args.private / "all-mixed-private.json"),
        load(args.private / "single-mixed-private.json"),
        read(args.sheet),
        read(args.responses),
        load(args.private / "mixed.json"),
    )
    (args.private / "adjudication.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
