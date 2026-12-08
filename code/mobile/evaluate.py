"""Score exported Java models against the frozen v8 and strict reader-review archives.

python evaluate.py <local workspace root> <model directory> <private replay directory>
The replay directory contains private text and must stay outside version control.
"""

import argparse
import json
import struct
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from train import HERE, account_index, choose, digest, read, utf, video_groups

MODES = ["body", "combined", "profile"]


def review_rows(retro, archive):
    names = {}
    for p in retro.glob("**/raw/*.body"):
        try:
            obj = json.loads(p.read_bytes())
        except (UnicodeError, ValueError):
            continue
        pending = list((obj.get("data") or {}).get("replies") or [])
        while pending:
            r = pending.pop()
            pending.extend(r.get("replies") or [])
            m = r["member"]
            names[str(r["rpid"])] = (
                str(m["mid"]),
                m["uname"],
                m["level_info"]["current_level"],
                m["vip"]["vipType"],
            )
    frame = [r for r in archive if r["dataset"] == "paper" and not r["overlap"]]
    judged = [r for r in frame if r["label"]]
    assert len(frame) == 1215
    assert len(judged) == 228 and len({r["bvid"] for r in judged}) == 88
    for r in frame:
        uid, nick, level, vip = names[r["rpid"]]
        assert uid == r["uid"]
        if r["label"]:
            assert abs(float(r["weight"]) - int(r["N"]) / int(r["n"])) < 1e-12
        r.update(username=nick, profile=(level, vip))
    return frame, judged


def metrics(y, pred, w):
    tp, fp, fn, tn = pred & y, pred & ~y, ~pred & y, ~pred & ~y
    return {
        "accuracy": float(np.mean(y == pred)),
        "weighted_accuracy": float(w[y == pred].sum() / w.sum()),
        "recall": float(w[tp].sum() / w[y].sum()),
        "fpr": float(w[fp].sum() / w[~y].sum()),
        "precision": float(w[tp].sum() / w[pred].sum()) if pred.any() else None,
        "tp": int(tp.sum()),
        "fp": int(fp.sum()),
        "fn": int(fn.sum()),
        "tn": int(tn.sum()),
    }


def replay(folder, model, name, rows, j):
    path = folder / f"{name}-{MODES[j]}.dat"
    with path.open("wb") as f:
        f.write(struct.pack(">i", len(rows)))
        for r in rows:
            levels = r["profile"] if j == 2 else (-1, -1)
            f.write(utf(r["text"]) + utf(r["username"] if j else "") + struct.pack(">ii", *levels))
    output = subprocess.check_output(["java", "-cp", folder, "mobile.Replay", model, path, "1"])
    flags = output.splitlines()[-1]
    assert len(flags) == len(rows)
    path.with_suffix(".flags").write_bytes(flags)
    return np.frombuffer(flags, np.uint8) - ord("0")


def replay_groups(folder, model, name, rows, groups, profile):
    by_author = defaultdict(list)
    for i, key in enumerate(groups):
        by_author[key].append(i)
    path = folder / f"{name}-groups-{int(profile)}.dat"
    order = []
    with path.open("wb") as f:
        f.write(struct.pack(">i", len(by_author)))
        for indices in by_author.values():
            r = rows[indices[0]]
            level, vip = r["profile"] if profile else (-1, -1)
            f.write(utf(r["username"]) + struct.pack(">iii", level, vip, len(indices)))
            for i in indices:
                order.append(i)
                f.write(utf(rows[i]["text"]))
    flags = subprocess.check_output(["java", "-cp", folder, "mobile.GroupReplay", model, path])
    assert len(flags) == len(rows)
    path.with_suffix(".flags").write_bytes(flags)
    return (np.frombuffer(flags, np.uint8) - ord("0"))[np.argsort(order)]


def evaluate(root, models, private):
    private.mkdir(exist_ok=True, parents=True)
    model = models / "mobile.bin"
    freeze = json.loads((models / "selection.json").read_text("utf-8"))
    assert digest(model) == freeze["model"]["sha256"]
    assert digest(HERE / "Features.java") == freeze["source_sha256"]["Features.java"]
    data = root / "fasttext-classifier/data-text-specialist-20261114-v8/processed"
    old = root / "out/ablation-E-20261127"
    audit = json.loads((old / "frozen.json").read_text("utf-8-sig"))
    exports = [root / f for f in audit["source_sha256"] if f.endswith("all_scored.jsonl")]
    assert sorted(digest(f) for f in exports) == freeze["exports"]
    profiles = account_index(exports)
    for file, sha in audit["v8_split_files"].items():
        assert digest(data / file) == sha
    assert (
        digest(old / "predictions.csv") == "8f5a61e53d84bdfc58c82769ea1545ae34620fb1f0e160d9ddefc6fb305e6e37"
    )
    validation = read(data / "validation.csv")
    test = read(data / "test.csv")
    train_ids = {r["uid"] for r in read(data / "train.csv")}
    val_ids = {r["uid"] for r in validation}
    assert not (train_ids | val_ids) & {r["uid"] for r in test}
    archive = read(old / "predictions.csv")
    frame, blind = review_rows(root / "out/confirmation-retrospective-20261123", archive)
    assert not (train_ids | val_ids) & {r["uid"] for r in frame}
    for r in validation + test:
        r["profile"] = profiles.get(r["uid"], (-1, -1))
    base_val = read(old / "validation-scores.csv")
    assert [r["label"] for r in base_val] == [r["label"] for r in validation]
    threshold = choose(
        np.array([float(r["A"]) for r in base_val]),
        np.array([int(r["label"]) for r in validation]),
        np.ones(len(validation), bool),
        1,
    )
    aux = [r for r in archive if r["dataset"] == "auxiliary"]
    assert len(aux) == len(test) == 2381
    for a, r in zip(aux, test):
        assert all(a[k] == r[k] for k in ("uid", "text", "label"))
        r.update(A_score=a["A_score"], A_1pct=a["A_1pct"])
    subprocess.run(
        ["javac", "--release", "8", "-encoding", "UTF-8", "-d", private, *sorted(HERE.glob("*.java"))],
        check=True,
    )
    result = {"model": freeze["model"], "v8_validation_best": threshold}
    lineage = data.parent / "sample-lineage.jsonl"
    assert digest(lineage) == freeze["lineage_sha256"]
    for name, rows in [("validation", validation), ("test", test), ("blind", blind)]:
        y = np.array([r["label"] == "1" for r in rows])
        w = np.array([float(r.get("weight", 1)) for r in rows])
        result[name] = table = {}
        if name != "validation":
            table["v8_release"] = metrics(y, np.array([r["A_1pct"] == "1" for r in rows]), w)
            table["v8_best"] = metrics(
                y, np.array([float(r["A_score"]) >= threshold["threshold"] for r in rows]), w
            )
        for j, mode in enumerate(MODES):
            flags = replay(private, model, name, rows, j)
            table[mode] = {
                "fallbacks": int(np.sum(flags // 8 != j)),
                "ineligible": int(np.sum(flags & 4 == 0)),
            }
            for bit, setting in [(1, "best"), (2, "strict")]:
                m = metrics(y, flags & bit != 0, w)
                table[mode][setting] = m
                if name == "validation":
                    expected = freeze[mode]["selected"][setting]
                    assert all(m[k] == expected[k] for k in ("tp", "fp", "tn", "fn")), (mode, m, expected)
        groups = (
            [(r["uid"], r["bvid"], r["username"]) for r in rows]
            if name == "blind"
            else video_groups(lineage, rows, {name})
        )
        for j, mode in enumerate(("group", "group_profile"), start=3):
            flags = replay_groups(private, model, name, rows, groups, j == 4)
            active = flags // 8 == j
            table[mode] = {"context_rows": int((flags // 8 >= 3).sum())}
            for bit, setting in [(1, "best"), (2, "strict")]:
                pred = flags & bit != 0
                table[mode][setting] = metrics(y, pred, w)
                if name == "validation":
                    expected = freeze[mode]["selected"][setting]
                    m = metrics(y[active], pred[active], w[active])
                    assert all(m[k] == expected[k] for k in ("tp", "fp", "tn", "fn")), (mode, m, expected)
            print(name, mode, table[mode])
    # Use all available same-video context, without consulting any peer's label.
    groups = [(r["uid"], r["bvid"], r["username"]) for r in frame]
    keep = np.array([bool(r["label"]) for r in frame])
    y = np.array([r["label"] == "1" for r in blind])
    w = np.array([float(r["weight"]) for r in blind])
    result["blind_full_context"] = {}
    for j, mode in enumerate(("group", "group_profile")):
        flags = replay_groups(private, model, "frame", frame, groups, j)[keep]
        table = {
            "context_rows": int((flags // 8 >= 3).sum()),
            "best": metrics(y, flags & 1 != 0, w),
            "strict": metrics(y, flags & 2 != 0, w),
        }
        result["blind_full_context"][mode] = table
        print("blind_full_context", mode, table)
    (private / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("private", type=Path)
    a = p.parse_args()
    evaluate(a.root.resolve(), a.models.resolve(), a.private.resolve())
