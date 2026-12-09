"""Replay the frozen refinement on two archived reviews held out of mobile model development.

python confirm.py <local workspace root> <private replay directory>
The private directory contains raw replay inputs. Never publish its contents wholesale.
"""

import argparse
import hashlib
import json
import re
import struct
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate import metrics
from train import HERE, digest, read, utf

MODEL = HERE.parents[1] / "models/mobile-sparse/mobile.bin"
SOURCES = {
    "mobile.bin": "8f29b219416eb741f8678bd0e21ff22be5fc7dd6d41d74ec30f32bccd5594b2d",
    "MobileClassifier.java": "d966ac254dcf15fa11083e23b0d08f0bdc2a3806ffc2b2daa987d953c4e5ef47",
    "Features.java": "f374552818be1540e59f3462ac19be6f13cb3c81169027d3cef3ed9371d9d74a",
    "frozen-comments.json": "438852e316dfffa96aad8514bf23628a0d40092adcfe82dee80a70f2bcd5ea5e",
    "438条盲评对照与推广线索.csv": "8047ac5f60e89eaf293aa49e61a66a54d1fb74b1f9c71020d77b9c76e581cfbc",
    "frame.json": "9c2c01a3b2b1a54ffdfa077266c4c54f83bbcf6844d7122d4a05ee2459952dfd",
    "key-B.json": "db4ab8aab1841c0180bb30300202ea2bf924c9e316f01ba89008fa6a01506ca4",
    "最终标签-120.json": "e9e0f96aec158897324ce0d4d24b5450e4673249bd8786dc4eb8c09fd0bdc468",
}


def checked(path):
    if digest(path) != SOURCES[path.name]:
        raise ValueError(f"Frozen input changed: {path.name}")
    if path.suffix == ".json":
        return json.loads(path.read_text("utf-8-sig"))
    if path.suffix == ".csv":
        return read(path)


def primary(folder):
    labels = {r["编号"]: r for r in checked(folder / "438条盲评对照与推广线索.csv")}
    rows = checked(folder / "private/frozen-comments.json")
    assert len(rows) == len(labels) == 438
    for r in rows:
        ref = labels[r["blind_id"]]
        assert ref["正文"].replace("\r\n", "\n") == r["text"].replace("\r\n", "\n")
        assert ref["视频BV"] == r["bvid"]
        a = r["account"]
        r.update(
            uid=str(r["mid"]),
            username=a["uname"],
            profile=(a["level"], a["vip"]),
            gold={"真人": 0, "AI": 1, "无法判断": None}[ref["你的判断"]],
            arm="primary",
        )
    return rows


def secondary(folder):
    rows = checked(folder / "frame.json")
    key = checked(folder / "key-B.json")
    decision = checked(next((folder / "returns/accepted").rglob("最终标签-120.json")))
    labels = {key[k]: v["style"] for k, v in decision["labels_by_b_code"].items()}
    assert len(labels) == 120 and len(rows) == 621
    raw = {}
    pages = hashlib.sha256()
    for path in sorted((folder / "raw").glob("*.json")):
        if path.name.endswith(".meta.json"):
            continue
        pages.update(path.read_bytes())
        payload = json.loads(path.read_bytes()).get("data")
        pending = list(payload.get("replies") or []) if isinstance(payload, dict) else []
        while pending:
            r = pending.pop()
            pending.extend(r.get("replies") or [])
            raw[str(r["rpid"])] = r
    assert pages.hexdigest() == "dfae5e05b662e797d2e33ddb3d62f817082b3c3294b3affa7d75187c87e245de"
    assert set(labels) <= {r["rpid"] for r in rows}
    for r in rows:
        src = raw[r["rpid"]]
        m = src["member"]
        assert r["text"] == src["content"]["message"] and str(m["mid"]) == r["uid"]
        r.update(
            username=m["uname"],
            profile=(m["level_info"]["current_level"], m["vip"]["vipType"]),
            gold={"真人风格": 0, "AI风格": 1, "不确定": None, None: None}[labels.get(r["rpid"])],
        )
    return rows


def masked(text):
    s = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"@[^\s@:,。!?\[\]【】]+", "@", s).split())


def isolation(root, frames):
    data = root / "fasttext-classifier/data-text-specialist-20261114-v8"
    with (data / "sample-lineage.jsonl").open(encoding="utf-8-sig") as f:
        dev = [r for r in map(json.loads, f) if r["split"] in ("train", "validation", "test")]
    paper = read(root / "out/ablation-E-20261127/predictions.csv")
    dev += [r for r in paper if r["dataset"] == "paper" and not r["overlap"]]
    result = {}
    for name, rows in frames.items():
        seen = {masked(r["text"]) for r in dev}
        videos = {v for r in dev for v in (r["bvids"] if "bvids" in r else [r["bvid"]])}
        counts = {k: len({r[k] for r in rows} & {r[k] for r in dev}) for k in ("uid", "text")}
        counts["bvid"] = len(videos & {r["bvid"] for r in rows})
        if any(counts.values()):
            raise ValueError(f"{name} overlaps development data: {counts}")
        for r in rows:
            r["collision"] = masked(r["text"]) in seen
        counts["masked_rows"] = sum(r["collision"] for r in rows)
        result[name] = counts
        dev.extend(rows)
    return result


def run_java(private, path, group, refined):
    cmd = [
        "java",
        "-Dmobile.refined=" + str(refined).lower(),
        "-cp",
        private,
        "mobile.GroupReplay" if group else "mobile.Replay",
        MODEL,
        path,
        "1",
    ]
    flags = subprocess.check_output(cmd).splitlines()[-1]
    path.with_suffix(".new" if refined else ".old").write_bytes(flags)
    return np.frombuffer(flags, np.uint8) - ord("0")


def score(private, name, rows, group):
    keys = defaultdict(list)
    for i, r in enumerate(rows):
        keys[r["uid"], r["bvid"], r["username"]].append(i)
    order = []
    path = private / f"{name}-{'group' if group else 'single'}.dat"
    with path.open("wb") as f:
        if group:
            f.write(struct.pack(">i", len(keys)))
            for indices in keys.values():
                r = rows[indices[0]]
                assert all(rows[i]["profile"] == r["profile"] for i in indices)
                f.write(utf(r["username"]) + struct.pack(">iii", *r["profile"], len(indices)))
                for i in indices:
                    order.append(i)
                    f.write(utf(rows[i]["text"]))
        else:
            f.write(struct.pack(">i", len(rows)))
            for i, r in enumerate(rows):
                order.append(i)
                f.write(utf(r["text"]) + utf(r["username"]) + struct.pack(">ii", *r["profile"]))
    prior, new = (run_java(private, path, group, flag) for flag in (False, True))
    assert len(new) == len(prior) == len(rows) and np.all((prior ^ new) <= 1)
    for i, old, cur in zip(order, prior, new, strict=True):
        rows[i]["old"] = int(old & 1)
        rows[i]["new"] = int(cur & 1)
        rows[i]["eligible"] = bool(cur & 4)
        rows[i]["context"] = bool(cur >= 24)


def compare(rows):
    y = np.array([r["gold"] for r in rows], dtype=bool)
    result = {
        "n": len(rows),
        "positive": int(y.sum()),
        "videos": len({r["bvid"] for r in rows}),
        "authors": len({r["uid"] for r in rows}),
        "context": sum(r["context"] for r in rows),
        "pass_through": sum(not r["eligible"] for r in rows),
    }
    for k in ("old", "new"):
        result[k] = metrics(y, np.array([r[k] for r in rows], dtype=bool), np.ones(len(rows)))
    result["fixed"] = sum(r["old"] != r["gold"] == r["new"] for r in rows)
    result["regressed"] = sum(r["old"] == r["gold"] != r["new"] for r in rows)
    return result


def main(root, private, audit_only=False):
    if not __debug__:
        raise RuntimeError("Do not disable audit assertions")
    private.mkdir(parents=True, exist_ok=True)
    for f in (MODEL, HERE / "MobileClassifier.java", HERE / "Features.java"):
        checked(f)
    frames = {
        "user438": primary(root / "out/new-video-blind-20261121"),
        "dual120": secondary(root / "out/prospective-style-private-20261122"),
    }
    audit = isolation(root, frames)
    print("Isolation", audit, flush=True)
    if audit_only:
        return
    subprocess.run(
        ["javac", "--release", "8", "-encoding", "UTF-8", "-d", private, *sorted(HERE.glob("*.java"))],
        check=True,
    )
    report = {"hashes": SOURCES, "overlap": audit}
    for name, rows in frames.items():
        for group in (False, True):
            score(private, name, rows, group)
            for arm in sorted({r["arm"] for r in rows}):
                labeled = [r for r in rows if r["arm"] == arm and r["gold"] is not None]
                key = arm + ("_group" if group else "_single")
                report[key] = compare(labeled)
                print(key, report[key], flush=True)
                if any(r["collision"] for r in labeled):
                    report[key + "_no_collision"] = compare([r for r in labeled if not r["collision"]])
        (private / (name + "-local.json")).write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    (private / "confirmation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    main(args.root.resolve(), args.private.resolve(), args.audit_only)
