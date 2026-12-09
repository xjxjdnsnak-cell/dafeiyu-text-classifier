"""Construct AI vs pre-cutoff cohorts; never use dates, source, or labels as model inputs.

python mixed.py <local workspace root> <private replay directory>
Run confirm.py first. Private replay data includes user content. Publish only aggregates.
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from confirm import MODEL, checked, compare, masked, score
from train import HERE, digest, read

CUTOFF = 1790784000
SEED = "pre-fish-mobile-20261208-01"


def load(path):
    return json.loads(path.read_text("utf-8-sig"))


def lines(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def order(r):
    return hashlib.sha256((SEED + ":" + r["rpid"]).encode()).hexdigest()


def prior(root, private):
    data = root / "fasttext-classifier/data-text-specialist-20261114-v8"
    seen = [
        r
        for r in lines(data / "sample-lineage.jsonl")
        if r["split"] in ("train", "validation", "test")
    ]
    seen += [
        r
        for r in read(root / "out/ablation-E-20261127/predictions.csv")
        if r["dataset"] == "paper"
    ]
    seen += load(private / "user438-local.json") + load(private / "dual120-local.json")
    ids = {str(u) for r in seen for u in [r["uid"], *r.get("associated_uids", [])]}
    videos = {v for r in seen for v in (r["bvids"] if "bvids" in r else [r["bvid"]])}
    aids = {v for r in seen for v in r.get("videos", [])}
    return ids, videos | aids, {masked(r["text"]) for r in seen}


def isolate(rows, prior_keys, stats):
    users, videos, bodies = prior_keys
    result = []
    unique = set()
    for r in sorted(rows, key=order):
        body = masked(r["text"])
        uid = str(r["mid"])
        if r["bvid"] in videos or "video:" + str(r.get("aid")) in videos:
            stats["video"] += 1
        elif uid in users:
            stats["author"] += 1
        elif body in bodies:
            stats["masked_text"] += 1
        elif not body or (uid, body) in unique:
            stats["empty_or_duplicate"] += 1
        else:
            unique.add((uid, body))
            a = r["account"]
            r.update(
                uid=uid,
                username=a["uname"] or "",
                profile=tuple(
                    a[k] if a[k] is not None else -1 for k in ("level", "vip")
                ),
            )
            result.append(r)
    return result


def ordinary(folder):
    labels = {
        r["评论ID"]: r["你的判断"] for r in read(folder / "71条短评-人工判别.csv")
    }
    result = []
    for r in read(folder / "new-video-short-comments.csv"):
        path = folder / r["raw_ref"].replace("\\", "/")
        if r["rpid"] not in labels:
            continue
        pending = list(load(path)["data"]["replies"] or [])
        while pending:
            x = pending.pop()
            pending.extend(x.get("replies") or [])
            if str(x["rpid"]) == r["rpid"]:
                m = x["member"]
                assert (
                    str(m["mid"]) == r["uid"] and x["content"]["message"] == r["text"]
                )
                r.update(
                    mid=r["uid"],
                    ctime=x["ctime"],
                    account={
                        "uname": m["uname"],
                        "level": m["level_info"]["current_level"],
                        "vip": m["vip"]["vipType"],
                    },
                    human=labels[r["rpid"]] == "AI",
                    rule=False,
                )
                result.append(r)
                break
    assert len(result) == len(labels) == 71
    return result


def positives(root):
    out = root / "out"
    # The old DSH benchmark is retrospective only. Its 30 manual decisions are kept separate.
    bench = out / "prospective-benchmark-20261114"
    key = read(out / "fish-cutoff-adjudication-20261115/answer-key.csv")
    judged = {
        (r["uid"], r["bvid"], r["text"]): int(r["sample_no"]) not in (3, 6, 30)
        for r in key
    }
    raw = {}
    for part in ("ai", "topics"):
        for r in lines(bench / part / "export/all_scored.jsonl"):
            raw.setdefault(
                (
                    str(r["mid"]),
                    r["bvid"],
                    masked_exact(r.get("training_text") or r["text"]),
                ),
                r,
            )
    archive = []
    for row in read(bench / "benchmark/comments.csv"):
        k = (row["uid"], row["bvid"], row["text"])
        r = raw[k].copy()
        assert int(r["score"]) == int(row["score"])
        r.update(human=judged.get(k, False), rule=row["label"] == "1")
        archive.append(r)
    assert len(archive) == 12777 and sum(r["human"] for r in archive) == 27

    frozen = out / "frozen-video-comparison-20261120"
    frames = {
        r["rpid"]: r
        for f in (frozen / "evidence").glob("frame-BV*.json")
        for r in load(f)["rows"]
    }
    complete = []
    for ref in read(frozen / "predictions.csv"):
        r = frames[ref["评论ID"]]
        assert str(r["mid"]) == ref["UID"] and r["bvid"] == ref["视频BV"]
        r.update(human=False, rule=int(ref["完整规则分"]) >= 30)
        complete.append(r)
    direct = out / "direct-request-blind-20261121"
    ids = load(direct / "private/review-key.json")["review_ids"]
    labels = {r["编号"]: r for r in read(direct / "第二批14条盲评逐条对照.csv")}
    items = load(direct / "private/frozen-comments.json")
    # Only a frozen external labeler, never a score produced by the mobile classifier.
    scores = json.loads(
        subprocess.check_output(
            ["node", root / "tools/dafeiyu/score_comments.cjs"],
            input=json.dumps({"comments": items}, ensure_ascii=False).encode(),
        )
    )
    for r in scores:
        k = ids.get(r["rpid"])
        if k is not None:
            assert labels[k]["评论正文"] == r["text"]
        r.update(
            human=k is not None and labels[k]["你的判断"] == "AI",
            rule=k is None and r["score"] >= 30,
        )
    assert sum(r["human"] for r in scores) == 2
    return {
        "short": ordinary(out / "ordinary-short-evidence-20261120"),
        "request": scores,
        "complete": complete,
        "archive": archive,
    }


def masked_exact(value):
    # Original v8 normalization, without mention substitution, for the archive join.
    chars = []
    for ch in value:
        c = ord(ch)
        if 0xFF01 <= c <= 0xFF5E:
            c -= 0xFEE0
        if (
            c <= 32
            or c in {127, 160, 5760, 8232, 8233, 8239, 8287, 12288, 65279}
            or 8192 <= c <= 8207
        ):
            c = 32
        if 65 <= c <= 90:
            c += 32
        chars.append(chr(c))
    return " ".join("".join(chars).split())


def prepare(root, private):
    for path in (MODEL, HERE / "Features.java", HERE / "MobileClassifier.java"):
        checked(path)
    base = prior(root, private)
    report = {}
    sources = positives(root)
    qualified = {}
    for name, rows in sources.items():
        stats = Counter()
        # All peers in the source frame are eligible for context, irrespective of score.
        qualified[name] = isolate(rows, base, stats)
        for r in qualified[name]:
            r["source_name"] = name
            r["positive"] = bool(r["ctime"] >= CUTOFF and (r["human"] or r["rule"]))
        report[name] = {
            "frame": len(rows),
            "kept": len(qualified[name]),
            "excluded": dict(stats),
            "manual": sum(r["human"] for r in qualified[name]),
            "weak": sum(r["rule"] and r["positive"] for r in qualified[name]),
            "early_rule_excluded": sum(
                r["rule"] and not r["positive"] for r in qualified[name]
            ),
        }
    all_pos = [r for rr in qualified.values() for r in rr]
    users, videos, bodies = base
    forbid = (
        users | {r["uid"] for r in all_pos},
        videos | {r["bvid"] for r in all_pos},
        bodies | {masked(r["text"]) for r in all_pos},
    )
    source = (
        root / "out/pre-fish-human-corpus-20261114/collection/export/all_scored.jsonl"
    )
    assert (
        digest(source)
        == "37ea607b1c728c9bf46cc367679aa413c955b92f0ebcd91186090cb2f13c8bef"
    )
    # Deliberately include high-scoring historical comments; don't prefilter by classifier or rule.
    negatives = [r for r in lines(source) if 0 < int(r["ctime"] or 0) < CUTOFF]
    for r in negatives:
        r["source_name"] = "pre_fish"
    stats = Counter()
    qualified["negative"] = isolate(negatives, forbid, stats)
    assert len(qualified["negative"]) == 5246
    report["negative"] = {
        "before_cutoff": len(negatives),
        "videos": len({r["bvid"] for r in qualified["negative"]}),
        "by_origin": dict(Counter(r["source_name"] for r in qualified["negative"])),
        "kept": len(qualified["negative"]),
        "excluded": dict(stats),
    }
    return qualified, report


def main(root, private, audit):
    if not __debug__:
        raise RuntimeError("Do not disable audit assertions")
    frames, counts = prepare(root, private)
    print(counts, flush=True)
    if audit:
        return
    subprocess.run(
        [
            "javac",
            "--release",
            "8",
            "-encoding",
            "UTF-8",
            "-d",
            private,
            *sorted(HERE.glob("*.java")),
        ],
        check=True,
    )
    results = {
        "cutoff_exclusive": CUTOFF,
        "seed": SEED,
        "source_counts": counts,
        "classifier_sha256": digest(HERE / "MobileClassifier.java"),
        "model_sha256": digest(MODEL),
    }
    neg = frames["negative"]
    for r in neg:
        r["gold"] = 0
    for group in (False, True):
        for name, rows in frames.items():
            score(private, "mix-" + name, rows, group)
        output = {}
        for title, names, field in [
            ("all", ["short", "request", "complete", "archive"], "positive"),
            ("without_archive", ["short", "request", "complete"], "positive"),
            ("manual", ["short", "request", "archive"], "human"),
            ("rule", ["request", "complete"], "rule"),
            ("retrospective", ["archive"], "rule"),
        ]:
            pos = [
                r for n in names for r in frames[n] if r[field] and r["ctime"] >= CUTOFF
            ]
            assert len(pos) == len({r["rpid"] for r in pos}) <= len(neg)
            assert all(r["ctime"] < CUTOFF for r in neg)
            for r in pos:
                r["gold"] = 1
            pairs = pos + (neg if title == "all" else neg[: len(pos)])
            assert not {r["uid"] for r in pos} & {r["uid"] for r in neg}
            assert not {r["bvid"] for r in pos} & {r["bvid"] for r in neg}
            assert not {masked(r["text"]) for r in pos} & {
                masked(r["text"]) for r in neg
            }
            record = compare(pairs)
            if title == "all":
                record["balanced_subset"] = compare(pos + neg[: len(pos)])["new"]
                record["human_sha256"] = hashlib.sha256(
                    "\n".join(sorted(r["rpid"] for r in neg)).encode()
                ).hexdigest()
            record["pool_balanced_accuracy"] = (
                record["new"]["recall"] + 1 - np.mean([r["new"] for r in neg])
            ) / 2
            assert 0 <= record["pool_balanced_accuracy"] <= 1
            record["positive_sources"] = dict(Counter(r["source_name"] for r in pos))
            record["selection_sha256"] = hashlib.sha256(
                "\n".join(sorted(r["rpid"] for r in pairs)).encode()
            ).hexdigest()
            output[title] = record
            print(
                title,
                group,
                len(pairs),
                record["old"]["accuracy"],
                record["new"]["accuracy"],
                record["new"]["fp"],
                record["new"]["fn"],
                record["pool_balanced_accuracy"],
                flush=True,
            )
            if title == "all":
                (
                    private
                    / (
                        "all-mixed-private.json"
                        if group
                        else "single-mixed-private.json"
                    )
                ).write_text(json.dumps(pairs, ensure_ascii=False), "utf-8")
        output["all_negatives"] = {
            "n": len(neg),
            "fp": sum(r["new"] for r in neg),
            "old_fp": sum(r["old"] for r in neg),
        }
        results["group" if group else "single"] = output
    (private / "mixed.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("private", type=Path)
    cli.add_argument("--audit-only", action="store_true")
    args = cli.parse_args()
    main(args.root.resolve(), args.private.resolve(), args.audit_only)
