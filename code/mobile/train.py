"""Train with Python 3.12, NumPy, SciPy, scikit-learn 1.7.2 and JDK 17.

python train.py <v8 processed directory> <output directory> <v8 lineage JSONL> <local export files...>
Only training and validation rows are used to fit and select models.
The shared lineage file supplies video groups. Inference requires only Java.
"""

import argparse
import csv
import hashlib
import io
import json
import struct
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
EMOTES = json.loads((HERE.parents[1] / "model/text/known_bilibili_emotes.json").read_text("utf-8"))["tokens"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def digest(path):
    data = path.read_bytes()
    if path.suffix == ".java":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def utf(value):
    data = value.encode()
    return struct.pack(">i", len(data)) + data


def extract(rows):
    data = io.BytesIO()
    data.write(struct.pack(">i", len(EMOTES)))
    for e in EMOTES:
        data.write(utf(e))
    data.write(struct.pack(">i", len(rows)))
    for r in rows:
        data.write(utf(r["text"]) + utf(r["username"]))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["javac", "-encoding", "UTF-8", "-d", tmp, "Features.java", "Extract.java"], cwd=HERE, check=True
        )
        raw = subprocess.check_output(["java", "-cp", tmp, "mobile.Extract"], input=data.getvalue())
    stream = io.BytesIO(raw)
    stats, eligible, body, nick = [], [], [], []
    for _ in rows:
        eligible.append(bool(stream.read(1)[0]))
        stats.append(np.frombuffer(stream.read(160), ">i4"))
        for col in (body, nick):
            (count,) = struct.unpack(">i", stream.read(4))
            col.append(np.frombuffer(stream.read(count * 8), ">i8"))
    assert not stream.read(1)
    return np.array(eligible), np.array(stats), body, nick


def matrix(rows, n, minimum):
    # Only training documents may qualify a feature for export.
    keys, counts = np.unique(np.concatenate(rows[:n]), return_counts=True)
    keys = keys[counts >= minimum]
    all_keys = np.concatenate(rows)
    pos = np.searchsorted(keys, all_keys)
    valid = (pos < len(keys)) & (keys[pos.clip(max=len(keys) - 1)] == all_keys)
    ids = np.repeat(np.arange(len(rows)), list(map(len, rows)))
    x = csr_matrix((np.ones(valid.sum()), (ids[valid], pos[valid])), shape=(len(rows), len(keys)))
    return keys, normalize(x)


def linear(x, y, indices, target):
    fit = LogisticRegression(C=45, solver="liblinear", random_state=42, tol=1e-5, max_iter=500)
    fit.fit(x[indices], y[indices])
    scale = np.abs(fit.coef_[0]).max() / 32767
    weights = np.rint(fit.coef_[0] / scale).astype(">i2")
    intercept = fit.intercept_[0]
    return x[target] @ weights.astype(float) * scale + intercept, (scale, intercept, weights)


def choose(scores, y, eligible, cap):
    order = np.argsort(-scores[eligible], kind="stable")
    values = scores[eligible][order]
    gold = y[eligible][order]
    # Keep ties together. The first point represents passing every comment.
    ends = np.r_[np.diff(values) != 0, True]
    tp = np.r_[0, gold.cumsum()[ends]]
    fp = np.r_[0, (1 - gold).cumsum()[ends]]
    thresholds = np.r_[np.nextafter(values[0], np.inf), values[ends]]
    # Midpoints keep tiny floating-point differences from flipping boundary cases.
    thresholds[1:-1] = (thresholds[1:-1] + thresholds[2:]) / 2
    allowed = np.where(fp <= cap * (y == 0).sum())[0]
    index = allowed[np.argmax((tp - fp if cap == 1 else tp)[allowed])]
    tn, fn = int((y == 0).sum() - fp[index]), int(y.sum() - tp[index])
    return {
        "threshold": float(thresholds[index]),
        "accuracy": (int(tp[index]) + tn) / len(y),
        "tp": int(tp[index]),
        "fp": int(fp[index]),
        "fn": fn,
        "tn": tn,
    }


def progress(out, pct, title, detail):
    msg = f"{pct}|{title}|{detail}"
    print(msg, flush=True)
    with (out / "progress.txt").open("a", encoding="utf-8") as f:
        print(msg, file=f)


def account_index(exports):
    # Join only public fields already available to the client. Never score IDs or archive dates.
    accounts = {}
    for path in sorted(exports):
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                row = json.loads(line)
                a = row["account"]
                if a.get("level") is not None:
                    accounts.setdefault(str(row["mid"]), (int(a["level"]), int(a.get("vip") or 0)))
    return accounts


def video_groups(path, rows, splits):
    index = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] in splits:
                index[r["uid"], r["text"]] = tuple(sorted(r["videos"]))
    return [(r["uid"], index[r["uid"], r["text"]], r["username"]) for r in rows]


def context(groups, scores, eligible):
    # Context never crosses authors or videos. Author-grouped folds keep peers out of training.
    by_group = defaultdict(list)
    for i, g in enumerate(groups):
        if eligible[i]:
            by_group[g].append(i)
    result = np.zeros((len(groups), 4), dtype=np.float32)
    for indices in by_group.values():
        v = scores[indices].astype(np.float32).astype(float)
        result[indices] = [len(v), v.max(), v.min(), v.mean()]
    return result


def train(data, out, lineage, exports):
    out.mkdir(exist_ok=True, parents=True)
    files = [data / (name + ".csv") for name in ("train", "validation")]
    train_rows, val = map(read, files)
    if {r["uid"] for r in train_rows} & {r["uid"] for r in val}:
        raise ValueError("Training and validation authors overlap")
    n = len(train_rows)
    rows = train_rows + val
    y = np.array([int(r["label"]) for r in rows])
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary labels")
    progress(out, 8, "提取字符与句式特征", f"训练 {n:,} 条  ·  验证 {len(val):,} 条")
    eligible, stats, body, nick = extract(rows)
    groups = [r["uid"] for r in train_rows]
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(groups, groups=groups))
    accounts = account_index(exports)
    profile = np.array([accounts.get(r["uid"], (-1, -1)) for r in rows])
    models = []
    scores = []
    for j, column in enumerate((body, nick)):
        keys, x = matrix(column, n, 3 if j == 0 else 4)
        z = np.zeros(len(rows))
        for k, (a, b) in enumerate(folds + [(np.arange(n), np.arange(n, len(rows)))]):
            title = ("正文" if j == 0 else "昵称") + (
                f" · 按作者交叉验证 {k + 1}/5" if k < 5 else " · 全量拟合"
            )
            progress(out, 15 + j * 29 + k * 5, title, f"{len(a):,} 条训练样本  ·  {len(keys):,} 个特征")
            z[b], params = linear(x, y, a, b)
        scores.append(z)
        models.append((keys, *params))
    result = {"source_sha256": {p.name: digest(p) for p in files + [HERE / "Features.java"]}}
    result["exports"] = sorted(digest(f) for f in exports)
    result["lineage_sha256"] = digest(lineage)
    ctx = context(video_groups(lineage, rows, {"train", "validation"}), scores[0], eligible)
    heads = []
    for j, mode in enumerate(("body", "combined", "profile", "group", "group_profile")):
        progress(
            out,
            73 + 5 * j,
            "验证集选择 · "
            + ["正文", "正文与昵称", "正文与昵称及等级会员", "同作者上下文", "上下文与账号信息"][j],
            "比较线性分类与浅层提升树",
        )
        dense = np.column_stack([stats] + scores[: j + 1]).astype(np.float32)
        use = np.ones(n, dtype=bool)
        check = np.ones(len(val), dtype=bool)
        if j in (2, 4):
            use &= profile[:n, 0] >= 0
            check &= profile[n:, 0] >= 0
        if j >= 3:
            use &= ctx[:n, 0] >= 2
            check &= ctx[n:, 0] >= 2
            dense = np.column_stack([dense, profile if j == 4 else np.zeros_like(profile), ctx])
        elif j == 2:
            dense = np.column_stack([dense, profile])
        dense = dense.astype(np.float32)
        choices = []
        if not j:
            choices.append((0, scores[0][n:], None))
        for depth in (2, 3, 4):
            clf = GradientBoostingClassifier(
                n_estimators=120, max_depth=depth, min_samples_leaf=24, learning_rate=0.07, random_state=42
            )
            clf.fit(dense[:n][use], y[:n][use])
            z = clf.decision_function(dense[n:])
            choices.append((depth, z, clf))
        candidates = []
        for depth, z, _ in choices:
            candidates.append(
                {
                    "depth": depth,
                    "best": choose(z[check], y[n:][check], eligible[n:][check], 1),
                    "strict": choose(z[check], y[n:][check], eligible[n:][check], 0.01),
                }
            )
        print(mode, json.dumps(candidates), flush=True)
        winner = max(
            range(len(choices)),
            key=lambda i: (candidates[i]["best"]["accuracy"], candidates[i]["strict"]["tp"]),
        )
        picked = candidates[winner]
        heads.append((choices[winner][2], picked))
        result[mode] = {"validation": candidates, "selected": picked, "head_training_rows": int(use.sum())}
    path = out / "mobile.bin"
    export(path, models, heads)
    result["model"] = {"sha256": digest(path), "bytes": path.stat().st_size}
    (out / "selection.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    progress(
        out,
        100,
        "训练完成 · 模型与阈值已冻结",
        "验证准确率  "
        + "    ".join(
            f"{label} {result[mode]['selected']['best']['accuracy']:.2%}"
            for mode, label in [("body", "正文"), ("combined", "加昵称"), ("profile", "加等级会员")]
        ),
    )


def export(path, models, heads):
    with path.open("wb") as f:
        f.write(b"DFS2")
        f.write(struct.pack(">i", len(EMOTES)))
        for e in EMOTES:
            f.write(utf(e))
        for keys, scale, bias, weights in models:
            f.write(struct.pack(">idd", len(keys), scale, bias))
            f.write(keys.astype(">i8").tobytes())
            f.write(weights.tobytes())
        for clf, picked in heads:
            f.write(struct.pack(">dd", picked["best"]["threshold"], picked["strict"]["threshold"]))
            if clf is None:
                f.write(struct.pack(">id", 0, 0))
                continue
            prior = clf.init_.class_prior_
            f.write(struct.pack(">id", len(clf.estimators_), np.log(prior[1] / prior[0])))
            for tree in clf.estimators_[:, 0]:
                t = tree.tree_
                f.write(struct.pack(">i", t.node_count))
                for i in range(t.node_count):
                    v = t.threshold[i] if t.feature[i] >= 0 else t.value[i, 0, 0] * clf.learning_rate
                    f.write(struct.pack(">bbbd", t.feature[i], t.children_left[i], t.children_right[i], v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("lineage", type=Path)
    parser.add_argument("exports", type=Path, nargs="+")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.data, args.out, args.lineage, args.exports)
