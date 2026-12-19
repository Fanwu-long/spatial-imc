"""JSON-only diagnostics of saved pairwise match counts. No model/DB/GT API.

Counts and graph topology are not camera accuracy, mapper eligibility or CV.
No threshold search, pair pruning, clustering assignment or matching is performed.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

CONFIG_SOURCE = "https://raw.githubusercontent.com/colmap/colmap/3.13.0/src/colmap/scene/two_view_geometry.h"
CONFIG_LABELS = {
    0: "UNDEFINED",
    1: "DEGENERATE",
    2: "CALIBRATED",
    3: "UNCALIBRATED",
    4: "PLANAR",
    5: "PANORAMIC",
    6: "PLANAR_OR_PANORAMIC",
    7: "WATERMARK",
    8: "MULTIPLE",
    9: "CALIBRATED_RIG",
}


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(name + " must be a nonnegative integer")
    return value


def image_name(value):
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or "\\" in value
        or ":" in value
        or value.startswith("/")
        or any(ord(c) < 32 for c in value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise ValueError("invalid image name")
    return value


def canonical_pair(images, names):
    if type(images) is not list or len(images) != 2:
        raise ValueError("pair must have two names")
    a, b = map(image_name, images)
    if a == b or a not in names or b not in names:
        raise ValueError("self-pair or image missing from vertices")
    return tuple(sorted((a, b)))


def graph_summary(names, pairs):
    """Deterministic simple graph; retains isolates, reports topology not correctness."""
    names = sorted(names)
    adjacency = {name: set() for name in names}
    weights = {name: 0 for name in names}
    for (a, b), weight in sorted(pairs.items()):
        adjacency[a].add(b)
        adjacency[b].add(a)
        weights[a] += weight
        weights[b] += weight
    seen, components = set(), []
    for name in names:
        if name in seen:
            continue
        queue, component = [name], []
        seen.add(name)
        while queue:
            node = queue.pop()
            component.append(node)
            for other in sorted(adjacency[node], reverse=True):
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
        components.append(sorted(component))
    # Iterative Tarjan avoids recursion limits even for long graph chains.
    discovered, low, parent, children = {}, {}, {}, Counter()
    bridges, articulation, clock = [], set(), 0
    for start in names:
        if start in discovered:
            continue
        parent[start] = None
        discovered[start] = low[start] = clock
        clock += 1
        stack = [(start, iter(sorted(adjacency[start])))]
        while stack:
            node, iterator = stack[-1]
            try:
                other = next(iterator)
            except StopIteration:
                stack.pop()
                previous = parent[node]
                if previous is None:
                    if children[node] > 1:
                        articulation.add(node)
                else:
                    low[previous] = min(low[previous], low[node])
                    if low[node] > discovered[previous]:
                        bridges.append(sorted((previous, node)))
                    if parent[previous] is not None and low[node] >= discovered[previous]:
                        articulation.add(previous)
                continue
            if other not in discovered:
                parent[other] = node
                children[node] += 1
                discovered[other] = low[other] = clock
                clock += 1
                stack.append((other, iter(sorted(adjacency[other]))))
            elif other != parent[node]:
                low[node] = min(low[node], discovered[other])
    components.sort(key=lambda items: (-len(items), items))
    return {
        "vertices": len(names),
        "edges": len(pairs),
        "component_count": len(components),
        "component_sizes": [len(c) for c in components],
        "components": components,
        "isolated_images": [n for n in names if not adjacency[n]],
        "degree": {n: len(adjacency[n]) for n in names},
        "incident_count_weight": weights,
        "bridges": sorted(bridges),
        "articulation_images": sorted(articulation),
        "interpretation": "Topology only: bridges are not proven false matches or scene boundaries.",
    }


def analyze_report(report):
    db = report["database"]
    features = {}
    for item in db["sift_keypoints"]:
        name = image_name(item["image"])
        if name in features or name.casefold() in {n.casefold() for n in features}:
            raise ValueError("duplicate or case-ambiguous image")
        features[name] = integer(item["count"], "feature count")
    names = set(features)
    if not names or integer(db["image_count"], "image_count") != len(names):
        raise ValueError("image_count mismatch or empty report")
    if integer(db["keypoints_total"], "keypoints_total") != sum(features.values()):
        raise ValueError("keypoints_total mismatch")
    image_entries = [image_name(item["image"]) for item in report["images"]]
    if len(image_entries) != len(names) or set(image_entries) != names:
        raise ValueError("source image entries differ from vertices")
    raw = {}
    for item in db["matches"]:
        pair = canonical_pair(item["images"], names)
        if pair in raw:
            raise ValueError("duplicate raw pair")
        raw[pair] = integer(item["count"], "raw match count")
    geometry = {}
    for item in db["two_view_geometries"]:
        pair = canonical_pair(item["images"], names)
        if pair in geometry:
            raise ValueError("duplicate geometry pair")
        geometry[pair] = (
            integer(item["inliers"], "geometry rows"),
            integer(item["config"], "geometry config"),
        )
    if integer(db["match_pair_count"], "match_pair_count") != len(raw) or integer(
        db["raw_match_count"], "raw_match_count"
    ) != sum(raw.values()):
        raise ValueError("raw summary mismatch")
    saved = {p: count for p, (count, config) in geometry.items() if count > 0 and config > 0}
    if integer(db["verified_pair_count"], "verified_pair_count") != len(saved):
        raise ValueError("verified pair summary mismatch")
    if integer(db["verified_inlier_count"], "verified_inlier_count") != sum(
        n for n, _ in geometry.values()
    ):
        raise ValueError("inlier summary mismatch")
    ratios, anomalies, histogram = [], [], Counter()
    for pair, (count, config) in sorted(geometry.items()):
        histogram[str(config)] += 1
        denominator = raw.get(pair)
        anomaly = (
            "missing_raw_pair"
            if denominator is None
            else "geometry_count_exceeds_raw"
            if count > denominator
            else None
        )
        if count > 0 and config == 0:
            anomaly = "nonempty_undefined_geometry"
        if anomaly:
            anomalies.append(
                {
                    "images": list(pair),
                    "reason": anomaly,
                    "raw_rows": denominator,
                    "geometry_rows": count,
                }
            )
        ratio = count / denominator if denominator is not None and denominator > 0 and not anomaly else None
        if count > 0:
            ratios.append(
                {
                    "images": list(pair),
                    "raw_rows": denominator,
                    "geometry_rows": count,
                    "config": config,
                    "config_label": CONFIG_LABELS.get(config, "UNKNOWN_VERSION_VALUE"),
                    "geometry_to_raw_count_ratio": ratio,
                }
            )
    sorted_counts = sorted(features.values())

    def median(values):
        n = len(values)
        return (values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2) if n else None

    return {
        "dataset": report.get("config", {}).get("dataset"),
        "baseline_status": report.get("status"),
        "diagnostic_only": True,
        "source_sha256": report.get("source_sha256"),
        "feature_counts": {
            "total": sum(features.values()),
            "min": min(sorted_counts),
            "median": median(sorted_counts),
            "max": max(sorted_counts),
            "per_image": dict(sorted(features.items())),
        },
        "saved_geometry_counts": {
            "pair_rows": len(geometry),
            "nonempty_config_positive_pairs": len(saved),
            "max_inliers": max(saved.values(), default=0),
            "all_config_histogram": dict(sorted(histogram.items())),
            "positive_pair_configs": {
                str(k): sum(1 for n, c in geometry.values() if n > 0 and c == k)
                for k in sorted({c for n, c in geometry.values() if n > 0})
            },
        },
        "raw_nonempty_graph": graph_summary(names, {p: n for p, n in raw.items() if n > 0}),
        "saved_nonempty_config_positive_graph": graph_summary(names, saved),
        "fixed_descriptive_inlier_bins": {
            str(t): {
                "meaning": "descriptive only, not new matcher/mapper threshold",
                "graph": graph_summary(names, {p: n for p, n in saved.items() if n >= t}),
            }
            for t in (15, 30, 100)
        },
        "nonempty_geometry_pairs": ratios,
        "count_relationship_anomalies": anomalies,
        "geometry_config_labels": {str(k): v for k, v in CONFIG_LABELS.items()},
        "geometry_config_source": CONFIG_SOURCE,
        "not_measured": [
            "inlier spatial coverage",
            "parallax",
            "track consistency",
            "true scene connectivity",
            "native SIFT adapter parity",
            "model inference",
            "camera mAA or official LB",
        ],
        "limits": [
            "Saved rows>0 and config>0 follows baseline reporting, not mapper eligibility",
            "Count ratio is not precision or accuracy and subset matches are not reverified",
            "No GT or filename-scene inference, no pair choice/pruning or threshold optimization",
            "Initialization failure cannot be attributed to a single cause from these counts",
        ],
    }


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_files(inputs, output):
    inputs = [Path(p).resolve(strict=True) for p in inputs]
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("New report required; do not repeat existing diagnostic")
    resolved = output.resolve()
    if (
        len(set(inputs)) != len(inputs)
        or any(p.suffix.lower() != ".json" for p in inputs)
        or resolved in inputs
        or any(part.casefold() in {"raw", ".git", ".kaggle"} for part in resolved.parts)
        or any(resolved.is_relative_to(p.parent) for p in inputs)
    ):
        raise ValueError("Unsafe input/output path; JSON inputs only outside output directory")
    before = {str(p): sha(p) for p in inputs}
    result = {
        "status": "passed",
        "scope": "Existing report JSON only; no DB/image/feature arrays/model/GT accessed",
        "analyses": [],
        "input_sha256_before": before,
        "model_or_reconstruction_executed": False,
    }
    for p in inputs:
        if p.stat().st_size > 20_000_000:
            raise ValueError("Report too large for bounded JSON diagnostic")
        source = json.loads(
            p.read_text(encoding="utf-8-sig"),
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
        result["analyses"].append({"input": str(p), **analyze_report(source)})
    after = {str(p): sha(p) for p in inputs}
    if before != after:
        raise ValueError("Source report changed during diagnostics")
    result["input_sha256_after"] = after
    result["all_source_reports_unchanged"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return result
