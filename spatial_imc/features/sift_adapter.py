"""Read-only quantized RootSIFT contract. Lazy NumPy; no models or native imports.

Row positions remain feature IDs. L2 adaptation is NOT native-extractor parity.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import sqlite3


def _size(image_size):
    import numpy as np

    size = np.asarray(image_size)
    if (
        size.shape != (2,)
        or size.dtype.kind not in "iuf"
        or not np.isfinite(size).all()
        or (size <= 0).any()
        or (size != np.floor(size)).any()
        or (size > np.finfo(np.float32).max).any()
    ):
        raise ValueError("image_size must be positive finite integer [W,H]")
    return size.astype(np.float32)


def validate_coordinates_contract(keypoints, image_size):
    """Inspect DB corner coordinates inclusively in [0,W] x [0,H]; never filter."""
    import numpy as np

    xy = np.asarray(keypoints)[:, :2]
    outside = ((xy < 0) | (xy > _size(image_size))).any(axis=1)
    return dict(
        frame="DB corner [0,W],[0,H]; native center = xy-0.5",
        outside_count=int(outside.sum()),
        min_xy=xy.min(axis=0).tolist() if len(xy) else None,
        max_xy=xy.max(axis=0).tolist() if len(xy) else None,
    )


def adapt_features(keypoints, descriptors, image_size, *, normalization):
    """Preserve rows; shift xy origin; export geometry; L2-only quantized RootSIFT."""
    import numpy as np

    if normalization != "L1_ROOT":
        raise ValueError("explicit normalization=L1_ROOT required; no second RootSIFT")
    k, d = np.asarray(keypoints), np.asarray(descriptors)
    if (
        k.ndim != 2
        or k.shape[1] not in (4, 6)
        or k.dtype.kind != "f"
        or k.dtype.itemsize not in (4, 8)
    ):
        raise ValueError("keypoints must be Nx4/Nx6 float32/float64; Nx2 lacks geometry")
    if d.ndim != 2 or d.shape != (len(k), 128) or d.dtype != np.dtype("uint8"):
        raise ValueError("descriptors must be Nx128 uint8 with matching rows")
    if not np.isfinite(k).all():
        raise ValueError("nonfinite keypoints")
    size, geometry = _size(image_size), k.astype(np.float64)
    scales = (
        geometry[:, 2]
        if k.shape[1] == 4
        else (np.hypot(geometry[:, 2], geometry[:, 4]) + np.hypot(geometry[:, 3], geometry[:, 5])) / 2
    )
    oris = geometry[:, 3] if k.shape[1] == 4 else np.arctan2(geometry[:, 4], geometry[:, 2])
    if (scales <= 0).any():
        raise ValueError("nonpositive scale")
    desc = d.astype(np.float32)
    norms = np.linalg.norm(desc, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero quantized descriptor norm")
    with np.errstate(over="ignore", invalid="ignore"):
        result = dict(
            keypoints=(geometry[:, :2] - 0.5).astype(np.float32),
            scales=scales.astype(np.float32),
            oris=oris.astype(np.float32),
            descriptors=desc / norms,
            image_size=size,
        )
    if any(not np.isfinite(array).all() for array in result.values()):
        raise ValueError("nonfinite float32 adapter output")
    if (result["scales"] <= 0).any():
        raise ValueError("scale underflow to zero in float32")
    return result


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _name(name):
    if (
        not isinstance(name, str)
        or not name
        or name != name.strip()
        or "\\" in name
        or ":" in name
        or any(ord(c) < 32 for c in name)
        or PurePosixPath(name).is_absolute()
        or PureWindowsPath(name).drive
        or any(p in ("", ".", "..") for p in name.split("/"))
    ):
        raise ValueError(f"unsafe image name: {name!r}")
    return name


def _blob(row, kind):
    import numpy as np

    rows, cols, data = row
    widths = (4, 6) if kind == "keypoints" else (128,)
    dtype = np.dtype("<f4" if kind == "keypoints" else "u1")
    if type(rows) is not int or rows < 0 or type(cols) is not int or cols not in widths:
        raise ValueError(f"invalid {kind} declared rows/cols")
    if data is None and rows == 0:
        data = b""
    if not isinstance(data, bytes) or len(data) != rows * cols * dtype.itemsize:
        raise ValueError(f"{kind} blob byte count disagrees with rows/cols/dtype")
    return np.frombuffer(data, dtype=dtype).reshape(rows, cols), hashlib.sha256(data).hexdigest()


def _unique_rows(connection, table, columns):
    rows = list(connection.execute(f"SELECT {columns} FROM {table}"))
    ids = [row[0] for row in rows]
    if any(type(i) is not int or i <= 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"invalid/duplicate {table} IDs")
    return rows


def iter_existing_edges(connection):
    """Inspect saved matches identities only; never compute matches."""
    if not connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='matches'"
    ).fetchone():
        return
    seen = set()
    for pair_id, rows in connection.execute("SELECT pair_id,rows FROM matches ORDER BY pair_id"):
        if type(pair_id) is not int or pair_id in seen or type(rows) is not int or rows < 0:
            raise ValueError("invalid/duplicate existing match pair")
        seen.add(pair_id)
        i, j = divmod(pair_id, 2147483647)
        if not 0 < i < j < 2147483647:
            raise ValueError("invalid existing pair identity")
        yield dict(image_ids=[i, j], saved_match_rows=rows)


def _output_path(database, inputs, report):
    target = Path(report)
    resolved = target.resolve()
    for candidate in (target.absolute(), resolved):
        if any(part.casefold() == "raw" for part in candidate.parts):
            raise ValueError("report must be outside every raw directory")
    if resolved.is_relative_to(database.parent):
        raise ValueError("report must be outside input database parent")
    if target.exists() or target.is_symlink():
        raise FileExistsError("report must be new; no overwrites, symlinks or hardlinks")
    if resolved in inputs:
        raise ValueError("report collides with input")
    return target


def check_contract(database, options, report, baseline_report=None):
    """Write one NEW JSON report only. Unsafe destinations raise before writing.

    No images, GT, models, weights, matching or reconstruction are accessed.
    """
    database, options = Path(database).resolve(strict=True), Path(options).resolve(strict=True)
    baseline = Path(baseline_report).resolve(strict=True) if baseline_report else None
    target = _output_path(database, [database, options] + ([baseline] if baseline else []), report)
    summary = dict(
        status="failed",
        diagnostic_only=True,
        native_extractor_parity="unverified",
        database=str(database),
        options=str(options),
        images=[],
        errors=[],
        inspection_complete=False,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as output:
        try:
            summary["database_sha256_before"] = _sha(database)
            summary["options_sha256"] = _sha(options)
            opts = json.loads(
                options.read_text(encoding="utf-8-sig"), parse_constant=_reject_constant
            )
            extraction = opts["extraction"]
            normalization = extraction["sift"]["normalization"]
            if normalization not in ("L1_ROOT", "Normalization.L1_ROOT"):
                raise ValueError("options extraction.sift.normalization must serialize L1_ROOT")
            if (
                extraction["max_image_size"] != 1280
                or extraction["sift"]["max_num_features"] != 8192
            ):
                raise ValueError("E01 max_image_size/max_num_features must remain 1280/8192")
            summary["extraction"] = extraction
            if baseline:
                summary["baseline_report_sha256"] = _sha(baseline)
                source = json.loads(
                    baseline.read_text(encoding="utf-8-sig"), parse_constant=_reject_constant
                )
                config = source["config"]
                if (
                    config["max_image_size"] != extraction["max_image_size"]
                    or config["max_num_features"] != extraction["sift"]["max_num_features"]
                ):
                    raise ValueError("baseline report extraction configuration mismatch")
            if any(Path(str(database) + suffix).exists() for suffix in ("-wal", "-journal")):
                raise ValueError("active WAL/journal cache is not a frozen input")
            import numpy as np

            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
                connection.execute("PRAGMA query_only=ON")
                cameras = {
                    i: (w, h)
                    for i, w, h in _unique_rows(connection, "cameras", "camera_id,width,height")
                }
                images = _unique_rows(connection, "images", "image_id,name,camera_id")
                if not images:
                    raise ValueError("database contains no images")
                names = [_name(name).casefold() for _, name, _ in images]
                if baseline and sorted(names) != sorted(
                    _name(row["image"]).casefold() for row in source["images"]
                ):
                    raise ValueError("baseline image names differ from database")
                if len(set(names)) != len(names):
                    raise ValueError("duplicate/ambiguous image names")
                ids = {i for i, _, _ in images}
                features = {}
                for table in ("keypoints", "descriptors"):
                    rows = _unique_rows(connection, table, "image_id,rows,cols,data")
                    features[table] = {r[0]: r[1:] for r in rows}
                    if set(features[table]) != ids:
                        raise ValueError(f"{table} image IDs differ from images")
                if baseline and "database" in source:
                    recorded = source["database"]
                    counts = {_name(r["image"]): r["count"] for r in recorded["sift_keypoints"]}
                    actual = {name: features["keypoints"][i][0] for i, name, _ in images}
                    if (
                        counts != actual
                        or recorded["image_count"] != len(images)
                        or recorded["keypoints_total"] != sum(actual.values())
                    ):
                        raise ValueError("baseline feature counts differ from database")
                for image_id, name, camera_id in images:
                    entry = dict(image_id=image_id, name=name, camera_id=camera_id)
                    summary["images"].append(entry)
                    try:
                        size = cameras[camera_id]
                        _size(size)
                        entry["image_size"] = list(size)
                        k, entry["keypoints_blob_sha256"] = _blob(
                            features["keypoints"][image_id], "keypoints"
                        )
                        d, entry["descriptors_blob_sha256"] = _blob(
                            features["descriptors"][image_id], "descriptors"
                        )
                        entry.update(rows=len(k), keypoint_columns=k.shape[1])
                        adapted = adapt_features(k, d, size, normalization="L1_ROOT")
                        entry["coordinates"] = validate_coordinates_contract(k, size)
                        if entry["coordinates"]["outside_count"]:
                            raise ValueError(
                                "DB coordinates outside inclusive camera frame; no rows filtered"
                            )
                        errors = np.abs(np.linalg.norm(adapted["descriptors"], axis=1) - 1)
                        trig = np.stack((np.cos(adapted["oris"]), np.sin(adapted["oris"])), axis=1)
                        trig_error = np.abs(np.sum(trig * trig, axis=1) - 1)
                        entry.update(
                            dtype="float32",
                            finite=True,
                            row_order="unchanged",
                            geometry="xy,scale,radians"
                            if k.shape[1] == 4
                            else "xy,a11,a12,a21,a22",
                            max_l2_norm_error=float(errors.max()) if len(k) else 0.0,
                            max_trig_error=float(trig_error.max()) if len(k) else 0.0,
                            scale_range=[
                                float(adapted["scales"].min()),
                                float(adapted["scales"].max()),
                            ]
                            if len(k)
                            else None,
                        )
                        if entry["max_l2_norm_error"] > 1e-5 or entry["max_trig_error"] > 1e-5:
                            raise ValueError("descriptor norm/orientation trig contract failed")
                    except (ValueError, KeyError, TypeError) as exc:
                        entry["error"] = str(exc)
                        summary["errors"].append(f"image {image_id}: {exc}")
                edges = list(iter_existing_edges(connection))
                if any(not set(edge["image_ids"]).issubset(ids) for edge in edges):
                    raise ValueError("saved match edge references missing image")
                summary["existing_edges"] = edges
                summary["image_count"] = len(images)
                summary["inspection_complete"] = True
        except Exception as exc:
            summary["errors"].append(f"{type(exc).__name__}: {exc}")
        finally:
            for label, path in [("options", options)] + (
                [("baseline_report", baseline)] if baseline else []
            ):
                try:
                    summary[label + "_sha256_after"] = _sha(path)
                    if summary[label + "_sha256_after"] != summary.get(label + "_sha256"):
                        summary["errors"].append(label + " input SHA256 changed or not verified")
                except OSError as exc:
                    summary["errors"].append(f"{label} final SHA256 failed: {exc}")
            try:
                summary["database_sha256_after"] = _sha(database)
                summary["database_unchanged"] = summary["database_sha256_after"] == summary.get(
                    "database_sha256_before"
                )
                if not summary["database_unchanged"]:
                    summary["errors"].append("input database SHA256 changed")
            except OSError as exc:
                summary["errors"].append(f"database final SHA256 failed: {exc}")
            summary["status"] = (
                "passed" if summary["inspection_complete"] and not summary["errors"] else "failed"
            )
            json.dump(summary, output, indent=2, allow_nan=False)
            output.write("\n")
    return summary
