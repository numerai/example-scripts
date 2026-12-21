"""Selected Classic columns, verified local cache and trading-day horizon."""

import hashlib
import json
import re
from urllib.parse import urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from parquet_ranges import RefreshURL, TrainingFile, read_features


def _dataset_key(url, source):
    # urlsplit can silently discard control characters. Validate before parsing
    # and never reconstruct the URL or expose a parser error containing input.
    try:
        if not isinstance(url, str) or re.search(
            r"""[^a-zA-Z0-9:/?@!$&'()*+,;=._~%\[\]-]|%(?![0-9a-fA-F]{2})""", url
        ):
            raise ValueError
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username is not None
            or parts.netloc.endswith(":")
            or parts.port == 0
            or "://" in parts.path
        ):
            raise ValueError
    except ValueError:
        raise ValueError("Use one intact HTTPS dataset URL per line.") from None
    matches = [
        key for key in ("features", "train") if parts.path.endswith("/" + source[key])
    ]
    if len(matches) != 1:
        raise ValueError("URL path must match exactly one hosted dataset filename.")
    return matches[0]


def read_urls(stream, source):
    """Read a private batch ending at EOF or a blank line. Also accept legacy JSON."""
    entries = []
    for line in stream:
        if not entries and not line.strip():
            continue
        if not entries and line.lstrip().startswith("{"):
            try:
                # Keep repeated object keys visible for duplicate detection.
                entries = json.loads(line + stream.read(), object_pairs_hook=list)
            except (ValueError, RecursionError):
                raise ValueError("Supply URL lines or a valid JSON object.") from None
            break
        if line in ("\n", "\r\n"):
            break
        if len(entries) == 2:
            raise ValueError("Supply at most one URL each for features and train.")
        entries.append((None, line.removesuffix("\n").removesuffix("\r")))
    if not entries:
        raise ValueError("Supply the requested URL(s) or omit --urls-stdin.")
    urls = {}
    for label, url in entries:
        key = _dataset_key(url, source)
        if label is not None and label != key:
            raise ValueError("Use only features or train with its matching URL.")
        if key in urls:
            raise ValueError(f"Supply only one URL for {key}.")
        urls[key] = url
    return urls


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, sort_keys=True))
    temp.replace(path)


def horizon(table, candidates):
    alias = table["target"].to_numpy()
    matches = [
        name
        for name in candidates
        if name in table.column_names
        and np.array_equal(alias, table[name].to_numpy(), equal_nan=True)
    ]
    days = {
        name: int(m[1]) for name in candidates if (m := re.search(r"_(\d+)$", name))
    }
    if len(matches) == 1 and matches[0] in days:
        return days[matches[0]], matches[0]
    if not days:
        raise ValueError("No known target horizon")
    return max(days.values()), "longest candidate (no unique known match)"


def fetch(name, operation):
    try:
        return operation()
    except RefreshURL:
        raise RefreshURL(name) from None


def prepare(folder, source, urls):
    """Yield verified group paths as they become available. Only this worker writes the cache."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    state = json.loads(manifest.read_text()) if manifest.exists() else {}
    if state and state["source"] != source:
        raise ValueError("Dataset changed. Use a separate cache.")
    if not state:
        if not urls.get("features"):
            raise RefreshURL("features" if urls.get("train") else "features,train")
        catalog = fetch("features", lambda: read_features(urls["features"]))
        state = dict(
            source=source,
            small=catalog["feature_sets"]["small"],
            targets=sorted(set(catalog["targets"]) - {"target"}),
            hashes={},
        )
        save(manifest, state)

    def open_train():
        if not urls.get("train"):
            raise RefreshURL("train")
        remote = fetch("train", lambda: TrainingFile(urls["train"]))
        schema = remote.schema
        features = [
            f
            for f in state["small"]
            if f in schema.names
            and f.startswith("feature_")
            and (
                pa.types.is_integer(schema.field(f).type)
                or pa.types.is_floating(schema.field(f).type)
            )
        ]
        if not features or len(features) != len(set(features)):
            raise ValueError("Expected distinct numeric Classic features")
        metadata = remote.metadata

        def first_date(i):
            group = metadata.row_group(i)
            column = group.column(schema.get_field_index("date"))
            stats = column.statistics
            return str(stats.min) if stats and stats.has_min_max else None

        layout = dict(
            starts=[first_date(i) for i in range(metadata.num_row_groups)],
            features=features,
            schema={
                n: str(schema.field(n).type) for n in ["date", "target", *features]
            },
            rows=[
                metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)
            ],
        )
        if len(layout["rows"]) < 3:
            raise ValueError("Expected at least three training groups")
        if "layout" in state and state["layout"] != layout:
            raise ValueError("Dataset layout changed")
        state["layout"] = layout
        return remote

    remote = None if "layout" in state else open_train()
    layout = state["layout"]
    columns = ["date", "target", *layout["features"]]
    for i, count in enumerate(layout["rows"]):
        path = folder / f"group-{i + 1}.parquet"
        if not path.exists() or digest(path) != state["hashes"].get(path.name):
            if remote is None:
                remote = open_train()
            selected = columns.copy()
            if i == 0:
                selected.extend(n for n in state["targets"] if n in remote.schema.names)
            table = fetch("train", lambda: remote.read_group(i, selected))
            if i == 0:
                state["horizon"], state["match"] = horizon(table, state["targets"])
            temp = path.with_suffix(".tmp")
            pq.write_table(table.select(columns), temp)
            check = pq.ParquetFile(temp)
            if (
                check.metadata.num_rows != count
                or check.schema_arrow.names != columns
                or any(
                    str(f.type) != layout["schema"][f.name] for f in check.schema_arrow
                )
            ):
                raise ValueError(f"Unexpected schema or row count in group {i + 1}")
            check.close()
            checksum = digest(temp)
            if state["hashes"].get(path.name, checksum) != checksum:
                raise ValueError(
                    "Replacement chunk changed. Preserve the old workspace and retrain separately."
                )
            state["hashes"][path.name] = checksum
            temp.replace(path)
            save(manifest, state)
        yield path
