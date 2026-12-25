"""Read the FlexBench domain, split and rate selected by the CLI."""
import gzip
import json
from pathlib import Path


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as source:
        if path.name.endswith((".json", ".json.gz")):
            yield from json.load(source)
        else:
            for line in source:
                yield json.loads(line)


def index(path, key="id"):
    result = {}
    for row in read_rows(path):
        identifier = row[key]
        if identifier in result:
            raise ValueError(f"Duplicate {key} in {path}: {identifier}")
        result[identifier] = row
    return result


def frame_path(root, clip_id, timestamp):
    return root / clip_id / f"{timestamp:.6f}.jpg"


def partition(config, split):
    domain, sep, rate = config.partition("_t")
    names = {"main": "Main", "egoblind": "EgoBlind"}
    if not sep or domain not in names or rate not in ("8", "16", "32"):
        raise ValueError(f"Unknown FlexBench configuration: {config}")
    if split not in ("train", "test") or (domain == "egoblind" and split != "test"):
        raise ValueError(f"Unknown split for {config}: {split}")
    return Path(names[domain]) / split, f"tpt{rate}"


def video_index(data, config, split):
    part, _ = partition(config, split)
    if (data / "video_info").is_dir():
        domain = part.parts[0]
        path = data / "video_info" / f"{split}-{domain}-video-info.json"
    else:
        path = data / "video" / part / "video_info.json"  # Earlier local snapshots.
    rows = json.loads(path.read_text(encoding="utf8"))
    return {r["clip_id"]: r for r in rows}


def samples(data, config, split, sample_id=None, *, sort_by_id=True):
    part, rate = partition(config, split)
    folder = data / "annotations"
    flat_file = folder / f"{split}-{part.parts[0]}-{rate}.json"
    paths = [flat_file]
    legacy = folder / part / rate
    if not flat_file.is_file() and legacy.is_dir():
        paths = [legacy / "continue.jsonl", legacy / "reorient.jsonl"]
    records = {}
    for path in paths:
        for row in read_rows(path):
            if sample_id is None or row["id"] == sample_id:
                if row["id"] in records:
                    raise ValueError(f"Duplicate sample: {row['id']}")
                records[row["id"]] = row
    if sample_id is not None and sample_id not in records:
        raise KeyError(f"Unknown sample in {config}/{split}: {sample_id}")
    return [records[k] for k in sorted(records)] if sort_by_id else list(records.values())


def selected(data, config, split, sample_id=None):
    """Only these fields are available to the inference and frame preparation code."""
    fields = ("id", "dataset", "tokens_per_tick", "clip_id", "start_tick", "new_tick",
              "old_frame_times_s", "new_frame_times_s", "prefix")
    return [{k: r[k] for k in fields} for r in samples(data, config, split, sample_id)]
