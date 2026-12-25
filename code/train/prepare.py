"""Prepare Main SFT inputs, with optional privileged supervision for teacher and OPD."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from inference.infer import MAIN, prompt
from records import frame_path, index, samples


def supervised(user, assistant, images):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
            "images": images}


def prepare(data, frames, out, teacher_file=None):
    rows = {r["id"]: r for r in samples(data, "main_t16", "train", sort_by_id=False)}
    if teacher_file is None:
        # Earlier snapshots included teacher supervision.
        legacy = (data / "annotations/Main/train/teacher-tpt16.jsonl", data / "training/Main/tpt16/teacher.jsonl")
        teacher_file = next((p for p in legacy if p.is_file()), None)
    supervision = index(teacher_file) if teacher_file is not None else None
    if supervision is not None and rows.keys() != supervision.keys():
        raise ValueError("Teacher IDs must match the Main training split.")
    stages = {"sft": []}
    if supervision is not None:
        stages.update(teacher=[], opd=[])
    for sid in (supervision if supervision is not None else rows):
        row = rows[sid]
        old, new = row["old_frame_times_s"], row["new_frame_times_s"]
        images = [str(frame_path(frames.resolve(), row["clip_id"], t)) for t in old + new]
        user = MAIN + "<image>" * len(old)
        prefix = "<think>\n" + row["prefix"] + "<image>" * len(new)
        gt = row["gt"]
        if not gt["target"].startswith(gt["action"]):
            raise ValueError(f"Training target has the wrong action for {sid}")
        stages["sft"].append(supervised(user, prefix + gt["target"], images))
        if supervision is None:
            continue
        sup = supervision[sid]
        if not sup["teacher_target"].startswith(gt["action"]):
            raise ValueError(f"Teacher target has the wrong action for {sid}")
        stages["teacher"].append(supervised(user, prefix + sup["teacher_hint"] + sup["teacher_target"], images))
        student = prompt(row)
        stages["opd"].append({"sample_id": sid, "gold_action": gt["action"], "image_paths": images,
                              "prompt_text": student, "teacher_prompt_text": student + sup["distillation_hint"]})

    schema = {"formatting": "sharegpt", "columns": {"messages": "messages", "images": "images"},
              "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
    meta = {name: dict(schema, file_name=name + ".json") for name in ("sft", "teacher") if name in stages}
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "prepared"
        folder.mkdir()
        for name, contents in {**stages, "dataset_info": meta}.items():
            (folder / f"{name}.json").write_text(json.dumps(contents, ensure_ascii=False) + "\n")
        folder.rename(out)
    print(f"{len(rows)} training instances per stage in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "frames", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--teacher-file", type=Path, help="Optional JSONL with teacher supervision keyed by sample ID.")
    args = parser.parse_args()
    prepare(args.data, args.frames, args.out, args.teacher_file)
