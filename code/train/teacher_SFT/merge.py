"""Merge a finished teacher adapter into its matching SFT student."""

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def merge(student, adapter, output):
    state = json.loads((adapter / "trainer_state.json").read_text())
    config = json.loads((adapter / "adapter_config.json").read_text())
    if state["global_step"] != state["max_steps"] or not (adapter / "train_results.json").is_file():
        raise ValueError(f"Teacher training incomplete: {adapter}")
    if Path(config["base_model_name_or_path"]).resolve() != student.resolve():
        raise ValueError(f"Teacher adapter does not belong to {student}")
    model = AutoModelForImageTextToText.from_pretrained(student, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    model.save_pretrained(output, max_shard_size="5GB")
    processor = AutoProcessor.from_pretrained(student)
    processor.save_pretrained(output)
    tokenizer = AutoProcessor.from_pretrained(output).tokenizer
    for token in ("<CONTINUE>", "<REORIENT>"):
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != token or ids != processor.tokenizer.encode(token, add_special_tokens=False):
            raise ValueError(f"Invalid action token in merged teacher: {token}")


if __name__ == "__main__":
    merge(*(Path(arg) for arg in sys.argv[1:]))
