"""Export the completed SFT student for teacher training and later distillation."""

import json
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer


def merge_student(base, sft, dest):
    state = json.loads((sft / "trainer_state.json").read_text())
    if state["global_step"] != state["max_steps"] or not (sft / "train_results.json").is_file():
        raise ValueError(f"Incomplete SFT run: {sft}")
    adapter = json.loads((sft / "adapter_config.json").read_text())
    if Path(adapter["base_model_name_or_path"]).resolve() != base.resolve():
        raise ValueError(f"SFT adapter does not match {base}")

    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, sft).merge_and_unload()
    # The SFT adapter trained these two matrices independently, even on tied backbones.
    with safe_open(sft / "adapter_model.safetensors", framework="pt") as source:
        for module, key in ((model.get_input_embeddings(), "model.language_model.embed_tokens.weight"),
                            (model.get_output_embeddings(), "lm_head.weight")):
            weight = source.get_tensor("base_model.model." + key).to(torch.bfloat16)
            module.weight = torch.nn.Parameter(weight, requires_grad=False)
    model.config.tie_word_embeddings = False
    model.config.text_config.tie_word_embeddings = False
    model.save_pretrained(dest, max_shard_size="5GB")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "special_tokens_map.json", "added_tokens.json", "merges.txt", "vocab.json"):
        if (sft / name).is_file():
            shutil.copyfile(sft / name, dest / name)
    tokenizer = AutoTokenizer.from_pretrained(dest)
    processor = AutoProcessor.from_pretrained(base)
    processor.tokenizer = tokenizer
    processor.chat_template = tokenizer.chat_template
    processor.save_pretrained(dest)
    tokenizer.save_pretrained(dest)

    # Check the actual saved rows, including both new action tokens.
    index = dest / "model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    disk_tok = AutoProcessor.from_pretrained(dest).tokenizer
    actions = ["<CONTINUE>", "<REORIENT>"]
    added = {entry["content"]: entry["id"] for entry in json.loads((sft / "tokenizer.json").read_text())["added_tokens"]}
    ids = [added[token] for token in actions]
    if disk_tok.convert_tokens_to_ids(actions) != ids or any(disk_tok.encode(t, add_special_tokens=False) != [i] for t, i in zip(actions, ids)):
        raise ValueError("Exported processor lost the SFT action tokens")
    with safe_open(sft / "adapter_model.safetensors", framework="pt") as source:
        for name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
            with safe_open(dest / shards.get(name, "model.safetensors"), framework="pt") as saved:
                original = source.get_slice("base_model.model." + name)
                exported = saved.get_slice(name)
                for i in [0, *ids]:
                    torch.testing.assert_close(exported[i:i+1], original[i:i+1].to(torch.bfloat16), rtol=0, atol=0)


if __name__ == "__main__":
    merge_student(*(Path(arg) for arg in sys.argv[1:]))
