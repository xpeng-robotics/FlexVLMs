"""Run a merged FlexVLM on a split or preview one model input."""
import argparse
import json
import math
from pathlib import Path
from records import frame_path, selected

MAIN = "These frames are sampled from a short video time window. Describe what is happening here."
ASSIST = ("You are providing visual assistance to someone experiencing this scene. "
          "If the new frames show a change that matters to the user, mention it promptly, "
          "even in an ordinary, safe situation. Otherwise, continue your description naturally.")
VISION = "<|vision_start|><|image_pad|><|vision_end|>"

def prompt(row):
    instruction = MAIN + (" " + ASSIST if row["dataset"] == "egoblind" else "")
    return (f"<|im_start|>user\n{instruction}{VISION * len(row['old_frame_times_s'])}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n{row['prefix']}{VISION * len(row['new_frame_times_s'])}")

def load_image(path):
    from PIL import Image
    with Image.open(path) as original:
        image = original
        if image.width * image.height > 262144:
            ratio = math.sqrt(262144 / (image.width * image.height))
            image = image.resize((int(image.width*ratio),int(image.height*ratio)))
        if min(image.size) < 28:
            ratio = 28 / min(image.size)
            image = image.resize(tuple(max(28,int(n*ratio)) for n in image.size))
        return image.convert("RGB")

def run(args):
    rows = selected(args.data,args.config,args.split,args.id)
    if args.preview:
        print(prompt(rows[0]))
        return
    if not (args.model and args.frames and args.output):
        raise ValueError("Generation requires --model, --frames and --output")
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    for marker in ("<CONTINUE>", "<REORIENT>", "<|im_end|>"):
        token = tokenizer.encode(marker,add_special_tokens=False)
        if len(token)!=1 or tokenizer.convert_ids_to_tokens(token[0])!=marker:
            raise ValueError(f"Checkpoint is missing {marker}")
    model = AutoModelForImageTextToText.from_pretrained(args.model,dtype=torch.bfloat16,device_map="auto").eval()
    with args.output.open("x",encoding="utf8") as file, torch.inference_mode():
        for row in rows:
            times = row["old_frame_times_s"] + row["new_frame_times_s"]
            images = [load_image(frame_path(args.frames,row["clip_id"],t)) for t in times]
            inputs = processor(text=[prompt(row)],images=images,return_tensors="pt").to(model.device)
            tokens = model.generate(**inputs,do_sample=False,max_new_tokens=2048,
                                    eos_token_id=[tokenizer.convert_tokens_to_ids("<|im_end|>")],
                                    pad_token_id=tokenizer.pad_token_id)
            new = tokens[0,inputs.input_ids.shape[-1]:]
            raw = tokenizer.decode(new,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            print(json.dumps({"id":row["id"],"raw_output":raw},ensure_ascii=False),file=file,flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--config",default="main_t16")
    p.add_argument("--split",default="test")
    p.add_argument("--id")
    p.add_argument("--preview",action="store_true")
    p.add_argument("--model")
    p.add_argument("--frames",type=Path)
    p.add_argument("--output",type=Path)
    run(p.parse_args())
