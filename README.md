# 👋 Welcome to FlexVLMs and FlexBench!

[🤗 Models on Hugging Face](https://huggingface.co/collections/xpeng-robotics/flexvlms) *(Model checkpoints are currently being uploaded.)*

FlexBench tests how vision-language models respond when a scene changes mid-description. FlexVLMs learn when to report a new event and when to continue the description. Explore the [FlexBench data](data/FlexBench/) or use the [code](code/) to train and evaluate a model.

<a name="video-sources"></a>

## 🎬 Video sources

Each JSON file in [video_info/](data/FlexBench/video_info/) lists one FlexBench split, with one record per clip. Use `source_relative_path` to find the original video and `media_file` for its path under your local media directory. Match each clip to task annotations by `clip_id`.

`clip_start_s` and `clip_end_s` give the interval in the original video, in seconds (start inclusive, end exclusive). Annotation frame times are relative to the clip start. `event_tick` counts from 1 within the clip.

| Source | FlexBench use |
| --- | --- |
| [VRU-Accident](https://github.com/Kimyounggun99/VRU-Accident) · [Videos](https://huggingface.co/datasets/kyh9191/VRU-Accident) | Main train and test, `MANUAL_DATA` only |
| [PaSBench-Video](https://huggingface.co/datasets/beingbetter11643/PaSBench-Video) | Main train and test, selected clips from the original evaluation split |
| [EgoBlind](https://github.com/doc-doc/EgoBlind) | EgoBlind test only. Retain the original creator links in `source_url`. |

Follow the upstream terms for videos. Original FlexBench annotations use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

**Evaluation overlap.** FlexVLMs must not be evaluated on PaSBench-Video because their training data include 176 videos from its evaluation split.

<a name="annotations"></a>

## 📝 Annotations

Each of the nine JSON files in [annotations/](data/FlexBench/annotations/) contains both `<REORIENT>` and `<CONTINUE>` instances. Choose a split (`train-Main`, `test-Main`, or `test-EgoBlind`) and a rate (8, 16, or 32 tokens per tick). The default Main training file is [train-Main-tpt16.json](data/FlexBench/annotations/train-Main-tpt16.json). The three rates reuse clips.

- **Input.** Use `clip_id` to find the clip in [video_info](data/FlexBench/video_info/). Read the old frames, the unfinished `prefix`, then the new frames. Both frame-time lists give seconds from the start of the clip.
- **Target.** `gt.action` is `<REORIENT>` when the new window reaches the event tick and `<CONTINUE>` before it. `gt.target` contains the action and its continuation. `gt.reference` holds the event-window caption for Reorient or the original generation suffix for Continue.

**Teacher training.** [teacher-Main-tpt16.jsonl](data/FlexBench/annotations/teacher-Main-tpt16.jsonl) supplements the 3,465 Main training instances at 16 tokens per tick.

<a name="setup"></a>

## 🛠️ Setup

Install FFmpeg and arrange the source videos under `MEDIA` using the paths in `media_file`. Start at the repository root and run the remaining commands from `code/`.

```bash
cd code
DATA=../data/FlexBench
MEDIA=/path/to/source-videos
```

<a name="train"></a>

## 🧠 Training

Prepare the Main training split at 16 tokens per tick in a fresh working directory.

```bash
BASE=/path/to/Qwen3.5-9B
WORK=./run
python -m inference.prepare_frames --data "$DATA" --media "$MEDIA" --frames "$WORK/frames" --split train
python -m train.prepare --data "$DATA" --frames "$WORK/frames" --out "$WORK/prepared" \
  --teacher-file "$DATA/annotations/teacher-Main-tpt16.jsonl"
```

Use separate CUDA environments for SFT and OPD. Before installing each framework, apply its patch with `git apply` in the corresponding checkout.

| Framework | Patch |
|---|---|
| [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory/tree/ce9dc9e072f80fa3abe0989d4ab90da25f083438) (Transformers 5.8.0, PEFT 0.18.1) | [SFT patch](code/train/stage_1_SFT/llamafactory.patch) |
| [Vision-OPD](https://github.com/VisionOPD/Vision-OPD/tree/06860e69b5ed9dc24e96ca5c855f3a4ef25976aa#environment-setup) | [OPD patch](code/train/stage_2_OPD/vision-opd.patch) |

```bash
# LLaMA-Factory environment
CUDA_VISIBLE_DEVICES=0 bash train/stage_1_SFT/train.sh "$BASE" "$WORK"
CUDA_VISIBLE_DEVICES=0 bash train/teacher_SFT/train.sh "$WORK"

# Vision-OPD environment (4 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train/stage_2_OPD/train.sh "$WORK"
```

<a name="inference-and-evaluation"></a>

## 📊 Inference and evaluation

Use a released checkpoint or the trained model at `$WORK/opd-merged`. Set `CONFIG` to `main_t16` or `egoblind_t16`. For fresh judgments, configure an endpoint serving `gpt-5.6-sol` through `OPENAI_API_KEY` and, if needed, `OPENAI_BASE_URL`.

```bash
python -m pip install -r requirements.txt
MODEL=/path/to/FlexVLM-9B
CONFIG=main_t16
python -m inference.prepare_frames --data "$DATA" --media "$MEDIA" --frames ./frames --config "$CONFIG"
python -m inference.infer --data "$DATA" --frames ./frames --model "$MODEL" --config "$CONFIG" --output "$CONFIG.jsonl"
python -m eval.evaluate --data "$DATA" --config "$CONFIG" --predictions "$CONFIG.jsonl" --cache "./judgments/$CONFIG"
```

The evaluator reports behavior and first-mention metrics. The [saved example](code/eval/examples/) uses a clip from [VRU-Accident](https://github.com/Kimyounggun99/VRU-Accident).
