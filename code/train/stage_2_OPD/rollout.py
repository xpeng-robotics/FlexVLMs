"""FlexBench prompt and image interface for Vision-OPD workers."""
import json
from pathlib import Path
from uuid import uuid4

import torch
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.profiler import simple_timer

from inference.infer import load_image


class FlexBenchDataset(RLHFDataset):
    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        torch.utils.data.Dataset.__init__(self)
        self.data_files = [data_files] if isinstance(data_files, str) else list(data_files)
        self.original_data_files = list(self.data_files)
        self.tokenizer, self.processor, self.config = tokenizer, processor, config
        self.max_samples = max_samples
        self.serialize_dataset = False
        self.resume_dataset_state()

    def resume_dataset_state(self):
        rows = [row for file in self.data_files for row in json.loads(Path(file).read_bytes())]
        self.dataframe = rows[:self.max_samples] if self.max_samples and self.max_samples > 0 else rows

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe[index]
        return {**row, "raw_prompt": [{"role": "user", "content": row["prompt_text"]}],
                "data_source": "flexbench", "index": index, "extra_info": {"index": index},
                "tools_kwargs": {}, "interaction_kwargs": {}, "dummy_tensor": torch.zeros(1, dtype=torch.uint8)}


class FlexBenchRollout(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        images = await self.loop.run_in_executor(None, lambda: [load_image(p) for p in kwargs["image_paths"]])
        inputs = await self.loop.run_in_executor(
            None, lambda: self.processor(text=[kwargs["prompt_text"]], images=images, return_tensors="pt"))
        ids = self._truncate_prompt_ids(inputs["input_ids"][0].tolist())
        metrics = {}
        with simple_timer("generate_sequences", metrics):
            result = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=ids,
                sampling_params=sampling_params, image_data=images, video_data=None)
        length = self._get_response_length()
        response = result.token_ids[:length]
        return AgentLoopOutput(prompt_ids=ids, response_ids=response, response_mask=[1] * len(response),
            response_logprobs=result.log_probs[:length] if result.log_probs else None, routed_experts=None,
            multi_modal_data={"images": images}, num_turns=2, metrics=metrics)
