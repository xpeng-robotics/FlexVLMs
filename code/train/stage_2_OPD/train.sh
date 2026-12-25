#!/usr/bin/env bash
# Published 9B run: four GPUs, one epoch, four student rollouts per prompt.
set -euo pipefail
work=$(realpath "${1:?Usage: train.sh WORK_DIRECTORY [--print-config]}")
mode=${2:-train}
here=$(cd "$(dirname "$0")" && pwd)
code_root=$(cd "$here/../.." && pwd)
export PYTHONPATH="$code_root${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V1=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
ray_tmp=$(mktemp -d /tmp/flex-ray.XXXXXXXX)
args=(
  "data.train_files=[\"$work/prepared/opd.json\"]"
  'data.val_files=[]'
  "data.custom_cls.path=$here/rollout.py"
  data.custom_cls.name=FlexBenchDataset
  data.filter_overlong_prompts=False
  data.max_prompt_length=4096
  data.max_response_length=1024
  data.truncation=error
  data.shuffle=True
  data.trust_remote_code=True
  data.return_multi_modal_inputs=True
  data.train_batch_size=64
  data.dataloader_num_workers=0
  "actor_rollout_ref.model.path=$work/sft-merged"
  actor_rollout_ref.model.trust_remote_code=True
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.rollout.n=4
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.tensor_model_parallel_size=2
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4
  actor_rollout_ref.rollout.max_num_batched_tokens=5120
  actor_rollout_ref.rollout.max_model_len=5120
  actor_rollout_ref.rollout.response_length=1024
  +actor_rollout_ref.rollout.limit_images=8
  actor_rollout_ref.rollout.calculate_log_probs=True
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.rollout.agent.num_workers=8
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=$here/agent_loop.yaml"
  actor_rollout_ref.rollout.agent.default_agent_loop=flexbench
  actor_rollout_ref.actor.optim.lr=2e-6
  actor_rollout_ref.actor.optim.lr_warmup_steps=5
  actor_rollout_ref.actor.ppo_mini_batch_size=64
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=5120
  actor_rollout_ref.actor.fsdp_config.param_offload=True
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
  actor_rollout_ref.actor.clip_ratio_high=0.3
  actor_rollout_ref.actor.clip_ratio_low=0.2
  actor_rollout_ref.actor.use_kl_loss=False
  actor_rollout_ref.actor.policy_loss.loss_mode=vopd
  actor_rollout_ref.actor.calculate_entropy=False
  'actor_rollout_ref.actor.checkpoint.save_contents=['"'"'model'"'"','"'"'optimizer'"'"','"'"'extra'"'"']'
  actor_rollout_ref.actor.self_distillation.alpha=0.5
  actor_rollout_ref.actor.self_distillation.distillation_topk=100
  actor_rollout_ref.actor.self_distillation.is_clip=2.0
  actor_rollout_ref.actor.self_distillation.max_reprompt_len=4608
  actor_rollout_ref.actor.self_distillation.teacher_always_on=True
  actor_rollout_ref.actor.self_distillation.teacher_prompt_mode=raw_text
  actor_rollout_ref.actor.self_distillation.teacher_model_source=fixed
  "actor_rollout_ref.actor.self_distillation.teacher_model_path=$work/teacher-merged"
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  algorithm.rollout_correction.rollout_is=token
  algorithm.rollout_correction.rollout_is_threshold=2.0
  algorithm.adv_estimator=grpo
  algorithm.norm_adv_by_std_in_grpo=False
  algorithm.use_kl_in_reward=False
  reward_model.enable=False
  reward_model.use_reward_loop=False
  custom_reward_function.path=null
  "critic.model.path=$work/sft-merged"
  trainer.project_name=FlexVLM
  trainer.experiment_name=FlexVLM-9B-tpt16
  trainer.group_name=FlexVLM
  'trainer.logger=["console","tensorboard"]'
  trainer.n_gpus_per_node=4
  trainer.nnodes=1
  trainer.save_freq=6
  trainer.test_freq=-1
  trainer.val_before_train=False
  trainer.max_actor_ckpt_to_keep=2
  trainer.total_epochs=1
  "trainer.default_local_dir=$work/opd-checkpoints"
  "trainer.rollout_data_dir=$work/rollouts"
  ++ray_kwargs.ray_init.address=local
  ++ray_kwargs.ray_init.num_cpus=18
  ++ray_kwargs.ray_init.num_gpus=4
  ++ray_kwargs.ray_init.include_dashboard=false
  "++ray_kwargs.ray_init._temp_dir=$ray_tmp"
  ++ray_kwargs.ray_init.object_store_memory=8589934592
)
case "$mode" in
  --print-config)
    python -m verl.trainer.main_ppo --config-name vopd "${args[@]}" --cfg job
    ;;
  train)
    if [[ -e "$work/opd-merged" ]]; then echo "OPD export already exists" >&2; exit 1; fi
    python -m verl.trainer.main_ppo --config-name vopd "${args[@]}"
    step=$(cat "$work/opd-checkpoints/latest_checkpointed_iteration.txt")
    python -m verl.model_merger merge --backend fsdp \
      --local_dir "$work/opd-checkpoints/global_step_${step}/actor" --target_dir "$work/opd-merged"
    ;;
  *) echo "Expected WORK_DIRECTORY and optionally --print-config" >&2; exit 2 ;;
esac
