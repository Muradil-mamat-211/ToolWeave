# Layered runtime configuration

The portable launch contract is a profile under `profiles/`. A profile composes
five independent concerns:

| Layer | Owns | Must not own |
|---|---|---|
| `experiment/` | reward, rollout sampling, optimization, lifecycle and dataset roles | paths, GPU IDs, world size, backend placement |
| `assets/` | logical model/data/config IDs, paths, hashes and row counts | training or topology choices |
| `hardware/` | node capacity and physical GPU IDs | Ray, FSDP or algorithm values |
| `runtime/` | role placement, Ray, FSDP, SGLang/vLLM and batching memory knobs | reward, advantage or lifecycle math |
| `qualification/` | exact reference-machine requirements | portable capacity validation |

Machine-local roots and Python executables come from
`environment/machine.template.yaml` plus `TOOLWEAVE_*` environment variables.
Copy `environment/env.template.sh` to ignored `environment/env.local.sh` to
customize a host. Changing the checkout or asset location does not require a
Python or experiment edit.

Examples:

```bash
python -m stage1_format_rl.infrastructure.cli \
  --profile stage1_format_rl/configs/layers/profiles/stage3_reference.yaml \
  resolve

python -m stage1_format_rl.infrastructure.cli \
  --profile stage1_format_rl/configs/layers/profiles/stage3_portable_8gpu.yaml \
  launch
```

`launch` is a dry run unless `--execute` is supplied, and execution remains
protected by the existing explicit training guard. The 8-GPU profile is a
configuration/topology qualification fixture; it is not evidence of an 8-GPU
training run.

The current veRL adapter supports one learner node. `cluster_mode: existing`
can attach to an existing single-node Ray runtime. Any learner assignment that
spans nodes fails closed; no YAML flag can claim unimplemented multi-node
support.

## vLLM rollout on five 48 GiB GPUs

`stage1_vllm_5x48.yaml`, `stage2_vllm_5x48.yaml`, and `stage3_vllm_5x48.yaml`
use five colocated learner and rollout ranks on one node. Each GPU runs one
TP=1 vLLM replica with the following scheduler limits.

| Per-replica setting | Stage 1 and 2 | Stage 3 |
|---|---:|---:|
| `max_model_len` | 18192 | 32768 |
| `max_num_seqs` | 64 | 64 |
| `max_num_batched_tokens` | 18192 | 32768 |
| `gpu_memory_utilization` | 0.55 | 0.45 |

The five-GPU Stage 3 profile sets `data.max_response_length` through
`verl_overrides`. Together with 8192 prompt tokens, the 24576-token response
budget allows a full 32768-token trajectory, following the public
[EnvTuning Stage 3 configuration](https://github.com/inclusionAI/AWorld-RL/blob/main/EnvTuning/env_tuning/config/multi_turn_fc_grpo_stage3.yaml).
The actor, old-policy log-probability, and reference log-probability stages
use strict dynamic microbatches of up to 32768 effective tokens per GPU. The
batcher keeps each trajectory intact and can pack shorter trajectories into
the remaining token budget.

The learner uses FSDP across five ranks with Ulysses SP set to 1. All three
profiles also enable these learner settings.

| Setting | Effective veRL field | Value |
|---|---|:---:|
| Actor gradient checkpointing | `actor_rollout_ref.model.enable_gradient_checkpointing` | `true` |
| Reference model parameter CPU offload | `actor_rollout_ref.ref.fsdp_config.param_offload` | `true` |
| Actor optimizer state CPU offload | `actor_rollout_ref.actor.fsdp_config.optimizer_offload` | `true` |

The actor recomputes checkpointed activations during backpropagation. FSDP
offloads the reference parameters to CPU. The actor loads AdamW states onto
the GPU for the policy update and returns them to CPU afterward.

The profiles use vLLM's synchronous external launcher and the V0 engine for
FSDP weight synchronization. Install vLLM 0.8.5.post1 in the learner environment
with the CUDA/PyTorch build for the target GPUs. The trainer sets
`VLLM_USE_V1=0` for its Ray workers. [vLLM 0.8.5.post1](https://github.com/vllm-project/vllm/releases/tag/v0.8.5.post1)

The multi-turn response budget covers sampled tokens, template delimiters and
BFCL feedback. BFCL scores a complete retained action, including the action
at the turn limit. The learner reuses the vLLM-sampled token IDs for its
log-probabilities and masks delimiters and feedback out of the actor loss.

The training launchers default to their corresponding five-GPU profiles.
Use `--dry-run` to write the resolved veRL configuration before launch.

| Stage | Launcher under `stage1_format_rl/scripts/` |
|---|---|
| 1 | `run_stage1_retrain_batch20.sh` |
| 2 | `run_stage2_base_progress.sh` |
| 3 | `run_stage3_rods_matchtir_v1.sh` |

The Stage 1 and 2 smoke runs use five prompts with 16 rollouts each, giving
16 trajectories per learner rank. Use `TOOLWEAVE_STAGE1_PROFILE`,
`TOOLWEAVE_STAGE2_PROFILE`, or `TOOLWEAVE_STAGE3_PROFILE` to select a different
profile for the corresponding launcher.

The CLI also accepts a profile directly.

```bash
profile=stage1_format_rl/configs/layers/profiles/stage3_vllm_5x48.yaml
python -m stage1_format_rl.infrastructure.cli --profile "$profile" resolve
ALLOW_RODS_MATCHTIR_STAGE3_TRAINING=1 \
  python -m stage1_format_rl.infrastructure.cli --profile "$profile" launch --execute
```

Each profile has its own checkpoint directory. The Stage 3 profile writes
boundary seeds and reads validated candidates under
`${TOOLWEAVE_ARTIFACTS_ROOT}/stage3_vllm_5x48_queues`. A separate synthesis
process can use those queue paths.

Historical monolithic YAML files under `stage1_format_rl/configs/` are retained
as reference/qualification snapshots. Their machine paths are environment
resolved, but the portable Stage 3 interface is the layered profile system.
