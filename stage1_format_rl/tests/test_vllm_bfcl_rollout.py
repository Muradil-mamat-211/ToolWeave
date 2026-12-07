import sys
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest
from tensordict import TensorDict
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from stage1_format_rl.infrastructure.assets import validate_assets
from stage1_format_rl.infrastructure.resolver import resolve_profile
from stage1_format_rl.rewards.rods_stage2_progress_reward import compute_score
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.utils.debug import performance
from verl.workers.actor import dp_actor
from verl.workers.reward_manager.bfcl_reward_manager import BFCLRewardManager


def make_tokenizer():
    tokens = ["<pad>", "<eos>", "ab", *sorted(pre_tokenizers.ByteLevel.alphabet())]
    backend = Tokenizer(models.BPE(vocab={token: i for i, token in enumerate(tokens)}, merges=[("a", "b")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    chat_template = (
        "{% for message in messages %}{{ message.role + ': ' + message.content }}"
        "{% if message.role == 'assistant' %}{{ eos_token }}{% endif %}{{ '\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", chat_template=chat_template)


def load_test_tokenizer(tokenizer_name, workspace):
    if tokenizer_name == "byte-level":
        return make_tokenizer()
    model_dir = workspace / "models/Qwen3-4B"
    if not (model_dir / "tokenizer.json").is_file():
        pytest.skip("Qwen3-4B tokenizer fixture is unavailable")
    return AutoTokenizer.from_pretrained(model_dir, local_files_only=True)


@dataclass
class SamplingParams:
    n: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 16
    min_tokens: int = 0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    detokenize: bool = True
    ignore_eos: bool = False
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    logprobs: int | None = None


class ScriptedLLM:
    responses = [
        '<think>Calculate.</think><tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>',
        "<think>I have the result.</think><answer>3</answer>",
        '<think>Calculate again.</think><tool_call>{"name":"add","arguments":{"a":4,"b":5}}</tool_call>',
        "<think>I have the result.</think><answer>9</answer>",
    ]

    def __init__(self, **kwargs):
        self.config = kwargs
        self.batches = []
        self.completions = []
        self.respect_token_limit = True

    def sleep(self, level):
        assert level == 1

    def generate(self, prompts, sampling_params, use_tqdm):
        response = self.responses[len(self.batches)]
        token_ids = (
            self.tokenizer.encode(response, add_special_tokens=False) + [self.tokenizer.eos_token_id]
            if isinstance(response, str)
            else response
        )
        self.batches.append((prompts, sampling_params))
        outputs = []
        completions = []
        for prompt, params in zip(prompts, sampling_params):
            capped = self.respect_token_limit and len(token_ids) > params.max_tokens
            sampled = token_ids[:params.max_tokens] if capped else token_ids
            completion = SimpleNamespace(
                text=self.tokenizer.decode(sampled, skip_special_tokens=True),
                token_ids=sampled,
                finish_reason="length" if capped else "stop",
            )
            completions.append(completion)
            outputs.append(SimpleNamespace(prompt_token_ids=prompt["prompt_token_ids"], outputs=[completion]))
        self.completions.append(completions)
        return outputs


@pytest.fixture
def rollout_class(monkeypatch, envtuning_root):
    stubs = {
        "vllm": SimpleNamespace(LLM=ScriptedLLM, SamplingParams=SamplingParams),
        "vllm.distributed": SimpleNamespace(parallel_state=None),
        "vllm.lora.request": SimpleNamespace(LoRARequest=object),
        "vllm.worker.worker_base": SimpleNamespace(WorkerWrapperBase=object),
        "verl.third_party.vllm": SimpleNamespace(vllm_version="0.8.5.post1"),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(performance, "_get_current_mem_info", lambda: (0, 0, 0, 0))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 5)

    rollout_dir = envtuning_root / "verl/verl/workers/rollout/vllm_rollout"
    parent = "verl.workers.rollout.vllm_rollout"
    for filename in ("vllm_rollout_spmd", "bfcl_rollout"):
        spec = spec_from_file_location(f"{parent}.{filename}", rollout_dir / f"{filename}.py")
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    return module.BFCLVLLMRollout


@pytest.mark.parametrize(
    ("stage", "engine_token_limit", "memory_utilization"),
    [(1, 18192, 0.55), (2, 18192, 0.55), (3, 32768, 0.45)],
)
def test_vllm_profiles_resolve_rollout_and_learner_settings(stage_root, stage, engine_token_limit, memory_utilization):
    resolved = resolve_profile(stage_root / f"configs/layers/profiles/stage{stage}_vllm_5x48.yaml")
    data = resolved.effective_verl["data"]
    actor_rollout_ref = resolved.effective_verl["actor_rollout_ref"]
    rollout = actor_rollout_ref["rollout"]
    use_strict_token_cap = stage == 3
    assert (rollout["name"], rollout["max_model_len"], rollout["max_num_seqs"], rollout["max_num_batched_tokens"]) == (
        "vllm", engine_token_limit, 64, engine_token_limit
    )
    assert rollout["gpu_memory_utilization"] == memory_utilization
    assert data["max_prompt_length"] == 8192
    assert data["max_response_length"] == (24576 if stage == 3 else 10000)
    assert rollout["multi_turn"]["enable"] is True
    assert (resolved.topology.rollout_tp, resolved.topology.rollout_dp) == (1, 5)
    assert resolved.topology.learner_world_size == 5
    assert resolved.topology.cuda_visible_devices["learner"] == "0,1,2,3,4"
    assert resolved.hardware.nodes[0].gpu_memory_gib == 48
    actor = actor_rollout_ref["actor"]
    reference = actor_rollout_ref["ref"]
    assert actor["use_kl_loss"] is True
    assert actor["kl_loss_type"] == "low_var_kl"
    assert actor["kl_loss_coef"] == 0.01
    assert resolved.effective_verl["algorithm"]["use_kl_in_reward"] is False
    assert actor["ulysses_sequence_parallel_size"] == 1
    assert actor["ppo_max_token_len_per_gpu"] == engine_token_limit
    logprob_budget = engine_token_limit if stage == 3 else 4 * engine_token_limit
    assert rollout["log_prob_max_token_len_per_gpu"] == reference["log_prob_max_token_len_per_gpu"] == logprob_budget
    assert actor.get("ppo_enforce_max_token_len", False) is use_strict_token_cap
    assert rollout.get("log_prob_enforce_max_token_len", False) is use_strict_token_cap
    assert reference.get("log_prob_enforce_max_token_len", False) is use_strict_token_cap
    assert data["train_batch_size"] * rollout["n"] % resolved.topology.learner_world_size == 0
    assert actor_rollout_ref["model"]["enable_gradient_checkpointing"] is True
    assert actor_rollout_ref["ref"]["fsdp_config"]["param_offload"] is True
    assert actor_rollout_ref["actor"]["fsdp_config"]["optimizer_offload"] is True


def test_stage1_format_reward_passes_asset_validation(stage_root):
    resolved = resolve_profile(stage_root / "configs/layers/profiles/stage1_vllm_5x48.yaml")
    validate_assets({"format_reward": resolved.assets["format_reward"]})


def stage3_config(stage_root, envtuning_root, overrides=None):
    resolved = resolve_profile(stage_root / "configs/layers/profiles/stage3_vllm_5x48.yaml")
    default = OmegaConf.load(envtuning_root / "verl/verl/trainer/config/ppo_trainer.yaml")
    return OmegaConf.merge(default, resolved.effective_verl, overrides or {})


def make_rollout(rollout_class, stage_root, envtuning_root, overrides=None, tokenizer=None):
    config = stage3_config(stage_root, envtuning_root, overrides).actor_rollout_ref.rollout
    tokenizer = tokenizer or make_tokenizer()
    rollout = rollout_class("test-actor", config, tokenizer, SimpleNamespace(max_position_embeddings=32768))
    rollout.inference_engine.tokenizer = tokenizer
    return rollout


def make_prompts(rollout, questions, ground_truth, involved_classes=(), validate=False):
    tokenizer = rollout.processing_class
    config = rollout.config
    messages = [{"role": "user", "content": questions[0]}]
    token_ids = tokenizer.apply_chat_template(
        messages, tools=None, add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    input_ids = torch.tensor([token_ids])
    kwargs = {
        "id": "multi_turn_base_0",
        "initial_config": "{}",
        "involved_classes": list(involved_classes),
        "ground_truth": ground_truth,
        "processed_question": questions[1:],
        "question": questions,
    }
    return DataProto(
        batch=TensorDict({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}, batch_size=1),
        non_tensor_batch={
            "raw_prompt": np.array([messages], dtype=object),
            "interaction_kwargs": np.array([kwargs], dtype=object),
            "data_source": np.array(["bfcl"], dtype=object),
        },
        meta_info={"validate": validate, "do_sample": config.val_kwargs.do_sample if validate else config.do_sample},
    )


@pytest.mark.parametrize(("validate", "tokenizer_name"), [(False, "byte-level"), (True, "byte-level"), (True, "qwen3")])
def test_vllm_bfcl_generates_through_tool_feedback_and_next_query(rollout_class, stage_root, envtuning_root, workspace, validate, tokenizer_name):
    tokenizer = load_test_tokenizer(tokenizer_name, workspace)
    rollout = make_rollout(rollout_class, stage_root, envtuning_root, tokenizer=tokenizer)
    config = rollout.config
    engine = rollout.inference_engine
    assert (engine.config["max_model_len"], engine.config["max_num_seqs"], engine.config["max_num_batched_tokens"]) == (
        32768, 64, 32768
    )
    assert engine.config["gpu_memory_utilization"] == 0.45
    prompts = make_prompts(
        rollout,
        ["Add one and two.", "Add four and five."],
        [["add(a=1,b=2)"], ["add(a=4,b=5)"]],
        involved_classes=["MathAPI"],
        validate=validate,
    )
    result = rollout.generate_sequences(prompts)

    expected_size = 1 if validate else 16
    assert len(result) == expected_size
    assert [len(inputs) for inputs, _ in engine.batches] == [expected_size] * 4
    initial_prompt_length = prompts.batch["input_ids"].size(1)
    trajectory_limit = config.prompt_length + config.response_length
    for inputs, params in engine.batches:
        for prompt, sampling in zip(inputs, params):
            assert sampling.temperature == (0 if validate else 1.0)
            assert (sampling.top_k, sampling.top_p, sampling.n) == (-1, 1.0, 1)
            prompt_length = len(prompt["prompt_token_ids"])
            used_response_tokens = prompt_length - initial_prompt_length
            assert sampling.max_tokens == min(
                config.response_length - used_response_tokens, trajectory_limit - prompt_length
            )
    batch_text = [
        tokenizer.decode(inputs[0]["prompt_token_ids"])
        for inputs, _ in engine.batches
    ]
    assert "Execution results" in batch_text[1]
    assert "Add four and five." in batch_text[2]
    assert len(rollout.interaction._instance_dict) == 0

    response_mask = result.batch["loss_mask"][:, -config.response_length:]
    for index, trajectory in enumerate(result.non_tensor_batch["matchtir_provenance"]):
        assert result.non_tensor_batch["reward_scores"][index]["user_turn_rewards"] == [-1.0, 1.0, -1.0, 1.0]
        assert trajectory["rollout_offset"] == index
        steps = trajectory["policy_steps"]
        assert [step["user_turn_id"] for step in steps] == [0, 0, 1, 1]
        assert [step["runtime_interaction_index"] for step in steps] == [0, 1, 0, 1]
        actor_tokens = torch.zeros_like(response_mask[index])
        unpadded_ids = result.batch["input_ids"][index][result.batch["attention_mask"][index].bool()].tolist()
        for turn, step in enumerate(steps):
            assert step["actor_span_reliable"]
            span = step["actor_span"]
            actor_tokens[span["start"]:span["end"]] = 1
            sampled = engine.completions[turn][index].token_ids
            assert result.batch["responses"][index, span["start"]:span["end"]].tolist() == sampled
            assert unpadded_ids[:initial_prompt_length + span["start"]] == engine.batches[turn][0][index]["prompt_token_ids"]
            if turn < len(steps) - 1:
                feedback_start = unpadded_ids[initial_prompt_length + span["end"]]
                assert sampled[-1] == tokenizer.eos_token_id and feedback_start != tokenizer.eos_token_id
        assert torch.equal(response_mask[index], actor_tokens)


def score_retained_actions(rollout, result, ground_truth):
    result.non_tensor_batch["data_source"] = np.array(["bfcl"], dtype=object)
    result.non_tensor_batch["reward_model"] = np.array([{"ground_truth": ground_truth}], dtype=object)
    manager = BFCLRewardManager(rollout.processing_class, num_examine=0, compute_score=compute_score)
    return manager(result, return_dict=True)


def test_stage3_full_length_rollout_reaches_the_actor_update(rollout_class, stage_root, envtuning_root, monkeypatch):
    overrides = {"actor_rollout_ref": {"rollout": {"n": 1}}}
    rollout = make_rollout(rollout_class, stage_root, envtuning_root, overrides)
    config = stage3_config(stage_root, envtuning_root, overrides).actor_rollout_ref
    tokenizer = rollout.processing_class
    question = "Clarification needed."
    initial_prompt = make_prompts(rollout, [question], [[]])
    prompt_padding = config.rollout.prompt_length - initial_prompt.batch["input_ids"].size(1)
    prompts = make_prompts(rollout, [question + "x" * prompt_padding], [[]])
    assert prompts.batch["input_ids"].size(1) == 8192

    reasoning = "<think>Information is missing. "
    answer = "</think><answer>Please clarify.</answer>"
    completion_size = len(tokenizer.encode(reasoning + answer, add_special_tokens=False)) + 1
    rollout.inference_engine.responses = [reasoning + "x" * (24576 - completion_size) + answer]
    result = rollout.generate_sequences(prompts)
    assert result.batch["responses"].shape == (1, 24576)
    assert result.batch["attention_mask"].sum().item() == 32768
    assert result.non_tensor_batch["reward_scores"][0]["user_turn_rewards"] == [1.0]
    completion = rollout.inference_engine.completions[0][0]
    assert result.batch["responses"][0].tolist() == completion.token_ids
    assert result.batch["loss_mask"][0, -24576:].all()

    actor = object.__new__(dp_actor.DataParallelPPOActor)
    actor.config = config.actor
    actor.ulysses_sequence_parallel_size = config.actor.ulysses_sequence_parallel_size
    actor.actor_module = torch.nn.Linear(1, 1, bias=False)
    actor.actor_module.weight.detach().fill_(-1)
    actor.actor_optimizer = torch.optim.AdamW(actor.actor_module.parameters(), lr=config.actor.optim.lr)
    monkeypatch.setattr(dp_actor, "get_device_id", lambda: "cpu")
    forward_lengths = []

    def forward(micro_batch, temperature, calculate_entropy):
        forward_lengths.append(int(micro_batch["attention_mask"].sum()))
        assert torch.equal(micro_batch["input_ids"], result.batch["input_ids"])
        log_probs = actor.actor_module.weight.expand_as(micro_batch["responses"])
        return torch.zeros_like(log_probs), log_probs

    actor._forward_micro_batch = forward
    result.meta_info.update(temperature=1.0, multi_turn=True)
    for name, settings in (("old_log_probs", config.rollout), ("ref_log_prob", config.ref)):
        result.meta_info.update(
            micro_batch_size=settings.log_prob_micro_batch_size_per_gpu,
            max_token_len=settings.log_prob_max_token_len_per_gpu,
            use_dynamic_bsz=settings.log_prob_use_dynamic_bsz,
            enforce_max_token_len=settings.log_prob_enforce_max_token_len,
        )
        log_probs, _ = actor.compute_log_prob(result, calculate_entropy=name == "old_log_probs")
        result.batch[name] = log_probs
    result.batch["advantages"] = torch.ones_like(result.batch["old_log_probs"])
    metrics = actor.update_policy(result)

    assert forward_lengths == [32768, 32768, 32768]
    assert metrics["actor/grad_norm"][0] > 0
    assert actor.actor_module.weight.item() > -1


@pytest.mark.parametrize("respect_token_limit", [True, False])
def test_vllm_caps_cumulative_response_before_scoring(rollout_class, stage_root, envtuning_root, respect_token_limit):
    rollout = make_rollout(rollout_class, stage_root, envtuning_root, {"data": {"max_response_length": 105}})
    engine = rollout.inference_engine
    engine.responses = [
        "<think>Information missing.</think><answer>Clarify first.</answer>",
        "<think>More information is missing.</think><answer>Clarify again.</answer>",
    ]
    engine.respect_token_limit = respect_token_limit
    prompts = make_prompts(rollout, ["First question.", "Second question."], [[], []], validate=True)
    result = rollout.generate_sequences(prompts)

    assert len(engine.batches) == 2
    second_inputs, second_params = engine.batches[1]
    used_response_budget = len(second_inputs[0]["prompt_token_ids"]) - prompts.batch["input_ids"].size(1)
    assert 0 < second_params[0].max_tokens == 105 - used_response_budget
    assert second_params[0].max_tokens < len(engine.tokenizer.encode(engine.responses[1]))
    scores = result.non_tensor_batch["reward_scores"][0]
    assert scores["user_turn_rewards"] == [1.0]
    assert len(result.non_tensor_batch["matchtir_provenance"][0]["policy_steps"]) == 1
    actor_mask = result.batch["loss_mask"][0, -105:].bool()
    assert result.batch["responses"][0, actor_mask].tolist() == engine.completions[0][0].token_ids
    reward = score_retained_actions(rollout, result, [[], []])
    assert reward["reward_extra_info"]["progress"] == [0.5]
    assert reward["reward_tensor"][0].nonzero().flatten().tolist() == [actor_mask.nonzero()[-1].item()]


def test_vllm_can_return_an_empty_policy_response_without_reward_or_nan(rollout_class, stage_root, envtuning_root):
    rollout = make_rollout(rollout_class, stage_root, envtuning_root, {"data": {"max_response_length": 4}})
    rollout.inference_engine.responses = ["<think>Information missing.</think><answer>Please clarify.</answer>"]
    prompts = make_prompts(rollout, ["Clarification needed."], [[]], validate=True)
    result = rollout.generate_sequences(prompts)
    assert result.non_tensor_batch["reward_scores"][0]["user_turn_rewards"] == []
    assert result.non_tensor_batch["matchtir_provenance"][0]["policy_steps"] == []
    assert result.batch["input_ids"][0, result.batch["attention_mask"][0].bool()].tolist() == prompts.batch["input_ids"][0].tolist()

    reward = score_retained_actions(rollout, result, [[]])
    assert reward["reward_extra_info"]["progress"] == [0.0]
    assert not reward["reward_tensor"].any()
    actor_mask = result.batch["loss_mask"][:, -4:]
    loss = agg_loss(torch.ones_like(actor_mask, dtype=torch.float32), actor_mask, "seq-mean-token-mean")
    assert loss.item() == 0.0
    mixed_mask = torch.cat([actor_mask, torch.ones_like(actor_mask)])
    mixed_loss = agg_loss(torch.ones_like(mixed_mask, dtype=torch.float32), mixed_mask, "seq-mean-token-mean")
    assert mixed_loss.item() == 0.5


@pytest.mark.parametrize("max_assistant_turns", [1, 2])
def test_vllm_scores_the_last_permitted_assistant_turn(rollout_class, stage_root, envtuning_root, max_assistant_turns):
    rollout = make_rollout(
        rollout_class, stage_root, envtuning_root,
        {"actor_rollout_ref": {"rollout": {"multi_turn": {"max_assistant_turns": max_assistant_turns}}}},
    )
    rollout.inference_engine.responses = ["<think>Information missing.</think><answer>Please clarify.</answer>"]
    result = rollout.generate_sequences(make_prompts(rollout, ["Clarification needed."], [[]], validate=True))
    assert result.non_tensor_batch["reward_scores"][0]["user_turn_rewards"] == [1.0]
    assert len(rollout.inference_engine.batches) == 1


@pytest.mark.parametrize("tokenizer_name", ["byte-level", "qwen3"])
def test_vllm_old_logprobs_consume_exact_sampled_ids(rollout_class, stage_root, envtuning_root, workspace, monkeypatch, tokenizer_name):
    tokenizer = load_test_tokenizer(tokenizer_name, workspace)
    rollout = make_rollout(rollout_class, stage_root, envtuning_root, tokenizer=tokenizer)
    completion = "<think>ab</think><answer>Please clarify.</answer>"
    canonical = tokenizer.encode(completion, add_special_tokens=False)
    merged_id = tokenizer.convert_tokens_to_ids("ab")
    index = canonical.index(merged_id)
    sampled = canonical[:index] + tokenizer.convert_tokens_to_ids(["a", "b"]) + canonical[index + 1:]
    sampled.append(tokenizer.eos_token_id)
    assert tokenizer.decode(sampled, skip_special_tokens=True) == completion
    assert tokenizer.encode(completion, add_special_tokens=False) != sampled[:-1]

    rollout.config.response_length = len(sampled)
    rollout.inference_engine.responses = [sampled]
    result = rollout.generate_sequences(make_prompts(rollout, ["Clarification needed."], [[]], validate=True))
    assert result.non_tensor_batch["reward_scores"][0]["user_turn_rewards"] == [1.0]
    actor_mask = result.batch["loss_mask"][0, -len(sampled):].bool()
    assert actor_mask.all()
    assert result.batch["responses"][0, actor_mask].tolist() == sampled

    # Exercise the old-policy forward and unpadding path with CPU padding
    # utilities and a policy that records the ids it received.
    def unpad_input(values, mask):
        indices = mask.flatten().nonzero(as_tuple=True)[0]
        return values.flatten(0, 1)[indices], indices, None

    def pad_input(hidden_states, indices, batch, seqlen):
        padded = hidden_states.new_zeros((batch * seqlen, hidden_states.size(-1)))
        padded[indices] = hidden_states
        return padded.view(batch, seqlen, -1)

    monkeypatch.setattr(dp_actor, "unpad_input", unpad_input, raising=False)
    monkeypatch.setattr(dp_actor, "pad_input", pad_input, raising=False)
    monkeypatch.setattr(dp_actor, "index_first_axis", lambda values, indices: values[indices], raising=False)
    monkeypatch.setattr(dp_actor, "rearrange", lambda values, pattern: values.flatten(0, 1), raising=False)

    class RecordingPolicy(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            self.seen_ids = input_ids.clone()
            next_ids = input_ids.roll(shifts=-1, dims=-1)
            return SimpleNamespace(log_probs=-next_ids.float() / 1000, entropy=torch.zeros_like(next_ids, dtype=torch.float))

    actor = object.__new__(dp_actor.DataParallelPPOActor)
    actor.actor_module = RecordingPolicy()
    actor.device_name = "cpu"
    actor.use_remove_padding = actor.use_fused_kernels = True
    actor.use_ulysses_sp = False
    actor.ulysses_sequence_parallel_size = 1
    result.meta_info.update(micro_batch_size=1, max_token_len=65536, use_dynamic_bsz=True, temperature=1.0)
    old_log_probs, _ = actor.compute_log_prob(result, calculate_entropy=True)
    first_prompts, _ = rollout.inference_engine.batches[0]
    assert actor.actor_module.seen_ids[0].tolist() == first_prompts[0]["prompt_token_ids"] + sampled
    assert torch.allclose(old_log_probs[0, actor_mask], -torch.tensor(sampled, dtype=torch.float) / 1000)
