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
from transformers import PreTrainedTokenizerFast

from stage1_format_rl.infrastructure.resolver import resolve_profile
from verl import DataProto
from verl.utils.debug import performance


def make_tokenizer():
    tokens = ["<pad>", *pre_tokenizers.ByteLevel.alphabet()]
    backend = Tokenizer(models.BPE(vocab={token: i for i, token in enumerate(tokens)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    chat_template = (
        "{% for message in messages %}{{ message.role + ': ' + message.content + '\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", chat_template=chat_template)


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

    def sleep(self, level):
        assert level == 1

    def generate(self, prompts, sampling_params, use_tqdm):
        text = self.responses[len(self.batches)]
        self.batches.append((prompts, sampling_params))
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=text, finish_reason="stop")])
            for _ in prompts
        ]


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
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)

    rollout_dir = envtuning_root / "verl/verl/workers/rollout/vllm_rollout"
    parent = "verl.workers.rollout.vllm_rollout"
    for filename in ("vllm_rollout_spmd", "bfcl_rollout"):
        spec = spec_from_file_location(f"{parent}.{filename}", rollout_dir / f"{filename}.py")
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    return module.BFCLVLLMRollout


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_vllm_profiles_resolve_rollout_and_learner_settings(stage_root, stage):
    resolved = resolve_profile(stage_root / f"configs/layers/profiles/stage{stage}_vllm_4x48.yaml")
    actor_rollout_ref = resolved.effective_verl["actor_rollout_ref"]
    rollout = actor_rollout_ref["rollout"]
    assert (rollout["name"], rollout["max_model_len"], rollout["max_num_seqs"], rollout["max_num_batched_tokens"]) == (
        "vllm", 18192, 64, 18192
    )
    assert rollout["multi_turn"]["enable"] is True
    assert (resolved.topology.rollout_tp, resolved.topology.rollout_dp) == (1, 4)
    assert resolved.topology.learner_world_size == 4
    assert resolved.topology.cuda_visible_devices["learner"] == "0,1,2,3"
    assert resolved.hardware.nodes[0].gpu_memory_gib == 48
    assert actor_rollout_ref["model"]["enable_gradient_checkpointing"] is True
    assert actor_rollout_ref["ref"]["fsdp_config"]["param_offload"] is True
    assert actor_rollout_ref["actor"]["fsdp_config"]["optimizer_offload"] is True


@pytest.mark.parametrize("validate", [False, True])
def test_vllm_bfcl_generates_through_tool_feedback_and_next_query(rollout_class, stage_root, envtuning_root, validate):
    resolved = resolve_profile(stage_root / "configs/layers/profiles/stage3_vllm_4x48.yaml")
    default = OmegaConf.load(envtuning_root / "verl/verl/trainer/config/ppo_trainer.yaml")
    config = OmegaConf.merge(default, resolved.effective_verl).actor_rollout_ref.rollout
    tokenizer = make_tokenizer()
    rollout = rollout_class("test-actor", config, tokenizer, SimpleNamespace(max_position_embeddings=32768))
    engine = rollout.inference_engine
    assert (engine.config["max_model_len"], engine.config["max_num_seqs"], engine.config["max_num_batched_tokens"]) == (
        18192, 64, 18192
    )

    messages = [{"role": "user", "content": "Add one and two."}]
    token_ids = tokenizer.apply_chat_template(
        messages, tools=None, add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    input_ids = torch.tensor([token_ids])
    kwargs = {
        "id": "multi_turn_base_0",
        "initial_config": "{}",
        "involved_classes": ["MathAPI"],
        "ground_truth": [["add(a=1,b=2)"], ["add(a=4,b=5)"]],
        "processed_question": ["Add four and five."],
        "question": ["Add one and two.", "Add four and five."],
    }
    prompts = DataProto(
        batch=TensorDict({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}, batch_size=1),
        non_tensor_batch={
            "raw_prompt": np.array([messages], dtype=object),
            "interaction_kwargs": np.array([kwargs], dtype=object),
            "data_source": np.array(["bfcl"], dtype=object),
        },
        meta_info={"validate": validate, "do_sample": config.val_kwargs.do_sample if validate else config.do_sample},
    )
    result = rollout.generate_sequences(prompts)

    expected_size = 1 if validate else 16
    assert len(result) == expected_size
    assert [len(inputs) for inputs, _ in engine.batches] == [expected_size] * 4
    for inputs, params in engine.batches:
        for prompt, sampling in zip(inputs, params):
            assert sampling.temperature == (0 if validate else 1.0)
            assert (sampling.top_k, sampling.top_p, sampling.n) == (-1, 1.0, 1)
            assert sampling.max_tokens == min(10000, 18192 - len(prompt["prompt_token_ids"]) - 1)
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
        for step in steps:
            assert step["actor_span_reliable"]
            span = step["actor_span"]
            actor_tokens[span["start"]:span["end"]] = 1
        assert torch.equal(response_mask[index], actor_tokens)
