# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""vLLM generation for ToolWeave's text-based BFCL interaction."""

import asyncio
import logging
from copy import deepcopy

import torch
from vllm import SamplingParams

from verl import DataProto
from verl.utils.debug import GPUMemoryLogger
from verl.workers.rollout.multi_turn import MultiTurnRolloutMixin
from verl.workers.rollout.schemas import BASE_CHAT_HISTORY
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout

logger = logging.getLogger(__name__)


class BFCLVLLMRollout(MultiTurnRolloutMixin, vLLMRollout):
    _generation_context_reserve = 0

    def __init__(self, model_path, config, tokenizer, model_hf_config, **kwargs):
        if config.tensor_model_parallel_size != 1:
            raise ValueError("BFCL vLLM rollout requires tensor_model_parallel_size=1")
        if config.multi_turn.tool_config_path or not config.multi_turn.interaction_config_path:
            raise ValueError("BFCL vLLM rollout requires an interaction config and no native tool config")
        if config.multi_turn.use_inference_chat_template:
            raise ValueError("BFCL vLLM rollout requires use_inference_chat_template=false to preserve sampled token history")
        if kwargs.get("lora_kwargs"):
            raise ValueError("BFCL vLLM rollout requires a full-weight actor")
        if config.max_model_len is None:
            config = deepcopy(config)
            config.max_model_len = config.prompt_length + config.response_length

        self.interaction = self._initialize_interaction(config)
        self.processing_class = tokenizer
        # Identify the template's closing delimiter without re-encoding any
        # sampled assistant content. It is only needed before another user turn.
        probe = "Assistant message."
        rendered = tokenizer.apply_chat_template(
            [*BASE_CHAT_HISTORY, {"role": "assistant", "content": probe}],
            tokenize=False,
            add_generation_prompt=False,
        )
        _, marker, suffix = rendered.rpartition(probe)
        if not marker:
            raise ValueError("The BFCL vLLM chat template must render assistant message content")
        self._assistant_suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
        self._tp_rank = 0
        self._tool_schemas = None
        self._tool_map = {}
        self._function_call_parser = None
        super().__init__(
            model_path,
            config,
            tokenizer,
            model_hf_config,
            max_num_seqs=config.get("max_num_seqs"),
            **kwargs,
        )

    def _multi_turn_sampling_defaults(self) -> dict:
        return {
            key: self.config[key]
            for key in self.config
            if hasattr(self.sampling_params, key)
        }

    async def _generate_requests(self, requests, do_sample, is_validate, **kwargs):
        loop = asyncio.get_running_loop()
        pending = []

        def generate_pending_turns():
            batch = pending.copy()
            pending.clear()
            try:
                outputs = self.inference_engine.generate(
                    [{"prompt_token_ids": token_ids} for token_ids, _, _ in batch],
                    sampling_params=[params for _, params, _ in batch],
                    use_tqdm=False,
                )
                if len(outputs) != len(batch):
                    raise RuntimeError("vLLM returned an unexpected number of BFCL completions")
                completions = []
                for (token_ids, _, _), output in zip(batch, outputs):
                    if output.prompt_token_ids != token_ids:
                        raise RuntimeError("vLLM generated from different prompt tokens than the learner trajectory")
                    (completion,) = output.outputs
                    completions.append({
                        "text": completion.text,
                        "token_ids": list(completion.token_ids),
                        "assistant_suffix_ids": self._assistant_suffix_ids,
                        "meta_info": {"finish_reason": {"type": completion.finish_reason}},
                    })
            except Exception as exc:
                for _, _, future in batch:
                    if not future.done():
                        future.set_exception(exc)
                return
            for (_, _, future), completion in zip(batch, completions):
                if not future.done():
                    future.set_result(completion)

        async def generate_turn(prompt_ids, max_tokens, sampling_params, image_data=None):
            params = sampling_params.copy()
            params.pop("max_new_tokens", None)
            min_tokens = params.pop("min_new_tokens", params.get("min_tokens", 0))
            params.update(n=1, max_tokens=max_tokens, min_tokens=min(min_tokens, max_tokens), detokenize=True)
            future = loop.create_future()
            pending.append((prompt_ids.copy(), SamplingParams(**params), future))
            # Collect turns ready on the same event-loop iteration. vLLM schedules
            # the resulting requests under its per-replica token and sequence caps.
            if len(pending) == 1:
                loop.call_soon(generate_pending_turns)
            return await future

        async def run_request(request):
            if any(request.multi_modal_data.values()):
                raise ValueError("BFCL vLLM rollout expects text-only requests")
            try:
                return await self._async_rollout_a_request(
                    request, do_sample, is_validate, engine_call=generate_turn, **kwargs
                )
            finally:
                if request.interaction_kwargs:
                    await self.interaction.finalize_interaction(request.request_id)

        return await asyncio.gather(*(run_request(request) for request in requests))

    @GPUMemoryLogger(role="BFCL vLLM rollout", logger=logger)
    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        is_validate = prompts.meta_info.get("validate", False)
        do_sample = prompts.meta_info.get("do_sample", self.config.get("do_sample", True))
        requests = self._preprocess_prompt_to_async_rollout_requests(prompts, n=1 if is_validate else self.config.n)
        # gather preserves prompt and rollout-offset order for the learner.
        completed = asyncio.run(self._generate_requests(requests, do_sample, is_validate, **kwargs))
        return self._pack_multi_turn_requests(completed, prompts.batch["input_ids"].device)
