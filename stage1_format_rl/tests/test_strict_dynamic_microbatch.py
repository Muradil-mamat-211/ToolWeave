from __future__ import annotations

import torch
import pytest
from tensordict import TensorDict

from verl import DataProto
from verl.utils.debug import performance
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.workers.actor.dp_actor import DataParallelPPOActor


def _batch(lengths: list[int], padded_length: int) -> TensorDict:
    attention_mask = torch.zeros((len(lengths), padded_length), dtype=torch.long)
    for index, length in enumerate(lengths):
        attention_mask[index, :length] = 1
    trajectory_id = torch.arange(len(lengths), dtype=torch.long).unsqueeze(-1)
    return TensorDict(
        {"attention_mask": attention_mask, "trajectory_id": trajectory_id},
        batch_size=[len(lengths)],
    )


def test_legacy_balancing_can_exceed_nominal_token_target() -> None:
    batch = _batch([12, 11, 10, 9, 8, 7], padded_length=16)

    micro_batches, _ = rearrange_micro_batches(
        batch=batch,
        max_token_len=16,
        same_micro_num_in_dp=False,
    )

    assert max(int(item["attention_mask"].sum()) for item in micro_batches) > 16


def test_strict_dynamic_packing_preserves_rows_and_enforces_cap() -> None:
    batch = _batch([12, 11, 10, 9, 8, 7], padded_length=16)

    micro_batches, partitions = rearrange_micro_batches(
        batch=batch,
        max_token_len=16,
        same_micro_num_in_dp=False,
        enforce_max_token_len=True,
    )

    token_sums = [int(item["attention_mask"].sum()) for item in micro_batches]
    recovered_ids = sorted(
        int(index)
        for item in micro_batches
        for index in item["trajectory_id"].flatten().tolist()
    )
    assert max(token_sums) <= 16
    assert recovered_ids == list(range(6))
    assert sorted(index for partition in partitions for index in partition) == list(range(6))


def test_strict_dynamic_packing_uses_effective_not_padded_length() -> None:
    batch = _batch([12, 3], padded_length=17)

    micro_batches, _ = rearrange_micro_batches(
        batch=batch,
        max_token_len=12,
        same_micro_num_in_dp=False,
        enforce_max_token_len=True,
    )

    assert max(int(item["attention_mask"].sum()) for item in micro_batches) <= 12


def test_strict_dynamic_packing_fails_if_one_trajectory_exceeds_cap() -> None:
    batch = _batch([17, 3], padded_length=17)

    try:
        rearrange_micro_batches(
            batch=batch,
            max_token_len=16,
            same_micro_num_in_dp=False,
            enforce_max_token_len=True,
        )
    except ValueError as error:
        assert "single trajectory exceeds" in str(error)
    else:
        raise AssertionError("oversized trajectory must fail closed")


def test_logprob_strict_batching_preserves_order_under_stage3_token_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(performance, "_get_current_mem_info", lambda: (0, 0, 0, 0))
    lengths = [18000, 20000, 19000]
    batch = _batch(lengths, padded_length=32768)
    batch["input_ids"] = batch["trajectory_id"].expand(-1, 32768)
    batch["position_ids"] = torch.arange(32768).expand(len(lengths), -1)
    batch["responses"] = batch["input_ids"][:, -24576:]
    data = DataProto(
        batch=batch,
        meta_info={
            "micro_batch_size": 1,
            "max_token_len": 32768,
            "use_dynamic_bsz": True,
            "enforce_max_token_len": True,
            "temperature": 1.0,
        },
    )
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Identity()
    actor.ulysses_sequence_parallel_size = 1
    microbatch_lengths = []

    def forward(micro_batch, temperature, calculate_entropy):
        microbatch_lengths.append(int(micro_batch["attention_mask"].sum()))
        return None, micro_batch["responses"].float()

    actor._forward_micro_batch = forward
    log_probs, _ = actor.compute_log_prob(data)

    assert sorted(microbatch_lengths) == sorted(lengths)
    assert torch.equal(log_probs, batch["responses"].float())
