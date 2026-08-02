from __future__ import annotations

import torch

from src.train import aurora_train


class FakeBatch:
    def __init__(self):
        self.surf_vars = {}
        self.atmos_vars = {}

    def to(self, device):
        return self


class FakeDSEngineForStep:
    def __init__(self):
        self.local_rank = 0
        self.global_steps = 0
        self.backward_calls = 0
        self.step_calls = 0

    def __call__(self, batch_in):
        return "fake_pred"

    def backward(self, loss):
        self.backward_calls += 1

    def step(self):
        self.step_calls += 1
        # Simulate DeepSpeed only advancing the optimizer step once gradient
        # accumulation boundary is reached.
        self.global_steps += 1


def test_train_step_deepspeed_branch_returns_two_tuple(monkeypatch):
    ds_engine = FakeDSEngineForStep()

    monkeypatch.setattr(
        aurora_train,
        "next_step_loss",
        lambda pred, tgt, exclude_vars=None: torch.tensor(1.0),
    )

    result = aurora_train.train_step(
        model=None,
        opt=None,
        batch_in=FakeBatch(),
        batch_tgt=FakeBatch(),
        clip_grad=1.0,
        device="cpu",
        use_bf16=False,
        ds_engine=ds_engine,
    )

    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2

    loss, did_optimizer_step = result
    assert isinstance(loss, torch.Tensor)
    assert did_optimizer_step is True
    assert ds_engine.backward_calls == 1
    assert ds_engine.step_calls == 1


def test_train_step_deepspeed_branch_reports_no_step_when_accumulating(monkeypatch):
    class NonAdvancingDSEngine(FakeDSEngineForStep):
        def step(self):
            # Simulate a gradient-accumulation microbatch: DeepSpeed's internal
            # step() is called every microbatch, but global_steps only
            # advances on the accumulation boundary.
            self.step_calls += 1

    ds_engine = NonAdvancingDSEngine()

    monkeypatch.setattr(
        aurora_train,
        "next_step_loss",
        lambda pred, tgt, exclude_vars=None: torch.tensor(1.0),
    )

    result = aurora_train.train_step(
        model=None,
        opt=None,
        batch_in=FakeBatch(),
        batch_tgt=FakeBatch(),
        clip_grad=1.0,
        device="cpu",
        use_bf16=False,
        ds_engine=ds_engine,
    )

    assert result is not None
    loss, did_optimizer_step = result
    assert did_optimizer_step is False
