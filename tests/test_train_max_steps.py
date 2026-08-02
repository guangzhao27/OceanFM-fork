from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from omegaconf import OmegaConf

from src.train import aurora_train


class FakeLoader:
    def __init__(self, n: int):
        self.n = n

    def __iter__(self):
        for _ in range(self.n):
            yield None, None

    def __len__(self):
        return self.n


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(1.0))


class DummyWandb:
    def __init__(self):
        self.logs: list[tuple[int | None, dict]] = []

    def log(self, payload, step=None):
        self.logs.append((step, dict(payload)))


@dataclass
class FakeDSEngine:
    global_steps: int = 0
    local_rank: int = 0

    def zero_optimization(self):
        return True

    def zero_optimization_stage(self):
        return 2

    def train(self):
        return None

    def save_checkpoint(self, ckpt_dir, tag, client_state):
        if not hasattr(self, "saved"):
            self.saved = []
        self.saved.append((str(tag), dict(client_state)))


def _stub_validate_factory(recorded_steps: list[int]):
    def _validate(*args, **kwargs):
        step = kwargs.get("step")
        if step is not None:
            recorded_steps.append(int(step))
        return {"loss": 1.0, "time": 0.0}

    return _validate


def test_max_steps_none_preserves_epoch_based_behavior(monkeypatch):
    train_loader = FakeLoader(3)
    val_loader = FakeLoader(1)
    model = DummyModel()
    wandb_run = DummyWandb()

    calls = {"train_step": 0}
    val_steps: list[int] = []

    def fake_train_step(**kwargs):
        calls["train_step"] += 1
        return torch.tensor(1.0), True

    monkeypatch.setattr(aurora_train, "train_step", fake_train_step)
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory(val_steps))

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=2,
        max_steps=None,
        val_every=100,
        log_every=1,
        device="cpu",
        wandb_run=wandb_run,
        use_bf16=False,
        ds_train_cfg=None,
        run_name="pytest_max_steps_none",
    )

    assert calls["train_step"] == 6
    assert val_steps == [6]
    assert max(step for step, _ in wandb_run.logs if step is not None) == 6


def test_max_steps_one_completes_exactly_one_optimizer_step(monkeypatch):
    train_loader = FakeLoader(8)
    val_loader = FakeLoader(1)
    model = DummyModel()
    wandb_run = DummyWandb()

    calls = {"train_step": 0}

    def fake_train_step(**kwargs):
        calls["train_step"] += 1
        return torch.tensor(1.0), True

    monkeypatch.setattr(aurora_train, "train_step", fake_train_step)
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory([]))

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=3,
        max_steps=1,
        val_every=50,
        log_every=1,
        device="cpu",
        wandb_run=wandb_run,
        use_bf16=False,
        ds_train_cfg=None,
        run_name="pytest_max_steps_one",
    )

    assert calls["train_step"] == 1
    assert max(step for step, _ in wandb_run.logs if step is not None) == 1


def test_max_steps_five_completes_exactly_five_optimizer_steps(monkeypatch):
    train_loader = FakeLoader(4)
    val_loader = FakeLoader(1)
    model = DummyModel()

    calls = {"train_step": 0}

    def fake_train_step(**kwargs):
        calls["train_step"] += 1
        return torch.tensor(1.0), True

    monkeypatch.setattr(aurora_train, "train_step", fake_train_step)
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory([]))

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=3,
        max_steps=5,
        val_every=100,
        log_every=10,
        device="cpu",
        wandb_run=None,
        use_bf16=False,
        ds_train_cfg=None,
        run_name="pytest_max_steps_five",
    )

    assert calls["train_step"] == 5


def test_resume_starts_from_next_epoch(monkeypatch):
    train_loader = FakeLoader(1)
    val_loader = FakeLoader(1)
    model = DummyModel()

    fake_engine = FakeDSEngine()
    calls = {"train_step": 0}

    def fake_ds_initialize(**kwargs):
        return fake_engine, kwargs["optimizer"], None, None

    def fake_train_step(**kwargs):
        calls["train_step"] += 1
        return torch.tensor(1.0), True

    def fake_load_checkpoint(load_dir, tag, load_optimizer_states=True, load_lr_scheduler_states=True):
        return "/tmp/checkpoint", {
            "epoch": 1,
            "global_step": 1,
            "checkpoint_at_epoch_end": True,
            "batch_idx": 0,
            "best_val_loss": 1.0,
        }

    fake_engine.load_checkpoint = fake_load_checkpoint

    monkeypatch.setattr(aurora_train.deepspeed, "initialize", fake_ds_initialize)
    monkeypatch.setattr(aurora_train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(aurora_train, "train_step", fake_train_step)
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory([]))
    monkeypatch.setattr(aurora_train.os.path, "exists", lambda path: True)

    ds_cfg = OmegaConf.create({"enabled": True, "config": {}})

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=3,
        max_steps=None,
        val_every=100,
        log_every=1,
        wandb_run=None,
        use_bf16=False,
        ds_train_cfg=ds_cfg,
        run_name="pytest_resume_next_epoch",
        resume_checkpoint_path="/tmp/checkpoint",
    )

    assert calls["train_step"] == 1


def test_resume_run_directory_uses_latest_tag(monkeypatch, tmp_path):
    train_loader = FakeLoader(1)
    val_loader = FakeLoader(1)
    model = DummyModel()

    fake_engine = FakeDSEngine()
    called = {"load_dir": None, "tag": None}

    def fake_ds_initialize(**kwargs):
        return fake_engine, kwargs["optimizer"], None, None

    ckpt_root = tmp_path / "run_ckpt"
    ckpt_root.mkdir()
    (ckpt_root / "global_step2000").mkdir()
    (ckpt_root / "latest").write_text("global_step2000\n", encoding="utf-8")

    def fake_load_checkpoint(load_dir, tag, load_optimizer_states=True, load_lr_scheduler_states=True):
        called["load_dir"] = load_dir
        called["tag"] = tag
        return str(ckpt_root / "global_step2000"), {
            "epoch": 0,
            "global_step": 2000,
            "best_val_loss": 1.0,
        }

    fake_engine.load_checkpoint = fake_load_checkpoint

    monkeypatch.setattr(aurora_train.deepspeed, "initialize", fake_ds_initialize)
    monkeypatch.setattr(aurora_train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(aurora_train, "train_step", lambda **kwargs: (torch.tensor(1.0), True))
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory([]))

    ds_cfg = OmegaConf.create({"enabled": True, "config": {}})

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=1,
        max_steps=None,
        val_every=100,
        log_every=10,
        wandb_run=None,
        use_bf16=False,
        ds_train_cfg=ds_cfg,
        run_name="pytest_resume_run_dir_latest",
        resume_checkpoint_path=str(ckpt_root),
    )

    assert called["load_dir"] == str(ckpt_root)
    assert called["tag"] == "global_step2000"


def test_resume_without_batch_metadata_restarts_same_epoch(monkeypatch):
    train_loader = FakeLoader(1)
    val_loader = FakeLoader(1)
    model = DummyModel()

    fake_engine = FakeDSEngine()
    calls = {"train_step": 0}

    def fake_ds_initialize(**kwargs):
        return fake_engine, kwargs["optimizer"], None, None

    def fake_train_step(**kwargs):
        calls["train_step"] += 1
        return torch.tensor(1.0), True

    def fake_load_checkpoint(load_dir, tag, load_optimizer_states=True, load_lr_scheduler_states=True):
        # Older checkpoints may only have epoch/global_step and no batch position.
        return "/tmp/checkpoint", {
            "epoch": 0,
            "global_step": 2000,
            "best_val_loss": 1.0,
        }

    fake_engine.load_checkpoint = fake_load_checkpoint

    monkeypatch.setattr(aurora_train.deepspeed, "initialize", fake_ds_initialize)
    monkeypatch.setattr(aurora_train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(aurora_train, "train_step", fake_train_step)
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory([]))
    monkeypatch.setattr(aurora_train.os.path, "exists", lambda path: True)

    ds_cfg = OmegaConf.create({"enabled": True, "config": {}})

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=2,
        max_steps=None,
        val_every=100,
        log_every=10,
        wandb_run=None,
        use_bf16=False,
        ds_train_cfg=ds_cfg,
        run_name="pytest_resume_same_epoch_without_batch_meta",
        resume_checkpoint_path="/tmp/checkpoint",
    )

    # Should run epoch 0 then epoch 1 (2 train steps total) instead of skipping epoch 0.
    assert calls["train_step"] == 2


def test_resume_with_epoch_end_metadata_starts_next_epoch(monkeypatch):
    train_loader = FakeLoader(1)
    val_loader = FakeLoader(1)
    model = DummyModel()

    fake_engine = FakeDSEngine()
    calls = {"train_step": 0}

    def fake_ds_initialize(**kwargs):
        return fake_engine, kwargs["optimizer"], None, None

    def fake_train_step(**kwargs):
        calls["train_step"] += 1
        return torch.tensor(1.0), True

    def fake_load_checkpoint(load_dir, tag, load_optimizer_states=True, load_lr_scheduler_states=True):
        return "/tmp/checkpoint", {
            "epoch": 0,
            "global_step": 2000,
            "best_val_loss": 1.0,
            "checkpoint_at_epoch_end": True,
            "batch_idx": 0,
        }

    fake_engine.load_checkpoint = fake_load_checkpoint

    monkeypatch.setattr(aurora_train.deepspeed, "initialize", fake_ds_initialize)
    monkeypatch.setattr(aurora_train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(aurora_train, "train_step", fake_train_step)
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory([]))
    monkeypatch.setattr(aurora_train.os.path, "exists", lambda path: True)

    ds_cfg = OmegaConf.create({"enabled": True, "config": {}})

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=2,
        max_steps=None,
        val_every=100,
        log_every=10,
        wandb_run=None,
        use_bf16=False,
        ds_train_cfg=ds_cfg,
        run_name="pytest_resume_next_epoch_with_epoch_end_meta",
        resume_checkpoint_path="/tmp/checkpoint",
    )

    # Should skip completed epoch 0 and run only epoch 1.
    assert calls["train_step"] == 1


def test_resume_uses_explicit_next_epoch_cursor(monkeypatch):
    train_loader = FakeLoader(1)
    val_loader = FakeLoader(1)
    model = DummyModel()

    fake_engine = FakeDSEngine()
    calls = {"train_step": 0}

    def fake_ds_initialize(**kwargs):
        return fake_engine, kwargs["optimizer"], None, None

    def fake_train_step(**kwargs):
        calls["train_step"] += 1
        return torch.tensor(1.0), True

    def fake_load_checkpoint(load_dir, tag, load_optimizer_states=True, load_lr_scheduler_states=True):
        # Explicit cursor means training should resume exactly from epoch 7.
        return "/tmp/checkpoint", {
            "epoch": 6,
            "next_epoch_to_run": 7,
            "global_step": 1234,
            "best_val_loss": 1.0,
        }

    fake_engine.load_checkpoint = fake_load_checkpoint

    monkeypatch.setattr(aurora_train.deepspeed, "initialize", fake_ds_initialize)
    monkeypatch.setattr(aurora_train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(aurora_train, "train_step", fake_train_step)
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory([]))
    monkeypatch.setattr(aurora_train.os.path, "exists", lambda path: True)

    ds_cfg = OmegaConf.create({"enabled": True, "config": {}})

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=10,
        max_steps=None,
        val_every=100,
        log_every=10,
        wandb_run=None,
        use_bf16=False,
        ds_train_cfg=ds_cfg,
        run_name="pytest_resume_explicit_epoch_cursor",
        resume_checkpoint_path="/tmp/checkpoint",
    )

    # epochs=10 with cursor at epoch 7 => run epochs 7,8,9 (3 steps)
    assert calls["train_step"] == 3


def test_max_steps_stops_mid_epoch_and_uses_optimizer_steps_not_microbatches(monkeypatch):
    train_loader = FakeLoader(20)
    val_loader = FakeLoader(1)
    model = DummyModel()

    fake_engine = FakeDSEngine()

    def fake_ds_initialize(**kwargs):
        return fake_engine, kwargs["optimizer"], None, None

    micro = {"count": 0}
    val_steps: list[int] = []

    def fake_train_step(**kwargs):
        micro["count"] += 1
        did_step = (micro["count"] % 2 == 0)
        if did_step:
            fake_engine.global_steps += 1
        return torch.tensor(1.0), did_step

    monkeypatch.setattr(aurora_train.deepspeed, "initialize", fake_ds_initialize)
    monkeypatch.setattr(aurora_train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(aurora_train, "train_step", fake_train_step)
    monkeypatch.setattr(aurora_train, "validate", _stub_validate_factory(val_steps))

    ds_cfg = OmegaConf.create({"enabled": True, "config": {"gradient_accumulation_steps": 2}})

    aurora_train.train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=4,
        max_steps=2,
        val_every=1,
        log_every=1,
        wandb_run=None,
        use_bf16=False,
        ds_train_cfg=ds_cfg,
        run_name="pytest_max_steps_grad_accum",
    )

    # Two optimizer steps with accumulation=2 consumes four microbatches.
    assert micro["count"] == 4
    assert fake_engine.global_steps == 2
    assert val_steps == [1, 2]
    assert any(tag == "final_max_steps_2" for tag, _ in fake_engine.saved)


@pytest.mark.parametrize("bad", [0, -1])
def test_nonpositive_max_steps_rejected(bad):
    with pytest.raises(ValueError, match="training.max_steps"):
        aurora_train.train_with_validation(
            train_loader=FakeLoader(1),
            val_loader=FakeLoader(1),
            model=DummyModel(),
            epochs=1,
            max_steps=bad,
            val_every=1,
            log_every=1,
            device="cpu",
            wandb_run=None,
            use_bf16=False,
            ds_train_cfg=None,
            run_name="pytest_bad_max_steps",
        )
