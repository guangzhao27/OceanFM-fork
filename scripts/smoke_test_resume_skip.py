"""CPU smoke test for `_loader_skipping` (resume without replaying an epoch).

Checks that, for the epoch being resumed, the skipped loader yields EXACTLY the
batches the uninterrupted epoch would have yielded after the first k — for the
DistributedSampler path used in production (shuffled, seeded per epoch) and for
the non-distributed SequentialSampler path — and that skipping a whole epoch
yields nothing. No process group is needed: DistributedSampler accepts explicit
num_replicas/rank.

    python scripts/smoke_test_resume_skip.py
"""
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train.aurora_train import _loader_skipping  # noqa: E402


def batches(loader):
    return [b[0].tolist() for b in loader]


def check(name, make_loader, epoch, k):
    full = make_loader()
    if hasattr(full.sampler, "set_epoch"):
        full.sampler.set_epoch(epoch)
    ref = batches(full)
    res = make_loader()
    if hasattr(res.sampler, "set_epoch"):
        res.sampler.set_epoch(epoch)
    got = batches(_loader_skipping(res, k))
    assert got == ref[k:], f"{name}: mismatch at k={k}\n ref[k:]={ref[k:][:3]}\n got={got[:3]}"
    print(f"ok  {name:34s} epoch={epoch} k={k:2d}  {len(got)}/{len(ref)} batches")


ds = TensorDataset(torch.arange(103))
for rank in (0, 1):
    mk = lambda r=rank: DataLoader(ds, batch_size=4, collate_fn=None,
                                   sampler=DistributedSampler(ds, num_replicas=2, rank=r,
                                                              shuffle=True, seed=0))
    for epoch in (0, 3):
        for k in (0, 1, 7, 12):
            check(f"DistributedSampler rank{rank}", mk, epoch, k)
    n = len(mk())
    check(f"DistributedSampler rank{rank} full-skip", mk, 2, n)
seq = lambda: DataLoader(ds, batch_size=4)
for k in (0, 5, 26):
    check("SequentialSampler", seq, 0, k)
# a different epoch must give a different order (else skip-exactness is vacuous)
a = mk(); a.sampler.set_epoch(0); b = mk(); b.sampler.set_epoch(1)
assert batches(a) != batches(b), "epochs produce identical order; test is vacuous"
print("ALL PASS")
