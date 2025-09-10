import torch
from torch.utils.data import Dataset, DataLoader
from .loss import next_step_loss

def train(
    loader: DataLoader,
    model, 
    steps: int = 10_000,
    lr: float = 3e-4,
    clip_grad: float = 1.0,
    device: str = "cuda",
):
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)

    
    for step in range(steps):
        for batch_in, batch_tgt in loader:
            batch_in = batch_in.to(device)   
            batch_tgt = batch_tgt.to(device)
            

            pred = model.forward(batch_in)   # returns next-step Batch
            loss = next_step_loss(pred, batch_tgt)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            opt.step()

            if step % 5 == 0:
                print(f"step {step} | loss {loss.item():.4f}")

    return model