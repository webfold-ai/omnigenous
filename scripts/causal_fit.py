"""Webtrainer single-/multi-process causal next-token AdamW loop."""

import time

import torch
import torch.distributed as dist
import torch.optim as optim
from transformers import get_cosine_schedule_with_warmup


def fit_steps(model, dataloader, args, on_step=None):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        parameters,
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, args.warmup_steps, args.total_steps
    )

    grad_accum_steps = args.total_batch // args.micro_batch
    model.train()

    data = iter(dataloader)
    for step in range(args.total_steps):
        start_time = time.time()
        avg_loss = 0.0
        optimizer.zero_grad()

        for _ in range(grad_accum_steps):
            batch = next(data)
            labels = batch["labels"].to(device=model.device, dtype=torch.int64)

            outputs = model(
                input_ids=labels,
                labels=labels.clone(),
            )

            loss = outputs.loss / grad_accum_steps
            loss.backward()

            avg_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)

        optimizer.step()
        scheduler.step()

        duration = time.time() - start_time

        if on_step is not None:
            on_step(step + 1, avg_loss)
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"step: {step}, "
                f"duration: {duration:.1f}, "
                f"lr: {scheduler.get_last_lr()[0]:.1e}, "
                f"loss: {avg_loss:.4f}"
            )

