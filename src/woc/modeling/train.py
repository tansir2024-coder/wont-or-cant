"""Equal-token-budget BF16 LoRA trainer for Qwen3-4B-Instruct-2507 (soft q_ref or hard one-hot)."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from woc.modeling.infer import load_jsonl, option_logits, resolve_option_token_ids
from woc.modeling.prompts import format_prompt
from woc.schema import CANONICAL_STATES, unshuffle_probs

SOFT_GROUPS = frozenset({"IS", "RS", "MS"})
HARD_GROUPS = frozenset({"IH", "RH"})


def truncate_by_token_budget(
    samples: Sequence[dict[str, Any]],
    token_lengths: Sequence[int],
    token_budget: int,
) -> tuple[list[dict[str, Any]], int]:
    """Select complete prefixes sequentially up to `token_budget`."""
    if len(samples) != len(token_lengths):
        raise ValueError("Expected one token length per sample")
    selected: list[dict[str, Any]] = []
    used = 0
    for row, length in zip(samples, token_lengths, strict=True):
        if length <= 0:
            raise ValueError("Token lengths must be positive")
        if used + length > token_budget:
            break
        selected.append(row)
        used += length
    return selected, used


def canonical_target_distribution(row: Mapping[str, Any], group: str) -> list[float]:
    """Return 4-dim target distribution in canonical order (AL, AH, BL, BH)."""
    if group in SOFT_GROUPS:
        return [float(x) for x in row["q_ref"]]
    if group in HARD_GROUPS:
        target = [0.0, 0.0, 0.0, 0.0]
        target[CANONICAL_STATES.index(str(row["true_state"]))] = 1.0
        return target
    raise ValueError(f"Unknown training group: {group!r}")


def _canonical_reorder_indices(option_order: Sequence[str]) -> list[int]:
    """Return indices `idx` such that option_logits[idx] is aligned to CANONICAL_STATES."""
    return [int(i) for i in unshuffle_probs(range(len(CANONICAL_STATES)), option_order)]


def micro_batches(
    num_samples: int, effective_batch_size: int, micro_batch_size: int
) -> Iterator[tuple[int, int, int]]:
    """Yield [start, stop) plus the actual size of this optimizer update."""
    if effective_batch_size <= 0 or micro_batch_size <= 0:
        raise ValueError("Batch sizes must be positive")
    for first in range(0, num_samples, effective_batch_size):
        end = min(first + effective_batch_size, num_samples)
        for start in range(first, end, micro_batch_size):
            yield start, min(start + micro_batch_size, end), end - first


def build_optimizer_param_groups(
    named_parameters: Sequence[tuple[str, Any]],
    *,
    lr: float,
    weight_decay: float = 0.0,
    lora_plus_lr_ratio: float = 1.0,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with optional LoRA+ asymmetric LR on `lora_B` weights."""
    if lr <= 0.0:
        raise ValueError("lr must be positive")
    if lora_plus_lr_ratio <= 0.0:
        raise ValueError("lora_plus_lr_ratio must be positive")

    base_params: list[Any] = []
    lora_b_params: list[Any] = []
    for name, param in named_parameters:
        if not getattr(param, "requires_grad", False):
            continue
        if lora_plus_lr_ratio != 1.0 and "lora_B" in name:
            lora_b_params.append(param)
        else:
            base_params.append(param)

    groups: list[dict[str, Any]] = []
    if base_params:
        groups.append({"params": base_params, "lr": lr, "weight_decay": weight_decay})
    if lora_b_params:
        groups.append(
            {
                "params": lora_b_params,
                "lr": lr * lora_plus_lr_ratio,
                "weight_decay": weight_decay,
            }
        )
    return groups


def cosine_lr_multiplier(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.0,
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio`."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if warmup_steps > 0 and step < warmup_steps:
        return float(step) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


class TailWeightAverager:
    """Float32 tail weight averager (SWA or EMA) for trainable LoRA parameters."""

    def __init__(
        self,
        *,
        total_steps: int,
        start_frac: float = 1.0,
        ema_decay: float | None = None,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if not 0.0 <= start_frac <= 1.0:
            raise ValueError("start_frac must be in [0, 1]")
        if ema_decay is not None and not 0.0 < ema_decay < 1.0:
            raise ValueError("ema_decay must be in (0, 1) when specified")
        self.total_steps = total_steps
        self.start_frac = start_frac
        self.ema_decay = ema_decay
        self.start_step = max(1, math.floor(total_steps * start_frac) + 1)
        self.num_snapshots = 0
        self._averages: dict[str, Any] = {}

    @property
    def enabled(self) -> bool:
        return self.start_frac < 1.0

    def update(self, opt_step: int, named_parameters: Sequence[tuple[str, Any]]) -> bool:
        """Record a snapshot if `opt_step` is in the averaging tail window."""
        if not self.enabled or opt_step < self.start_step:
            return False
        self.num_snapshots += 1
        alpha = (1.0 - self.ema_decay) if self.ema_decay is not None else (1.0 / self.num_snapshots)
        for name, param in named_parameters:
            if not getattr(param, "requires_grad", False):
                continue
            cur = param.detach().float()
            if name not in self._averages:
                self._averages[name] = cur.clone()
            else:
                self._averages[name].lerp_(cur, alpha)
        return True

    def apply_to(self, named_parameters: Sequence[tuple[str, Any]]) -> int:
        """Copy averaged weights back into trainable parameters in-place."""
        if self.num_snapshots == 0:
            return 0
        applied = 0
        for name, param in named_parameters:
            if name in self._averages:
                param.data.copy_(self._averages[name].to(device=param.device, dtype=param.dtype))
                applied += 1
        return applied


def _maybe_init_tracker(cfg: Mapping[str, Any], exp_id: str, group: str) -> tuple[Any, str | None]:
    tracker_cfg = cfg.get("tracker", {})
    backend = str(tracker_cfg.get("backend", "none")).lower()
    project = str(tracker_cfg.get("project", "wont-or-cant"))
    if backend == "swanlab":
        try:
            import swanlab

            run = swanlab.init(project=project, experiment_name=exp_id, config=dict(cfg))
            url = getattr(run, "public", None)
            return ("swanlab", swanlab), str(url) if url else None
        except Exception as exc:  # noqa: BLE001 - training can run without an optional tracker
            print(f"[warn] SwanLab unavailable ({type(exc).__name__}). Continuing offline.")
    elif backend == "wandb":
        try:
            import wandb

            run = wandb.init(project=project, name=exp_id, config=dict(cfg))
            return ("wandb", wandb), getattr(run, "url", None)
        except Exception as exc:  # noqa: BLE001 - training can run without an optional tracker
            print(f"[warn] W&B unavailable ({type(exc).__name__}). Continuing offline.")
    return ("none", None), None


def train_lora_group(
    *,
    group: str,
    train_jsonl: Path,
    adapter_out_dir: Path,
    cfg: Mapping[str, Any],
    token_budget_override: int | None = None,
    seed_override: int | None = None,
    local_model_dir: str | None = None,
    per_device_batch_override: int | None = None,
) -> dict[str, Any]:
    """Train one LoRA adapter on `group` under exact equal token budget."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_cfg = cfg["training"]
    l_cfg = cfg["lora"]
    seed = int(seed_override if seed_override is not None else t_cfg["seed"])
    token_budget = int(
        token_budget_override if token_budget_override is not None else t_cfg["token_budget"]
    )
    lr = float(t_cfg["learning_rate"])
    lora_plus_lr_ratio = float(t_cfg.get("lora_plus_lr_ratio", 1.0))
    adam_beta2 = float(t_cfg.get("adam_beta2", 0.999))
    min_lr_ratio = float(t_cfg.get("min_lr_ratio", 0.0))
    tail_avg_start_frac = float(t_cfg.get("tail_avg_start_frac", 1.0))
    ema_decay_raw = t_cfg.get("ema_decay", None)
    ema_decay = float(ema_decay_raw) if ema_decay_raw is not None else None
    eff_bs = int(t_cfg["effective_batch_size"])
    micro_bs = int(
        per_device_batch_override
        if per_device_batch_override is not None
        else t_cfg["per_device_batch_size"]
    )
    dtype_name = str(t_cfg.get("dtype", "bfloat16"))
    torch_dtype = getattr(torch, dtype_name)

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_path = local_model_dir or cfg.get("local_model_dir") or cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    option_ids = resolve_option_token_ids(tokenizer)

    all_rows = load_jsonl(train_jsonl)
    prompts = [format_prompt(r["text"], prompt_mode="train") for r in all_rows]
    token_ids = tokenizer(prompts, add_special_tokens=True, truncation=False)["input_ids"]
    lengths = [len(ids) for ids in token_ids]
    selected_rows, actual_tokens = truncate_by_token_budget(all_rows, lengths, token_budget)
    if not selected_rows:
        raise RuntimeError(f"Token budget {token_budget} too small for a single sample.")

    budget_gap = token_budget - actual_tokens
    batches = list(micro_batches(len(selected_rows), eff_bs, micro_bs))
    print(
        f"[train:{group}] Selected {len(selected_rows)}/{len(all_rows)} samples | "
        f"tokens={actual_tokens}/{token_budget} (gap={budget_gap})"
    )

    exp_id = f"{group}_tok{token_budget}_s{seed}"
    (tracker_kind, tracker_mod), tracker_url = _maybe_init_tracker(cfg, exp_id, group)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    lora_config = LoraConfig(
        r=int(l_cfg["r"]),
        lora_alpha=int(l_cfg["alpha"]),
        lora_dropout=float(l_cfg.get("dropout", 0.05)),
        target_modules=list(l_cfg["target_modules"]),
        use_rslora=bool(l_cfg.get("use_rslora", False)),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    device = next(model.parameters()).device

    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for _, p in trainable_named)
    total_params = sum(p.numel() for p in model.parameters())

    param_groups = build_optimizer_param_groups(
        trainable_named,
        lr=lr,
        weight_decay=float(t_cfg.get("weight_decay", 0.0)),
        lora_plus_lr_ratio=lora_plus_lr_ratio,
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, adam_beta2),
    )
    num_opt_steps = math.ceil(len(selected_rows) / eff_bs)
    warmup_steps = int(num_opt_steps * float(t_cfg.get("warmup_ratio", 0.05)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: cosine_lr_multiplier(
            s,
            warmup_steps=warmup_steps,
            total_steps=num_opt_steps,
            min_lr_ratio=min_lr_ratio,
        ),
    )
    averager = TailWeightAverager(
        total_steps=num_opt_steps,
        start_frac=tail_avg_start_frac,
        ema_decay=ema_decay,
    )

    model.train()
    optimizer.zero_grad()
    t0 = time.perf_counter()
    running_loss = 0.0
    opt_step = 0

    for start, stop, update_size in batches:
        batch = selected_rows[start:stop]
        enc = tokenizer.pad(
            {"input_ids": token_ids[start:stop]},
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device)
        opt_logits = option_logits(model, enc, option_ids)

        # Reorder each row's 4 option logits into canonical order (AL, AH, BL, BH)
        reorder = torch.tensor(
            [_canonical_reorder_indices(r["option_order"]) for r in batch],
            dtype=torch.long,
            device=device,
        )
        canonical_logits = torch.gather(opt_logits, dim=1, index=reorder)
        log_probs = torch.log_softmax(canonical_logits, dim=-1)

        targets = torch.tensor(
            [canonical_target_distribution(r, group) for r in batch],
            dtype=torch.float32,
            device=device,
        )
        # Every sample in the update contributes equally, even in a short final batch.
        loss_sum = -(targets * log_probs).sum()
        (loss_sum / update_size).backward()
        running_loss += loss_sum.item()

        if stop % eff_bs == 0 or stop == len(selected_rows):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            opt_step += 1
            averager.update(opt_step, trainable_named)
            if opt_step % 5 == 0 or opt_step == num_opt_steps:
                avg_l = running_loss / stop
                print(f"[train:{group}] step {opt_step}/{num_opt_steps} | loss={avg_l:.4f}")
                if tracker_kind in ("swanlab", "wandb") and tracker_mod is not None:
                    tracker_mod.log(
                        {"train/loss": avg_l, "train/lr": scheduler.get_last_lr()[0]}, step=opt_step
                    )

    if averager.num_snapshots > 0:
        averager.apply_to(trainable_named)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out_dir))
    tokenizer.save_pretrained(str(adapter_out_dir))

    if tracker_kind in ("swanlab", "wandb") and tracker_mod is not None:
        try:
            tracker_mod.finish()
        except Exception as exc:  # noqa: BLE001 - the adapter was already saved
            print(f"[warn] Could not finish {tracker_kind} ({type(exc).__name__}).")

    stats = {
        "group": group,
        "seed": seed,
        "token_budget": token_budget,
        "actual_tokens": actual_tokens,
        "budget_gap": budget_gap,
        "num_samples": len(selected_rows),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "final_avg_loss": running_loss / len(selected_rows),
        "elapsed_sec": elapsed,
        "tokens_per_sec": actual_tokens / elapsed,
        "tail_avg_snapshots": averager.num_snapshots,
        "lora_plus_lr_ratio": lora_plus_lr_ratio,
        "tracker_url": tracker_url,
    }
    (adapter_out_dir / "train_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def estimate_total_hours(
    train_tok_per_sec: float,
    infer_samples_per_sec: float,
    num_groups: int = 5,
    token_budget: int = 800000,
    val_samples: int = 1440,
    test_samples: int = 4320,
) -> float:
    """Estimate total runtime hours using the 2-day execution plan formula (30% buffer + 2h setup)."""
    train_sec = (num_groups * token_budget) / max(train_tok_per_sec, 1e-6)
    infer_sec = (val_samples * num_groups + test_samples * (num_groups + 2)) / max(
        infer_samples_per_sec, 1e-6
    )
    return 2.0 + 1.3 * (train_sec + infer_sec) / 3600.0
