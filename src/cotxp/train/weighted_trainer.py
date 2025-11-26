# cotxp/train/weighted_trainer.py (add near top)
import torch
import torch.nn as nn
from transformers import Trainer

class WeightedRationaleTrainer(Trainer):
    """
    Trainer that applies different token-level weights to rationale vs final answer.

    Expects batch to contain:
      - input_ids: [B, T]
      - attention_mask: [B, T]
      - labels: [B, T] with ignore_index=-100
      - segment_ids: [B, T] where:
          0 = prompt / other
          1 = rationale tokens
          2 = final answer tokens
    """

    def __init__(
        self,
        *args,
        rationale_weight: float = 1.0,
        answer_weight: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.rationale_weight = float(rationale_weight)
        self.answer_weight = float(answer_weight)
        self._ce = nn.CrossEntropyLoss(reduction="none")

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch: int | None = None, 
    ):
        labels = inputs.pop("labels")
        segment_ids = inputs.pop("segment_ids", None)

        outputs = model(**inputs)
        logits = outputs.logits  # [B, T, V]

        # Shift for causal LM
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        if segment_ids is not None:
            shift_segments = segment_ids[..., 1:].contiguous()
        else:
            shift_segments = None

        vocab_size = shift_logits.size(-1)
        loss_flat = self._ce(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
        )  # [B*T-1]

        loss = loss_flat.view_as(shift_labels)

        # Build weights
        if shift_segments is not None:
            weights = torch.ones_like(shift_labels, dtype=torch.float)
            if self.rationale_weight != 1.0:
                weights = torch.where(
                    shift_segments == 1,
                    torch.full_like(weights, self.rationale_weight),
                    weights,
                )
            if self.answer_weight != 1.0:
                weights = torch.where(
                    shift_segments == 2,
                    torch.full_like(weights, self.answer_weight),
                    weights,
                )
        else:
            weights = torch.ones_like(shift_labels, dtype=torch.float)

        # Ignore label == -100
        ignore_mask = shift_labels.eq(-100)
        weights = weights.masked_fill(ignore_mask, 0.0)
        loss = loss.masked_fill(ignore_mask, 0.0)

        denom = weights.sum().clamp_min(1.0)
        loss = (loss * weights).sum() / denom

        return (loss, outputs) if return_outputs else loss