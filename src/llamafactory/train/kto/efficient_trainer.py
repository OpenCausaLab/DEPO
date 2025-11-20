from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Union

import torch
from typing_extensions import override

from .trainer import CustomKTOTrainer  

if TYPE_CHECKING:  # pragma: no cover
    from transformers import PreTrainedModel, ProcessorMixin
    from ...hparams import FinetuningArguments

__all__ = ["EfficientKTOTrainer"]  # what "from … import *" exposes


class EfficientKTOTrainer(CustomKTOTrainer):
    def __init__(
        self,
        model: Union["PreTrainedModel", torch.nn.Module],  # the policy to train
        ref_model: Optional[Union["PreTrainedModel", torch.nn.Module]],  # usually same arch, frozen
        finetuning_args: "FinetuningArguments",  # HF/LF config object
        processor: Optional["ProcessorMixin"],  # image processor etc. (unused here)
        *,
        disable_dropout: bool = True,  # keep default behaviour of parent
        efficiency_lambda_steps: float = 0.10,
        efficiency_lambda_tokens: float = 0.05,
        **kwargs,
    ) -> None:
        super().__init__(
            model=model,
            ref_model=ref_model,
            finetuning_args=finetuning_args,
            processor=processor,
            disable_dropout=disable_dropout,
            **kwargs,
        )

        self.lam_steps = getattr(finetuning_args, "efficiency_lambda_steps", efficiency_lambda_steps)
        self.lam_tokens = getattr(finetuning_args, "efficiency_lambda_tokens", efficiency_lambda_tokens)

    # ------------------------------------------------------------------
    # 🛟 Utility: bonus generator 
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_bonus(values: torch.Tensor, mask: torch.Tensor, lam: float) -> torch.Tensor:
        if values.shape[0] != mask.shape[0] or not mask.any():
            return torch.zeros_like(mask, dtype=torch.float32)
        inv = (lam / (values.float()[mask] + 1e-8)).detach()  
        out = torch.zeros_like(mask, dtype=torch.float32)
        out[mask] = inv
        return out

    @override
    def get_batch_loss_metrics(self, model: "PreTrainedModel", batch: dict[str, torch.Tensor]):
        device = next(self.model.parameters()).device
        chosen_mask: torch.Tensor = batch["kto_tags"]  # shape [B] boolean

        (
            p_logp_c,   # logπ(policy) on chosen tokens
            p_logp_r,   # logπ(policy) on rejected tokens
            p_logits_c,  # logits – for logging only
            p_logits_r,
            p_kl_logps,  # logπ(policy) on KL inputs
            p_logp_c_avg,  
        ) = self.concatenated_forward(model, batch)

        #    Reference model forward 
        ref_logp_c, ref_logp_r, ref_kl_logps = self.compute_reference_log_probs(model, batch)

        logratio_c = p_logp_c - ref_logp_c 
        logratio_r = p_logp_r - ref_logp_r

        eff_bonus = torch.zeros_like(chosen_mask, dtype=torch.float32)
        if "steps" in batch:
            eff_bonus += self._safe_bonus(batch["steps"].to(device), chosen_mask, self.lam_steps)
        if "avg_tokens_per_step" in batch:
            eff_bonus += self._safe_bonus(batch["avg_tokens_per_step"].to(device), chosen_mask, self.lam_tokens)
        if logratio_c.numel():  
            logratio_c = logratio_c + eff_bonus.masked_select(chosen_mask)

        losses_vec, chosen_rewards, rejected_rewards, kl_scalar = self.kto_loss(
            p_logp_c, p_logp_r, p_kl_logps, ref_logp_c, ref_logp_r, ref_kl_logps
        )
        beta = self.beta  
        desirable_weight = self.desirable_weight 
        undesirable_weight = self.undesirable_weight  


        chosen_loss = (
            1 - torch.sigmoid(beta * (logratio_c - kl_scalar))
        ) if logratio_c.numel() else torch.tensor([], device=device)
        rejected_loss = (
            1 - torch.sigmoid(beta * (kl_scalar - logratio_r))
        ) if logratio_r.numel() else torch.tensor([], device=device)

        chosen_loss   *= desirable_weight
        rejected_loss *= undesirable_weight

        total_loss = self._aggregate_branch_losses(chosen_loss, rejected_loss, device)

        if self.ftx_gamma > 1e-6 and p_logp_c.shape[0] > 0:
            total_loss = total_loss + self.ftx_gamma * (-p_logp_c_avg) / p_logp_c.shape[0] * len(batch["labels"])

        metrics: dict[str, float] = {
            "loss/total": total_loss.item(),
            "kl": kl_scalar.item(),
            "rewards/bonus_sum": eff_bonus.masked_select(chosen_mask).sum().item(),
        }

        if chosen_rewards.numel():
            metrics.update(
                {
                    "rewards/chosen_sum": chosen_rewards.nansum().item(),
                    "logps/chosen_sum": p_logp_c.nansum().item(),
                    "logits/chosen_sum": p_logits_c.nansum().item(),
                    "count/chosen": float(chosen_rewards.shape[0]),
                }
            )
        if rejected_rewards.numel():
            metrics.update(
                {
                    "rewards/rejected_sum": rejected_rewards.nansum().item(),
                    "logps/rejected_sum": p_logp_r.nansum().item(),
                    "logits/rejected_sum": p_logits_r.nansum().item(),
                    "count/rejected": float(rejected_rewards.shape[0]),
                }
            )

        if chosen_mask.any() and "steps" in batch:
            metrics["efficiency/steps_mean_chosen"] = (
                batch["steps"].masked_select(chosen_mask).float().mean().item()
            )
        if chosen_mask.any() and "avg_tokens_per_step" in batch:
            metrics["efficiency/tokens_mean_chosen"] = (
                batch["avg_tokens_per_step"].masked_select(chosen_mask).float().mean().item()
            )
        return total_loss, metrics


    def _aggregate_branch_losses(self, chosen: torch.Tensor, rejected: torch.Tensor, device):
        if chosen.numel() and rejected.numel():
            return torch.cat([chosen, rejected]).mean()
        if chosen.numel():
            return chosen.mean()
        if rejected.numel():
            return rejected.mean()
        # Extremely rare: whole batch filtered → keep graph alive.
        return torch.tensor(0.0, device=device, requires_grad=True)


    @override
    def compute_loss(self, model: "PreTrainedModel", inputs, *, return_outputs=False, **kwargs):
        """Called every optimisation step by :class:`transformers.Trainer`."""
        loss, metrics = self.get_batch_loss_metrics(model, inputs)
        # Store metrics – HF's log() will average & flush to wandb.
        for k, v in metrics.items():
            self._stored_metrics["train"][k].append(v)
        return (loss, []) if return_outputs else loss
