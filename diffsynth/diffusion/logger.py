import os, json, time,torch
from accelerate import Accelerator


class ModelLogger:
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x:x, log_steps=10):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.log_steps = log_steps
        self.num_steps = 0
        self._loss_sum = 0.0
        self._loss_cnt = 0
        self._t0 = None


    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, **kwargs):
        if self._t0 is None:
            self._t0 = time.time()
        self.num_steps += 1
        loss = kwargs.get("loss", None)
        if loss is not None:
            self._loss_sum += loss.detach().float().item()
            self._loss_cnt += 1
        if accelerator.is_main_process and self.log_steps and (self.num_steps == 1 or self.num_steps % self.log_steps == 0):
            avg_loss = self._loss_sum / max(1, self._loss_cnt)
            elapsed = time.time() - self._t0
            sec_per_step = elapsed / self.num_steps
            rec = {"step": self.num_steps, "loss": round(avg_loss, 6), "sec_per_step": round(sec_per_step, 3), "elapsed": round(elapsed, 1)}
            if kwargs.get("lr") is not None:
                rec["lr"] = float(f"{kwargs['lr']:.3e}")
            unwrapped = accelerator.unwrap_model(model)
            dit = getattr(getattr(unwrapped, "pipe", None), "dit", None)
            if dit is not None and hasattr(dit.blocks[0].self_attn, "attn_bias_gate"):
                gates = torch.stack([b.self_attn.attn_bias_gate.detach().float()for b in dit.blocks])
                rec["gate_abs_max"] = round(gates.abs().max().item(), 6)
                rec["gate_mean"] = round(gates.mean().item(), 6)
            print(f"[train] {rec}", flush=True)
            os.makedirs(self.output_path, exist_ok=True)
            with open(os.path.join(self.output_path, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            self._loss_sum = 0.0
            self._loss_cnt = 0
        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, f"epoch-{epoch_id}.safetensors")
            accelerator.save(state_dict, path, safe_serialization=True)


    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
