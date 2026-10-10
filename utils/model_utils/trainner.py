import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam, Optimizer, lr_scheduler
from tqdm import tqdm
import numpy as np
from typing import Dict
from ..evaluate_utils.metrics import CC, RRMSE, RRMSE_s
# from diffuison.cold_diffusion import ColdDiffusion
from diffuison.cold_diffusion_ct import ColdDiffusion
# from ..model_utils.test import test_model
from ..model_utils.test_SSED import test_model


def train_one_epoch(
    model: ColdDiffusion,
    optimizer: Optimizer,
    train_loader: DataLoader,
    config: Dict
) -> float:
    """
    训练 ColdDiffusion 模型一个 epoch。
    """
    model.train()
    total_loss = 0.0
    progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc="Training")

    for step, (clean_eeg, noised_eeg) in progress_bar:
        clean_eeg = clean_eeg.to(config['device'])
        noised_eeg = noised_eeg.to(config['device'])
        t = torch.randint(0, config['T'], (clean_eeg.shape[0],), device=config['device']).long()
        optimizer.zero_grad()
        loss = model(clean_eeg, noised_eeg, t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        progress_bar.set_postfix(loss=loss.item())

    return total_loss / len(train_loader)


@torch.no_grad()
def validate_model(
    epoch: int,
    model: ColdDiffusion,
    val_loader: DataLoader,
    config: Dict
) -> Dict[str, float]:
    """
    验证 ColdDiffusion 模型性能，返回评估指标。
    """
    model.eval()
    total_loss = 0.0
    cc_total, rrmse_total, rrmse_s_total = 0.0, 0.0, 0.0
    cnt = 0
    progress_bar = tqdm(enumerate(val_loader), total=len(val_loader), desc="Validating")

    for step, (clean_eeg, noised_eeg) in progress_bar:
        clean_eeg = clean_eeg.to(config['device'])
        noised_eeg = noised_eeg.to(config['device'])
        t = torch.randint(0, config['T'], (clean_eeg.shape[0],), device=config['device']).long()

        loss = model(clean_eeg, noised_eeg, t)
        total_loss += loss.item()

        # _, denoise_batch = model.sample(noised_eeg, config['T'], noised_eeg.shape[0])
        denoise_batch = model.direct_denoising(noised_eeg, config['T'])
        # print(config['T'])
        clean_np = clean_eeg.cpu().numpy()
        denoise_np = denoise_batch.cpu().numpy()

        cc_total += CC(denoise_np, clean_np)
        rrmse_total += RRMSE(denoise_np, clean_np)
        rrmse_s_total += RRMSE_s(denoise_np, clean_np)
        cnt += 1

    metrics = {
        "val_loss": total_loss / cnt,
        "cc": cc_total / cnt,
        "rrmse": rrmse_total / cnt,
        "rrmse_s": rrmse_s_total / cnt
    }

    print(f"[Epoch {epoch}] Val → Loss: {metrics['val_loss']:.4f}, "
          f"CC: {metrics['cc']:.4f}, RRMSE: {metrics['rrmse']:.4f}, RRMSE_s: {metrics['rrmse_s']:.4f}")
    return metrics


def train_model(
    trial_number:int,
    config: Dict,
    base_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader
) -> float:
    """
    主训练流程：ColdDiffusion 模型训练与验证 + 最优模型保存。
    """
    print(f"Trial Start → T = {config['T']} | scheduler = {config['scheduler_type']}")
    device = torch.device(f"cuda:{config['gpu']}" if torch.cuda.is_available() else "cpu")

    model = ColdDiffusion(base_model=base_model, config=config).to(device)
    # model = 
    optimizer = Adam(model.parameters(), lr=config['lr'])
    # scheduler = lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    min_val_loss = np.inf

    for epoch in range(config['epochs']):
        train_loss = train_one_epoch(model, optimizer, train_loader, config)
        print(f"[Epoch {epoch}] Train Loss: {train_loss:.4f}")
        # scheduler.step()
        if (epoch % 10 == 0 and epoch!=0 ) or epoch == config['epochs'] - 1:
            metrics = validate_model(epoch, model, val_loader, config)
            test_model(config, model,test_loader) # SSED
            if metrics['val_loss'] < min_val_loss:
                min_val_loss = metrics['val_loss']
                save_path = (
                    f"{config['checkpoint_path']}/epoch_{epoch}_T{config['T']}_trial_number{trial_number}_"
                    f"{config['scheduler_type']}_f{config['sampling_steps']}_{config['file_name']}_.pt"
                )
                torch.save(model.state_dict(), save_path)
                print(f"✅ Best model updated at Epoch {epoch}, Loss = {min_val_loss:.4f}")

    print(f"Training complete. Lowest val loss = {min_val_loss:.4f}")
    return metrics
