import os
import torch
from torch.optim import Adam


def train(model, config, train_loader, device, valid_loader=None, valid_epoch_interval=5, foldername=""):
    optimizer = Adam(model.parameters(), lr=float(config["lr"]))

    output_path = None
    final_path = None
    if foldername != "":
        os.makedirs(foldername, exist_ok=True)
        output_path = os.path.join(foldername, "model.pth")
        final_path = os.path.join(foldername, "final.pth")

    step_size = int(config.get("lr_step_size", 1500))
    gamma = float(config.get("lr_gamma", 0.1))
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    best_valid_loss = float("inf")

    for epoch_no in range(int(config["epochs"])):
        avg_loss = 0.0
        count = 0
        model.train()

        for clean_batch, noisy_batch in train_loader:
            clean_batch = clean_batch.to(device, non_blocking=True).float()
            noisy_batch = noisy_batch.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)

            loss = model(clean_batch, noisy_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), float(config.get("grad_clip", 1.0)))
            optimizer.step()
            avg_loss += float(loss.item())
            count += 1

        lr_scheduler.step()
        train_loss = avg_loss / max(1, count)
        print(f"Epoch {epoch_no + 1}/{int(config['epochs'])} | train_loss={train_loss:.6f} | lr={optimizer.param_groups[0]['lr']:.6g}")

        if valid_loader is not None and (epoch_no + 1) % int(valid_epoch_interval) == 0:
            model.eval()
            avg_loss_valid = 0.0
            valid_count = 0
            with torch.no_grad():
                for clean_batch, noisy_batch in valid_loader:
                    clean_batch = clean_batch.to(device, non_blocking=True).float()
                    noisy_batch = noisy_batch.to(device, non_blocking=True).float()
                    loss = model(clean_batch, noisy_batch)
                    avg_loss_valid += float(loss.item())
                    valid_count += 1

            valid_loss = avg_loss_valid / max(1, valid_count)
            print(f"Validation | epoch={epoch_no + 1} | valid_loss={valid_loss:.6f}")

            if best_valid_loss > valid_loss:
                best_valid_loss = valid_loss
                print(f"Best validation loss updated to {valid_loss:.6f} at epoch {epoch_no + 1}")
                if output_path is not None:
                    torch.save(model.state_dict(), output_path)

    if final_path is not None:
        torch.save(model.state_dict(), final_path)
    return {"best_valid_loss": best_valid_loss, "best_path": output_path, "final_path": final_path}
