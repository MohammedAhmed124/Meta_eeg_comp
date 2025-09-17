# Define a method for training one epoch
from typing import Optional
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.nn import Module
from torch.optim.lr_scheduler import LRScheduler
import copy
import os

import shutil
from torch.utils.tensorboard import SummaryWriter
import subprocess

 
def train_one_epoch(
    dataloader: DataLoader,
    model: Module,
    loss_fn,
    optimizer,
    scheduler: Optional[LRScheduler],
    epoch: int,
    device,
    print_batch_stats: bool = True,
):
    model.train()

    total_loss = 0.0
    sum_sq_err = 0.0
    n_samples = 0

    for batch_idx , (X , y , *_) in enumerate(dataloader):
        X, y = X.to(device).float(), y.to(device).float()

        optimizer.zero_grad(set_to_none=True)
        preds = model(X)
        loss = loss_fn(preds, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Flatten to 1D for regression metrics and accumulate squared error
        preds_flat = preds.detach().view(-1)
        y_flat = y.detach().view(-1)
        sum_sq_err += torch.sum((preds_flat - y_flat) ** 2).item()
        n_samples += y_flat.numel()

        if print_batch_stats:
            running_rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
            print(
                f"Epoch [{epoch+1}] - "
                f"Batch {batch_idx + 1}/{len(dataloader)} - "
                f"Loss: {loss.item():.6f} | "
                f"RMSE: {running_rmse:.6f} " , end = "\r"
            )

    if scheduler is not None:
        scheduler.step()

    avg_loss = total_loss / len(dataloader)
    rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
    return avg_loss, rmse


@torch.no_grad()
def valid_model(
    dataloader: DataLoader,
    model: Module,
    loss_fn,
    device,
    print_batch_stats: bool = True,
):
    model.eval()

    total_loss = 0.0
    sum_sq_err = 0.0
    n_batches = len(dataloader)
    n_samples = 0


    for  batch_idx , (X , y , *_) in enumerate(dataloader):
        X, y = X.to(device).float(), y.to(device).float()
        # casting X to float32

        preds = model(X)
        batch_loss = loss_fn(preds, y).item()
        total_loss += batch_loss

        preds_flat = preds.detach().view(-1)
        y_flat = y.detach().view(-1)
        sum_sq_err += torch.sum((preds_flat - y_flat) ** 2).item()
        n_samples += y_flat.numel()

        if print_batch_stats:
            running_rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
            # print(
            #     f"Val Batch {batch_idx + 1}/{n_batches} | "
            #     f"Loss: {batch_loss:.6f}, RMSE: {running_rmse:.6f}" , end = "\r"
            # )

    avg_loss = total_loss / n_batches if n_batches else float("nan")
    rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5

    print(f"Val RMSE: {rmse:.6f}, Val Loss: {avg_loss:.6f}\n")
    return avg_loss, rmse



def luanch_tensorboard(log_dir, port=6006):
        log_dir = os.path.join(log_dir, "logs")
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        writer = SummaryWriter(log_dir=log_dir)

        command = [
            "tensorboard",
            "--logdir", log_dir,
            "--port", str(port),
            "--reload_interval", "1"
        ]

        tensorboard_process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Launching TensorBoard at http://localhost:{port}/ ...")
        return writer , tensorboard_process



def train_model(
        model,
        train_loader,
        test_loader,
        optimizer,
        optimizer_config,
        loss_fn,
        loss_fn_config,
        scheduler=None,
        scheduler_config=None,
        device="cuda",
        n_epochs=50,
        save_path=None,
        patience=5,
        tensorboard=False,

):
    
    print(f"Total Parameters of the Model ======> {sum(p.numel() for p in model.parameters()):,} paramaters")
    if tensorboard:
        writer , tb_process = luanch_tensorboard(save_path if save_path else "runs", port=6006)

    if not isinstance(device , torch.device):
        device = torch.device(device)
    if optimizer_config is None:
        optimizer_config={}
    if loss_fn_config is None:
        loss_fn_config={}
    if scheduler_config is None:
        scheduler_config={}

    optimizer = optimizer(model.parameters() , **optimizer_config)
    loss_fn = loss_fn(**loss_fn_config)
    if scheduler:
        scheduler = scheduler(optimizer , **scheduler_config )

    min_delta = 1e-4
    best_rmse = float("inf")
    epochs_no_improve = 0
    best_state, best_epoch = None, None

    for epoch in range(1, n_epochs + 1):
        print(f"Epoch {epoch}/{n_epochs}: ", end="")

        train_loss, train_rmse = train_one_epoch(
            train_loader, model, loss_fn, optimizer, scheduler, epoch, device
        )
        val_loss, val_rmse = valid_model(test_loader, model, loss_fn, device)

        print(
            f"Epoch [{epoch+1}] - "
            f"Train RMSE: {train_rmse:.6f} |  "
            f"Average Train Loss: {train_loss:.6f} |  "
            f"Val RMSE: {val_rmse:.6f} |  "
            f"Average Val Loss: {val_loss:.6f} | "
        )
        if tensorboard:
            writer.add_scalar("Loss/Train", train_loss, epoch)
            writer.add_scalar("Loss/Val", val_loss, epoch)
            writer.add_scalar("RMSE/Train", train_rmse, epoch)
            writer.add_scalar("RMSE/Val", val_rmse, epoch)

            for name, param in model.named_parameters():
                writer.add_histogram(name, param, epoch)


            writer.flush()

        if val_rmse < best_rmse - min_delta:
            best_rmse = val_rmse
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
            if save_path:
                os.makedirs(save_path, exist_ok=True)
                save_path_for_best_version = os.path.join(save_path, "best_model_.pth")
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_rmse": val_rmse,
                    },
                    save_path_for_best_version
                )
                print("✅ Best checkpoint updated. at ",save_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}. Best Val RMSE: {best_rmse:.6f} (epoch {best_epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)