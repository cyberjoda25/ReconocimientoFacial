import argparse
import logging
import os
from datetime import datetime
import numpy as np
import torch
from backbones import get_model
from dataset import get_dataloader
from losses import CombinedMarginLoss
from lr_scheduler import PolynomialLRWarmup
from partial_fc_v2 import PartialFC_V2
from torch import distributed
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.utils_callbacks import CallBackLogging, CallBackVerification
from utils.utils_config import get_config
from utils.utils_distributed_sampler import setup_seed
from utils.utils_logging import AverageMeter, init_logging
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
from eval.verification import run_embedded_validation
from tqdm.auto import tqdm
import time

assert torch.__version__ >= "1.12.0", "Upgrade torch >= 1.12.0."

try:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    distributed.init_process_group("nccl")
except KeyError:
    rank = 0
    local_rank = 0
    world_size = 1
    distributed.init_process_group(
        backend="nccl",
        init_method="tcp://127.0.0.1:12584",
        rank=rank,
        world_size=world_size,
    )


def main(args):
    cfg = get_config(args.config)
    setup_seed(seed=42, cuda_deterministic=False)
    torch.cuda.set_device(local_rank)

    os.makedirs(cfg.output, exist_ok=True)
    init_logging(rank, cfg.output)

    summary_writer = SummaryWriter(log_dir=os.path.join(cfg.output, "tensorboard")) if rank == 0 else None

    # ---------------------- DataLoader ----------------------
    train_loader = get_dataloader(
        cfg.rec, local_rank, cfg.batch_size, cfg.dali, False, 42, cfg.num_workers,
    )

    backbone = get_model(cfg.network, dropout=0.0, fp16=cfg.fp16, num_features=cfg.embedding_size).cuda()
    backbone = torch.nn.parallel.DistributedDataParallel(
        module=backbone, broadcast_buffers=False, device_ids=[local_rank],
        bucket_cap_mb=16, find_unused_parameters=True,
    )
    backbone.register_comm_hook(None, fp16_compress_hook)
    backbone.train()
    backbone._set_static_graph()

    margin_loss = CombinedMarginLoss(64, cfg.margin_list[0], cfg.margin_list[1],
                                     cfg.margin_list[2], getattr(cfg, "interclass_filtering_threshold", 0))

    # ---------------------- Optimizador ----------------------
    module_partial_fc = PartialFC_V2(margin_loss, cfg.embedding_size, cfg.num_classes, cfg.sample_rate, False)
    module_partial_fc.train().cuda()

    opt = torch.optim.SGD(
        params=[{"params": backbone.parameters()}, {"params": module_partial_fc.parameters()}],
        lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay,
    )

    cfg.total_batch_size = cfg.batch_size * world_size
    cfg.warmup_step = cfg.num_image // cfg.total_batch_size * cfg.warmup_epoch
    cfg.total_step = cfg.num_image // cfg.total_batch_size * cfg.num_epoch
    lr_scheduler = PolynomialLRWarmup(opt, warmup_iters=cfg.warmup_step, total_iters=cfg.total_step)

    # ---------------------- Reanudar entrenamiento ----------------------
    start_epoch = 0
    global_step = 0
    last_ckpt_path = os.path.join(cfg.output, f"checkpoint_gpu_{rank}.pt")

    if cfg.resume and os.path.exists(last_ckpt_path):
        print(f"🔄 Reanudando desde {last_ckpt_path}...")
        checkpoint = torch.load(last_ckpt_path, map_location="cuda")
        start_epoch = checkpoint.get("epoch", 0)
        global_step = checkpoint.get("global_step", 0)
        backbone.module.load_state_dict(checkpoint["state_dict_backbone"])
        module_partial_fc.load_state_dict(checkpoint["state_dict_softmax_fc"])
        if cfg.save_optimizer:
            opt.load_state_dict(checkpoint["state_optimizer"])
            lr_scheduler.load_state_dict(checkpoint["state_lr_scheduler"])
        del checkpoint
        print(f"✅ Reanudado en epoch {start_epoch} | step {global_step}")

    callback_verification = CallBackVerification(
        val_targets=cfg.val_targets, rec_prefix=cfg.rec, summary_writer=summary_writer
    )
    callback_logging = CallBackLogging(
        frequent=cfg.frequent, total_step=cfg.total_step, batch_size=cfg.batch_size,
        start_step=global_step, writer=summary_writer,
    )

    loss_am = AverageMeter()
    amp = torch.amp.GradScaler("cuda", growth_interval=100)
    metrics_path = os.path.join(cfg.output, "val_metrics.txt")
    best_acc, best_epoch = 0.0, 0

    # ============================================================== #
    # =================== LOOP DE ENTRENAMIENTO ==================== #
    # ============================================================== #

    for epoch in range(start_epoch, cfg.num_epoch):
        if isinstance(train_loader, DataLoader):
            train_loader.sampler.set_epoch(epoch)

        loss_am.reset()
        progress_bar = tqdm(train_loader, desc=f"🚀 Epoch {epoch+1}/{cfg.num_epoch}", ncols=110, colour="cyan")

        epoch_start_time = time.time()
        total_samples = 0

        for _, (img, local_labels) in enumerate(progress_bar):
            global_step += 1
            with torch.amp.autocast("cuda", enabled=cfg.fp16):
                local_embeddings = backbone(img)
                loss = module_partial_fc(local_embeddings, local_labels)

            if cfg.fp16:
                amp.scale(loss).backward()
                if global_step % cfg.gradient_acc == 0:
                    amp.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(backbone.parameters(), 5)
                    amp.step(opt)
                    amp.update()
                    opt.zero_grad()
            else:
                loss.backward()
                if global_step % cfg.gradient_acc == 0:
                    torch.nn.utils.clip_grad_norm_(backbone.parameters(), 5)
                    opt.step()
                    opt.zero_grad()

            lr_scheduler.step()
            loss_am.update(loss.item(), 1)
            total_samples += img.size(0)

            gpu_memory = torch.cuda.memory_allocated() / 1024**2
            elapsed_time = time.time() - epoch_start_time
            speed = total_samples / elapsed_time
            estimated_total = (cfg.num_image / speed) / 3600

            progress_bar.set_postfix({
                "Loss": f"{loss_am.avg:.4f}",
                "LR": f"{lr_scheduler.get_last_lr()[0]:.5f}",
                "GPU (MB)": f"{gpu_memory:.0f}",
                "ETA (h)": f"{estimated_total:.1f}"
            })

            callback_logging(global_step, loss_am, epoch, cfg.fp16, lr_scheduler.get_last_lr()[0], amp)

            # --- Guardado incremental ---
            if rank == 0 and global_step % cfg.ckpt_interval == 0:
                ckpt_path = os.path.join(cfg.output, f"model_{global_step:06d}.pt")
                torch.save({
                    "epoch": epoch,
                    "global_step": global_step,
                    "state_dict_backbone": backbone.module.state_dict(),
                    "state_dict_softmax_fc": module_partial_fc.state_dict(),
                    "state_optimizer": opt.state_dict(),
                    "state_lr_scheduler": lr_scheduler.state_dict(),
                }, ckpt_path)
                print(f"💾 Checkpoint guardado: {ckpt_path}")

        # --- Guardado por época ---
        if rank == 0 and (epoch + 1) % cfg.ckpt_epoch_interval == 0:
            ckpt_epoch_path = os.path.join(cfg.output, f"epoch_{epoch+1:02d}.pt")
            torch.save({
                "epoch": epoch + 1,
                "global_step": global_step,
                "state_dict_backbone": backbone.module.state_dict(),
                "state_dict_softmax_fc": module_partial_fc.state_dict(),
                "state_optimizer": opt.state_dict(),
                "state_lr_scheduler": lr_scheduler.state_dict(),
            }, ckpt_epoch_path)
            print(f"📦 Checkpoint de época guardado: {ckpt_epoch_path}")

        # --- Evaluación automática ---
        if rank == 0 and (epoch + 1) % 3 == 0:
            print(f"\n🧠 Evaluando al final del Epoch {epoch + 1}...")
            results = run_embedded_validation(
                backbone.module if hasattr(backbone, "module") else backbone,
                data_dir=cfg.rec,
                val_targets=cfg.val_targets,
                batch_size=cfg.batch_size,
                device="cuda"
            )
            mean_acc = np.mean([v[0] for v in results.values()])
            print(f"📊 Accuracy promedio: {mean_acc:.2f}%")

            if mean_acc > best_acc:
                best_acc, best_epoch = mean_acc, epoch + 1
                best_path = os.path.join(cfg.output, f"best_epoch_{best_epoch}.pt")
                torch.save(backbone.module.state_dict(), best_path)
                print(f"✅ Nuevo mejor modelo guardado: {best_path} ({best_acc:.2f}%)")

    print(f"\n🏁 Entrenamiento completado. Mejor modelo: Epoch {best_epoch} ({best_acc:.2f}%)")
    print(f"📁 Resultados guardados en: {metrics_path}")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    parser = argparse.ArgumentParser(description="ArcFace Training with Checkpoints")
    parser.add_argument("config", type=str, help="py config file")
    main(parser.parse_args())
