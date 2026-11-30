# -*- coding: utf-8 -*-
"""DDP training of an experiment YAML across its seeds.

Supports two-stage training (Stage 1 MSE -> Stage 2 Huber + Chamfer via
``--init-run``), AdamW with linear warm-up + half-cosine decay, gradient
clipping, and synchronized early stopping.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import math
import os
import shutil

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from src.model.artifact import save_artifact
from src.model.config import config_sha256, load_experiment
from src.model.context import context_level, layer_attention_mask
from src.model.data import ContextDataset, normalization, pad_context_collate
from src.model.gmag_loss import GmagLoss, UniformHuberLoss
from src.model.model import build_model
from src.model.split import load_split
from src.model.wall import LcfsPointLoss


def microbatch_contract(effective_global_batch, world_size, microbatch):
    denom = int(world_size) * int(microbatch)
    if denom <= 0 or int(effective_global_batch) % denom:
        raise ValueError(
            "effective global batch must be divisible by world_size * microbatch")
    accumulation = int(effective_global_batch) // denom
    return accumulation, denom * accumulation


def masked_numerator(pred, target, loss_mask):
    weight = loss_mask.unsqueeze(-1).to(pred.dtype)
    numerator = (((pred - target) ** 2) * weight).sum()
    denominator = weight.sum()
    return numerator, denominator


def lcfs_numerator(pred, target, loss_mask, lcfs_loss=None):
    """The LCFS term: column MSE or rebuilt-point MSE (``LcfsPointLoss``)."""
    if lcfs_loss is None:
        return masked_numerator(pred, target, loss_mask)
    numerator, denominator = lcfs_loss.numerator(pred, target, loss_mask)
    n = lcfs_loss.n_rho + 2
    if pred.shape[-1] > n:
        rest, _ = masked_numerator(pred[..., n:], target[..., n:], loss_mask)
        numerator = numerator + rest
    return numerator, denominator


def masked_point_numerator(pred, target, point_mask, n_lcfs, per_point=None):
    """Squared (R, Z) error summed over the real points."""
    end = n_lcfs + 2 * point_mask.shape[-1]
    err = (pred[..., n_lcfs:end] - target[..., n_lcfs:end]) ** 2
    err = err.reshape(*err.shape[:-1], -1, 2).sum(-1)
    weight = point_mask.to(pred.dtype)
    if per_point is not None:
        weight = weight * torch.as_tensor(per_point, dtype=pred.dtype,
                                          device=pred.device)
    return (err * weight).sum(), weight.sum()


@dataclasses.dataclass(frozen=True)
class PointLoss:
    """Loss terms for a points model."""
    n_lcfs: int
    weight: float
    lcfs_weight: float = 1.0
    per_point: tuple = (1.0, 1.0, 1.0)


def point_scale(weight, n_lcfs):
    """Scale factor for real-point MSE against the LCFS term."""
    return float(weight) * n_lcfs / 2.0


@dataclasses.dataclass(frozen=True)
class DistEnv:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self):
        return self.rank == 0


class ShardSampler(Sampler):
    """Disjoint validation sampler without padding: rank ``r`` sees ``[r::w]``."""

    def __init__(self, n, world_size, rank):
        self.n, self.world_size, self.rank = int(n), int(world_size), int(rank)

    def __iter__(self):
        return iter(range(self.rank, self.n, self.world_size))

    def __len__(self):
        return max(0, (self.n - self.rank + self.world_size - 1)
                   // self.world_size)


def build_loaders(npz_dir, train_shots, validation_shots, context,
                  feature_stats, target_stats, microbatch, seed, dist_env,
                  n_rho, score_block, points=(), exclude_rows=None,
                  antenna_input=False, layout="uniform", beli_input=False):
    """Build train and validation DataLoaders for one seed."""
    feature_mean, feature_std = feature_stats
    target_mean, target_std = target_stats
    train_dataset = ContextDataset(
        npz_dir, train_shots, context,
        feature_mean, feature_std, target_mean, target_std,
        n_rho=n_rho, score_block=score_block, points=points,
        exclude_rows=exclude_rows, antenna_input=antenna_input,
        layout=layout, beli_input=beli_input)
    validation_dataset = ContextDataset(
        npz_dir, validation_shots, context,
        feature_mean, feature_std, target_mean, target_std,
        n_rho=n_rho, score_block=score_block, points=points,
        exclude_rows=exclude_rows, antenna_input=antenna_input,
        layout=layout, beli_input=beli_input)
    microbatch = int(microbatch)
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=dist_env.world_size, rank=dist_env.rank,
        shuffle=True, seed=int(seed), drop_last=False)
    train_loader = DataLoader(
        train_dataset, batch_size=microbatch, sampler=train_sampler,
        collate_fn=pad_context_collate)
    validation_loader = DataLoader(
        validation_dataset, batch_size=microbatch,
        sampler=ShardSampler(len(validation_dataset), dist_env.world_size,
                             dist_env.rank),
        collate_fn=pad_context_collate)
    return train_loader, validation_loader


def backward_accumulation_group(ddp_model, batches, optimizer, dist_env,
                                context_seconds, depth, gradient_clip,
                                point_loss=None, lcfs_loss=None, gmag=None):
    """One optimizer step over a gradient-accumulation group."""
    local_den = torch.zeros((), device=dist_env.device)
    for batch in batches:
        local_den += batch.loss_mask.sum().to(dist_env.device)
    global_den = local_den.clone()
    if dist_env.world_size > 1:
        torch.distributed.all_reduce(global_den, op=torch.distributed.ReduceOp.SUM)
    if global_den.item() <= 0:
        raise RuntimeError("accumulation group contains no valid target rows")
    points = point_loss is not None and gmag is None
    if points:
        n_lcfs, per_point = point_loss.n_lcfs, point_loss.per_point
        pw = torch.as_tensor(per_point, dtype=torch.float32, device=dist_env.device)
        global_pts = torch.zeros((), device=dist_env.device)
        for batch in batches:
            global_pts += (batch.point_mask.to(dist_env.device).float() * pw).sum()
        if dist_env.world_size > 1:
            torch.distributed.all_reduce(global_pts, op=torch.distributed.ReduceOp.SUM)
        scale = point_scale(point_loss.weight, n_lcfs)

    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(batches):
        sync = index == len(batches) - 1
        guard = contextlib.nullcontext() if sync else ddp_model.no_sync()
        with guard:
            features = batch.features.to(dist_env.device)
            target = batch.target.to(dist_env.device)
            loss_mask = batch.loss_mask.to(dist_env.device)
            time = batch.time.to(dist_env.device)
            history = batch.history_valid.to(dist_env.device)
            real = batch.real.to(dist_env.device)
            position = batch.position.to(dist_env.device)
            attention = layer_attention_mask(
                time, history, real, context_seconds, depth)
            pred = ddp_model(features, position, attn_mask=attention)
            if gmag is not None:
                raw_m = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
                c_aux = raw_m.contact_head.last_aux if raw_m.contact_head is not None else None
                pm = None if batch.point_mask is None else batch.point_mask.to(dist_env.device)
                numerator, _n = gmag.numerator(pred, target, loss_mask, pm,
                                               contact_aux=c_aux, training=True)
                loss = numerator * dist_env.world_size / global_den
            elif not points:
                numerator, _denominator = lcfs_numerator(
                    pred, target, loss_mask, lcfs_loss)
                loss = numerator * dist_env.world_size / global_den
            else:
                numerator, _denominator = lcfs_numerator(
                    pred[..., :n_lcfs], target[..., :n_lcfs], loss_mask, lcfs_loss)
                loss = point_loss.lcfs_weight * numerator * dist_env.world_size / global_den
                if global_pts.item() > 0:
                    pt_num, _n = masked_point_numerator(
                        pred, target, batch.point_mask.to(dist_env.device), n_lcfs,
                        per_point)
                    loss = loss + scale * pt_num * dist_env.world_size / global_pts
            loss.backward()
    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), gradient_clip)
    optimizer.step()


def _accumulation_groups(loader, accumulation):
    group = []
    for batch in loader:
        group.append(batch)
        if len(group) >= int(accumulation):
            yield group
            group = []
    if group:
        yield group


def _assert_equal_batch_groups(local_groups, dist_env):
    if dist_env.world_size == 1:
        return
    lo = torch.tensor(int(local_groups), dtype=torch.int64,
                      device=dist_env.device)
    hi = lo.clone()
    torch.distributed.all_reduce(lo, op=torch.distributed.ReduceOp.MIN)
    torch.distributed.all_reduce(hi, op=torch.distributed.ReduceOp.MAX)
    if int(lo.item()) != int(hi.item()):
        raise RuntimeError(
            f"rank {dist_env.rank}: optimizer-group counts differ across "
            f"ranks (min {int(lo.item())}, max {int(hi.item())})")


class ModelTrain:
    """Train every seed of one experiment."""

    gmag = None
    lcfs_loss = None

    def __init__(self, exp, overwrite=False, dist_env=None, init_run=None):
        self.exp = exp
        self.overwrite = overwrite
        self.dist_env = dist_env
        self.init_run = init_run

    def setup(self):
        if self.dist_env is None:
            world = int(os.environ.get("WORLD_SIZE", "1"))
            if torch.cuda.is_available():
                rank = int(os.environ.get("RANK", "0"))
                local = int(os.environ.get("LOCAL_RANK", "0"))
                torch.cuda.set_device(local)
                self.dist_env = DistEnv(rank, local, world, torch.device("cuda", local))
            elif world != 1:
                raise RuntimeError(
                    f"WORLD_SIZE={world} but CUDA is not available: multi-rank "
                    "training requires CUDA/NCCL; run CPU training at world size 1")
            else:
                self.dist_env = DistEnv(0, 0, 1, torch.device("cpu"))
        self.ensure_group()

    def ensure_group(self):
        if torch.distributed.is_initialized():
            return
        backend = "nccl" if self.dist_env.device.type == "cuda" else "gloo"
        if "WORLD_SIZE" in os.environ and "MASTER_ADDR" in os.environ:
            torch.distributed.init_process_group(backend=backend)
        else:
            torch.distributed.init_process_group(
                backend=backend, store=torch.distributed.HashStore(),
                rank=0, world_size=1)

    def wrap_ddp(self, model):
        if self.dist_env.device.type == "cuda":
            return DistributedDataParallel(
                model, device_ids=[self.dist_env.local_rank])
        return DistributedDataParallel(model)

    def exclude_rows(self):
        """Loss-only row filter for slices off GMAG's polar grid or outside the
        5 mm contact wall band."""
        from src.model.data import gmag_offgrid_rows
        filters = []
        if self.exp.model.anchor:
            filters.append(gmag_offgrid_rows)
        band = float(self.exp.model.contact_wall_band_mm)
        if band > 0:
            from src.model.data import offband_contact_rows
            filters.append(lambda npz_path: offband_contact_rows(npz_path, band / 1000.0))
        if not filters:
            return None
        return lambda npz_path: np.logical_or.reduce([f(npz_path) for f in filters])

    def point_loss(self):
        m, t = self.exp.model, self.exp.train
        if not m.points:
            return None
        return PointLoss(m.n_rho + 2, float(t.point_loss_weight),
                         float(t.lcfs_loss_weight), tuple(t.point_weights))

    def setup_model(self, stats=None, seed=None):
        model = build_model(self.exp.model).to(self.dist_env.device)
        if self.init_run is not None:
            from src.model.artifact import load_artifact
            src = self.exp.data.projdb / "runs" / self.init_run / f"s{int(seed)}" / "artifact.pt"
            art = load_artifact(src)
            model.load_state_dict(art["weights"], strict=True)
        if model.contact_snap is not None:
            if stats is None:
                raise ValueError("a contact_wall_band_mm model needs the normalization stats")
            model.contact_snap.set_normalization(*stats)
        if model.contact_head is not None:
            if stats is None:
                raise ValueError("a contact_head model needs the normalization stats")
            model.contact_head.set_normalization(*stats)
        return model, self.wrap_ddp(model)

    def make_optimizer(self, ddp_model):
        return torch.optim.AdamW(ddp_model.parameters(), lr=self.exp.train.lr,
                                 weight_decay=self.exp.train.weight_decay)

    def lr_at(self, epoch):
        """Linear warm-up, then half-cosine decay."""
        cfg = self.exp.train
        n_epochs, warmup, lr = int(cfg.epochs), int(cfg.warmup), float(cfg.lr)
        if epoch < warmup:
            return lr * (epoch + 1) / warmup
        return lr * 0.5 * (1 + math.cos(math.pi * (epoch - warmup)
                                        / max(n_epochs - warmup, 1)))

    def model_train(self, epoch, ddp_model, optimizer, train_loader,
                    accumulation, context):
        for group in optimizer.param_groups:
            group["lr"] = self.lr_at(epoch)
        train_loader.sampler.set_epoch(epoch)
        ddp_model.train()
        for group in _accumulation_groups(train_loader, accumulation):
            backward_accumulation_group(
                ddp_model, group, optimizer, self.dist_env, context.seconds,
                int(self.exp.model.arch.depth),
                float(self.exp.train.gradient_clip), self.point_loss(),
                self.lcfs_loss, self.gmag)

    @torch.no_grad()
    def eval(self, ddp_model, validation_loader, context):
        env, depth = self.dist_env, int(self.exp.model.arch.depth)
        if self.gmag is not None:
            return self._eval_gmag(ddp_model, validation_loader, context)
        point_loss = self.point_loss()
        if point_loss is not None:
            return self._eval_points(ddp_model, validation_loader, context, point_loss)
        ddp_model.eval()
        numerator_sum, denominator_sum = 0.0, 0.0
        for batch in validation_loader:
            attention = layer_attention_mask(
                batch.time.to(env.device), batch.history_valid.to(env.device),
                batch.real.to(env.device), context.seconds, depth)
            pred = ddp_model(batch.features.to(env.device),
                             batch.position.to(env.device), attn_mask=attention)
            numerator, denominator = lcfs_numerator(
                pred, batch.target.to(env.device),
                batch.loss_mask.to(env.device), self.lcfs_loss)
            numerator_sum += float(numerator)
            denominator_sum += float(denominator)
        num_t = torch.tensor(numerator_sum, device=env.device)
        den_t = torch.tensor(denominator_sum, device=env.device)
        if env.world_size > 1:
            torch.distributed.all_reduce(num_t, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(den_t, op=torch.distributed.ReduceOp.SUM)
        return float(num_t) / max(float(den_t), 1.0)

    def _eval_gmag(self, ddp_model, validation_loader, context):
        env, depth = self.dist_env, int(self.exp.model.arch.depth)
        ddp_model.eval()
        sums = torch.zeros(2, dtype=torch.float64, device=env.device)
        for batch in validation_loader:
            attention = layer_attention_mask(
                batch.time.to(env.device), batch.history_valid.to(env.device),
                batch.real.to(env.device), context.seconds, depth)
            pred = ddp_model(batch.features.to(env.device),
                             batch.position.to(env.device), attn_mask=attention)
            raw_m = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
            c_aux = raw_m.contact_head.last_aux if raw_m.contact_head is not None else None
            pm = None if batch.point_mask is None else batch.point_mask.to(env.device)
            num, den = self.gmag.numerator(pred, batch.target.to(env.device),
                                           batch.loss_mask.to(env.device), pm,
                                           contact_aux=c_aux, training=False)
            sums += torch.stack([num, den]).double()
        if env.world_size > 1:
            torch.distributed.all_reduce(sums, op=torch.distributed.ReduceOp.SUM)
        return float(sums[0]) / max(float(sums[1]), 1.0)

    def _eval_points(self, ddp_model, validation_loader, context, point_loss):
        env, depth = self.dist_env, int(self.exp.model.arch.depth)
        n_lcfs = point_loss.n_lcfs
        ddp_model.eval()
        sums = torch.zeros(4, dtype=torch.float64, device=env.device)
        for batch in validation_loader:
            attention = layer_attention_mask(
                batch.time.to(env.device), batch.history_valid.to(env.device),
                batch.real.to(env.device), context.seconds, depth)
            pred = ddp_model(batch.features.to(env.device),
                             batch.position.to(env.device), attn_mask=attention)
            target = batch.target.to(env.device)
            num, den = lcfs_numerator(pred[..., :n_lcfs], target[..., :n_lcfs],
                                      batch.loss_mask.to(env.device), self.lcfs_loss)
            pnum, pden = masked_point_numerator(
                pred, target, batch.point_mask.to(env.device), n_lcfs,
                point_loss.per_point)
            sums += torch.stack([num, den, pnum, pden]).double()
        if env.world_size > 1:
            torch.distributed.all_reduce(sums, op=torch.distributed.ReduceOp.SUM)
        num, den, pnum, pden = (float(x) for x in sums)
        loss = (point_loss.lcfs_weight * num) / max(den, 1.0)
        if pden > 0:
            loss += point_scale(point_loss.weight, n_lcfs) * pnum / pden
        return loss

    def fit(self, seed, split, stats):
        """Train one seed; returns ``(model, result)`` with best-epoch weights."""
        self.setup()
        exp, env = self.exp, self.dist_env
        context = context_level(exp.model.context)
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        accumulation, _effective = microbatch_contract(
            exp.train.effective_global_batch, env.world_size,
            exp.train.microbatch_per_rank)
        train_loader, validation_loader = build_loaders(
            exp.data.npz, split.train, split.validation,
            context, stats[:2], stats[2:], exp.train.microbatch_per_rank,
            int(seed), env, exp.model.n_rho, exp.model.score_block,
            exp.model.points, self.exclude_rows(), exp.model.antenna_input,
            exp.model.lcfs_layout, exp.model.beli_input)
        model, ddp_model = self.setup_model(stats, seed=seed)
        optimizer = self.make_optimizer(ddp_model)
        self.gmag = None
        if exp.model.anchor:
            t = exp.train
            self.gmag = GmagLoss(exp.model.n_rho, stats[2], stats[3], env.device,
                                 t.lcfs_loss_weight, t.chamfer_loss_weight,
                                 t.anchor_loss_weight, t.point_loss_weight,
                                 t.huber_delta_mm, t.gmag_loss_form)
        elif exp.train.lcfs_loss_space == "points_huber":
            t = exp.train
            self.gmag = UniformHuberLoss(
                exp.model.n_rho, stats[2], stats[3], env.device,
                n_points=len(exp.model.points), lcfs_weight=t.lcfs_loss_weight,
                chamfer_weight=t.chamfer_loss_weight, point_weight=t.point_loss_weight,
                point_weights=t.point_weights, huber_delta=t.huber_delta_mm)
        self.lcfs_loss = None
        if exp.train.lcfs_loss_space == "points":
            self.lcfs_loss = LcfsPointLoss(exp.model.n_rho, stats[2], stats[3], env.device)

        n_epochs, patience = int(exp.train.epochs), int(exp.train.patience)
        _assert_equal_batch_groups(
            math.ceil(len(train_loader) / max(int(accumulation), 1)), env)
        torch.manual_seed(int(seed) + 10_000 * env.rank)
        torch.cuda.manual_seed_all(int(seed) + 10_000 * env.rank)

        best, best_state, best_epoch, bad, stop_epoch = 1e9, None, -1, 0, n_epochs - 1
        for epoch in range(n_epochs):
            self.model_train(epoch, ddp_model, optimizer, train_loader,
                             accumulation, context)
            val_loss = self.eval(ddp_model, validation_loader, context)
            if val_loss < best - 1e-7:
                best, best_epoch, bad = val_loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    stop_epoch = epoch
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        return model, {
            "best_val_mse": float(best),
            "best_epoch": int(best_epoch),
            "epochs_completed": int(epoch) + 1,
            "stop_epoch": int(stop_epoch),
        }

    def run_dir(self, seed):
        return self.exp.data.projdb / "runs" / self.exp.run_name / f"s{seed}"

    def save(self, seed, model, result, split, stats):
        exp, out = self.exp, self.run_dir(seed)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        return save_artifact(
            out / "artifact.pt", model_state=model.state_dict(),
            normalization=dict(zip(("feature_mean", "feature_std",
                                    "target_mean", "target_std"), stats)),
            model_config=exp.model.to_dict(),
            experiment_config=exp.to_dict(), seed=int(seed), training=result,
            provenance={
                "model_config_sha256": config_sha256(exp.model.to_dict()),
                "experiment_config_sha256": config_sha256(exp.to_dict()),
                "split_sha256": split.sha256,
                "source": "trained"})

    def run_train(self):
        self.setup()
        try:
            existing = [str(d) for d in map(self.run_dir, self.exp.seeds) if d.exists()]
            if existing and not self.overwrite:
                raise FileExistsError(
                    f"run directories already exist (pass --overwrite to replace): {existing}")
            exp = self.exp
            split = load_split(exp.split, exp.data.npz)
            stats = normalization(exp.data.npz, split.train, exp.model.n_rho,
                                  exp.model.points, exp.model.antenna_input,
                                  exp.model.lcfs_layout, exp.model.beli_input)
            written = []
            for seed in exp.seeds:
                model, result = self.fit(seed, split, stats)
                if result["best_epoch"] < 0:
                    raise RuntimeError(
                        f"seed {seed}: no epoch reached a finite validation loss in "
                        f"{result['epochs_completed']} epoch(s)")
                if self.dist_env.is_main:
                    written.append(self.save(seed, model, result, split, stats))
            return written
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


def train_seed(exp, seed, split, stats, dist_env):
    return ModelTrain(exp, dist_env=dist_env).fit(seed, split, stats)


def train_experiment(exp, overwrite=False, init_run=None):
    return ModelTrain(exp, overwrite=overwrite, init_run=init_run).run_train()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="train.py",
        description="Train every seed of an experiment YAML "
                    "(run under torchrun for multi-GPU).")
    ap.add_argument("experiment")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--init-run", default=None,
                    help="fine-tune: initialize each seed from ProjDB/runs/<init_run>/s<seed>/artifact.pt")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for path in train_experiment(load_experiment(args.experiment),
                                 overwrite=args.overwrite,
                                 init_run=args.init_run):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
