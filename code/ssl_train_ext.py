"""
ssl_train_ext.py - adds SimSiam and Barlow Twins to ssl_train.py (SSL Wave 1a, second queue).

ssl_train.py is used by the running queue and is NOT modified. This file imports it, registers two more
methods in its tables and calls its main(), so data, views, LARS, schedule, evaluation, checkpoints, logs
and resume are exactly the same code as for the first four methods.

    simsiam  projector 512-2048(BN)-2048(BN)-2048(BN, no affine), predictor 2048-512(BN)-2048,
             loss -cos(p, stopgrad z) symmetrised / 2, SGD lr 0.5 momentum 0.9 wd 1e-5 (all params),
             predictor at a constant lr 0.5 (solo-learn static_lr), symmetric_weak aug       (solo-learn cifar)
    barlow   projector 512-2048(BN)-2048(BN)-2048, loss on batch-standardised z: on-diagonal (1 - c)^2 +
             0.0051 x off-diagonal c^2, x 0.1, LARS lr 0.3 wd 1e-4, asymmetric aug               (solo-learn cifar)
Same as the other four: batch 256, warmup 10 epochs from 3e-5 then cosine (per step), fp32, seed 777,
no horizontal flip, scene-region views (see ssl_train.py).

    python ssl_train_ext.py --method simsiam --epochs 50 --workers 2 --gate-margin -1 --knn-every 10

Wave 3 (Track S) adds four more methods the same way (solo-learn CIFAR recipes; DenseCL written from the paper):
    moco     MoCo v2+: projector 512-2048-256, queue 32,768, t 0.2, symmetric loss, EMA tau 0.99 -> 1,
             SGD lr 0.3 momentum 0.9 wd 1e-4, symmetric_weak aug
    swav     projector 512-2048(BN)-128, 3,000 prototypes (weight-normalised), t 0.1, Sinkhorn 3 iterations eps 0.05,
             queue 3,840 from epoch round(0.05 x epochs) [Unified] (solo-learn: 50 of 1,000), prototypes frozen
             2 epochs, LARS lr 0.6 wd 1e-6, symmetric aug
    densecl  MoCo v2 global branch + dense branch (1x1 conv 512-2048-256 on the 3 x 3 layer4 map), positive = key
             cell with the highest backbone-feature cosine, dense queue of mean-pooled keys, 0.5 / 0.5, t 0.2,
             queues 32,768, tau 0.99, SGD lr 0.3 wd 1e-4, symmetric_weak aug
    dinofix  ssl_train.DINO with the Wave 3 fixes for the Wave 1 head collapse (loss = ln 4096): 256 prototypes,
             teacher temperature 0.04 -> 0.07 over the first 30 % of epochs, gradient clipping 3.0 per parameter;
             last layer frozen in epoch 1, LARS lr 0.3 wd 1e-6, EMA 0.9995, asymmetric aug
Wave 3 diagnostics (one "diag epoch" line per epoch in the ssl log): swav assignment entropy, densecl global / dense
loss, dinofix teacher temperature / entropy / prototypes used.

    PHYSICAL_AI_ROOT=~/SSL_Wave3 python ssl_train_ext.py --method moco --epochs 50 --workers 8
    python ssl_train_ext.py --method moco --cpu-smoke --tag smoke_s_moco          # 3 CPU steps, no GPU
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

if "--cpu-smoke" in sys.argv:
    os.environ.setdefault("PHYSICAL_AI_ROOT", str(Path.home() / "SSL_Wave1"))

import torch                                            # noqa: E402
import torch.nn as nn                                   # noqa: E402
import torch.nn.functional as F                         # noqa: E402

import ssl_train as S                                   # noqa: E402

# symmetric_weak (solo-learn cifar): rrc 0.08, brightness / contrast 0.4, jitter 0.8, blur 0.5, no solarize
S.AUGS["symmetric_weak"] = [(0.08, 0.4, 0.4, 0.8, 0.5, 0.0)] * 2
S.RECIPES["simsiam"] = dict(lr=0.5, wd=1e-5, aug="symmetric_weak", optimizer="sgd, predictor static lr")
S.RECIPES["barlow"] = dict(lr=0.3, wd=1e-4, aug="asymmetric")

_PREDICTOR_IDS = set()


class SimSiam(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = S.resnet18()
        self.projector = nn.Sequential(
            nn.Linear(512, 2048, bias=False), nn.BatchNorm1d(2048), nn.ReLU(),
            nn.Linear(2048, 2048, bias=False), nn.BatchNorm1d(2048), nn.ReLU(),
            nn.Linear(2048, 2048), nn.BatchNorm1d(2048, affine=False))
        self.projector[6].bias.requires_grad = False          # followed by BN (as solo-learn)
        self.predictor = nn.Sequential(nn.Linear(2048, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(),
                                       nn.Linear(512, 2048))
        _PREDICTOR_IDS.update(id(p) for p in self.predictor.parameters())

    def forward(self, v1, v2, state):
        f1, f2 = self.backbone(v1), self.backbone(v2)
        z1, z2 = self.projector(f1), self.projector(f2)
        p1, p2 = self.predictor(z1), self.predictor(z2)
        loss = (-F.cosine_similarity(p1, z2.detach(), dim=-1).mean()
                - F.cosine_similarity(p2, z1.detach(), dim=-1).mean()) / 2
        return loss, f1


class BarlowTwins(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = S.resnet18()
        self.projector = nn.Sequential(nn.Linear(512, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
                                       nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
                                       nn.Linear(2048, 2048))

    def forward(self, v1, v2, state):
        f1, f2 = self.backbone(v1), self.backbone(v2)
        z1, z2 = self.projector(f1), self.projector(f2)
        n = z1.shape[0]

        def std(z):                                           # = BatchNorm1d(affine=False) in train mode
            return (z - z.mean(0)) / torch.sqrt(z.var(0, unbiased=False) + 1e-5)

        c = std(z1).t() @ std(z2) / n
        on = (torch.diagonal(c) - 1).pow(2).sum()
        off = c.pow(2).sum() - torch.diagonal(c).pow(2).sum()
        return 0.1 * (on + 0.0051 * off), f1


class SGDStaticPredictor(torch.optim.SGD):
    """SGD whose 'static' group keeps a constant lr even though ssl_train.py rewrites every group's lr."""

    def step(self, closure=None):
        for g in self.param_groups:
            if g.get("static_lr") is not None:
                g["lr"] = g["static_lr"]
        return super().step(closure)


_LARS = S.LARS


def make_optimizer(params, lr, weight_decay):
    params = list(params)
    if _PREDICTOR_IDS and any(id(p) in _PREDICTOR_IDS for p in params):          # SimSiam
        pred = [p for p in params if id(p) in _PREDICTOR_IDS]
        rest = [p for p in params if id(p) not in _PREDICTOR_IDS]
        return SGDStaticPredictor([{"params": rest, "static_lr": None},
                                   {"params": pred, "static_lr": lr}],
                                  lr=lr, momentum=0.9, weight_decay=weight_decay)
    return _LARS(params, lr=lr, weight_decay=weight_decay)


S.MODELS["simsiam"] = SimSiam
S.MODELS["barlow"] = BarlowTwins
S.LARS = make_optimizer          # ssl_train.main() builds its optimizer through this name


# ================================================================================================ Wave 3 (Track S)
CFG = {"method": None, "spe": 1, "epochs": 1}
PRE_STEP = []                                            # callables run inside optimizer.step(), before the update
DIAG = []                                                # callables returning a diag string at epoch end

S.RECIPES["moco"] = dict(lr=0.3, wd=1e-4, aug="symmetric_weak", tau=0.99, optimizer="sgd")
S.RECIPES["swav"] = dict(lr=0.6, wd=1e-6, aug="symmetric")
S.RECIPES["densecl"] = dict(lr=0.3, wd=1e-4, aug="symmetric_weak", tau=0.99, optimizer="sgd")
S.RECIPES["dinofix"] = dict(lr=0.3, wd=1e-6, aug="asymmetric", tau=0.9995)


# ------------------------------------------------------------------------------------------------ losses
def infonce(q, k, queue, t):
    """MoCo loss (solo-learn mocov2plus_loss_func): q, k [N, D] normalised, queue [D, K]."""
    pos = torch.einsum("nc,nc->n", q, k).unsqueeze(-1)
    neg = torch.einsum("nc,ck->nk", q, queue)
    logits = torch.cat([pos, neg], dim=1) / t
    return F.cross_entropy(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))


@torch.no_grad()
def sinkhorn(scores, n_iters=3, eps=0.05):
    """solo-learn SinkhornKnopp (1 process): scores [B, K] -> assignments [B, K], rows sum to 1."""
    Q = torch.exp(scores / eps).t()
    B, K = Q.shape[1], Q.shape[0]
    Q /= Q.sum()
    for _ in range(n_iters):
        Q /= Q.sum(dim=1, keepdim=True)
        Q /= K
        Q /= Q.sum(dim=0, keepdim=True)
        Q /= B
    Q *= B
    return Q.t()


def swav_loss(preds, assigns, t=0.1):
    losses = []
    for v1, a in enumerate(assigns):
        for v2 in range(len(preds)):
            if v2 != v1:
                losses.append(-torch.mean(torch.sum(a * F.log_softmax(preds[v2] / t, dim=1), dim=1)))
    return sum(losses) / len(losses)


def dense_match(qb, kb):
    """qb, kb [B, C, S] backbone maps (any scale) -> index [B, S] of the most similar key cell for each query cell."""
    sim = torch.einsum("bcs,bct->bst", F.normalize(qb, dim=1), F.normalize(kb, dim=1))
    return sim.argmax(dim=2)


def dense_infonce(qd, kd_matched, queue, t):
    """qd, kd_matched [B, D, S] normalised; queue [D, K]."""
    pos = (qd * kd_matched).sum(1)                                     # [B, S]
    neg = torch.einsum("bds,dk->bsk", qd, queue)                       # [B, S, K]
    logits = torch.cat([pos.unsqueeze(-1), neg], dim=-1).flatten(0, 1) / t
    return F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=qd.device))


def trunk(bb, x):
    x = bb.maxpool(bb.relu(bb.bn1(bb.conv1(x))))
    return bb.layer4(bb.layer3(bb.layer2(bb.layer1(x))))


def mlp(i, h, o, bn=False):
    mid = [nn.Linear(i, h)] + ([nn.BatchNorm1d(h)] if bn else []) + [nn.ReLU()]
    return nn.Sequential(*mid, nn.Linear(h, o))


def freeze(*mods):
    for m in mods:
        for p in m.parameters():
            p.requires_grad = False


# ------------------------------------------------------------------------------------------------ models
class _Stepper(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def tick(self):
        if self.training:
            self.step += 1
        return int(self.step)

    def epoch(self):                                   # epoch index (0-based) of the step just taken
        return max(0, int(self.step) - 1) // max(1, CFG["spe"])


class MoCo(_Stepper):
    def __init__(self, K=32768, t=0.2):
        super().__init__()
        self.t, self.K = t, K
        self.backbone, self.projector = S.resnet18(), mlp(512, 2048, 256)
        self.m_backbone, self.m_projector = copy.deepcopy(self.backbone), copy.deepcopy(self.projector)
        freeze(self.m_backbone, self.m_projector)
        self.register_buffer("queue", F.normalize(torch.randn(2, 256, K), dim=1))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))

    def momentum_pairs(self):
        return [(self.backbone, self.m_backbone), (self.projector, self.m_projector)]

    @torch.no_grad()
    def _enqueue(self, keys):                          # keys [2, N, D]
        n, p = keys.shape[1], int(self.ptr)
        idx = (torch.arange(n, device=keys.device) + p) % self.K
        self.queue[:, :, idx] = keys.permute(0, 2, 1)
        self.ptr.fill_((p + n) % self.K)

    def forward(self, v1, v2, state):
        self.tick()
        f1, f2 = self.backbone(v1), self.backbone(v2)
        q1, q2 = F.normalize(self.projector(f1), dim=1), F.normalize(self.projector(f2), dim=1)
        with torch.no_grad():
            k1 = F.normalize(self.m_projector(self.m_backbone(v1)), dim=1)
            k2 = F.normalize(self.m_projector(self.m_backbone(v2)), dim=1)
        queue = self.queue.clone().detach()
        loss = (infonce(q1, k2, queue[1], self.t) + infonce(q2, k1, queue[0], self.t)) / 2
        if self.training:
            self._enqueue(torch.stack([k1, k2]))
        return loss, f1


class SwAV(_Stepper):
    def __init__(self, n_proto=3000, queue_size=3840, t=0.1, freeze_epochs=2):
        super().__init__()
        self.t, self.freeze_epochs = t, freeze_epochs
        self.backbone, self.projector = S.resnet18(), mlp(512, 2048, 128, bn=True)
        self.proto_v = nn.Parameter(torch.empty(n_proto, 128))        # weight_norm(Linear) with g fixed at 1
        nn.init.kaiming_uniform_(self.proto_v, a=math.sqrt(5))
        self.register_buffer("queue", torch.zeros(2, queue_size, 128))
        self.last_entropy = float("nan")
        PRE_STEP.append(self._pre_step)
        DIAG.append(lambda: f"swav assignment entropy {self.last_entropy:.3f} (ln K {math.log(n_proto):.3f}), "
                            f"queue {'on' if self.epoch() >= self.queue_start() else 'off'}")

    def queue_start(self):
        return max(1, round(0.05 * CFG["epochs"]))

    def protos(self, z):
        return z @ F.normalize(self.proto_v, dim=1).t()

    def _pre_step(self):
        if self.epoch() < self.freeze_epochs:
            self.proto_v.grad = None

    def forward(self, v1, v2, state):
        self.tick()
        f1, f2 = self.backbone(v1), self.backbone(v2)
        z = [F.normalize(self.projector(f1), dim=1), F.normalize(self.projector(f2), dim=1)]
        p = [self.protos(z[0]), self.protos(z[1])]
        bs = p[0].shape[0]
        assigns = []
        for i, pi in enumerate(p):
            pq = pi.detach()
            if self.epoch() >= self.queue_start() and self.queue.abs().sum() > 0:
                pq = torch.cat([pq, self.protos(self.queue[i]).detach()])
            assigns.append(sinkhorn(pq)[:bs])
        loss = swav_loss(p, assigns, self.t)
        with torch.no_grad():
            a = assigns[0].clamp_min(1e-12)
            self.last_entropy = float(-(a * a.log()).sum(1).mean())
            if self.training:
                zz = torch.stack(z).detach()
                n = zz.shape[1]
                self.queue[:, n:] = self.queue[:, :-n].clone()
                self.queue[:, :n] = zz[:, : self.queue.shape[1]]
        return loss, f1


class DenseCL(_Stepper):
    def __init__(self, K=32768, t=0.2, lam=0.5):
        super().__init__()
        self.t, self.K, self.lam = t, K, lam
        self.backbone, self.projector = S.resnet18(), mlp(512, 2048, 256)
        self.dense = nn.Sequential(nn.Conv2d(512, 2048, 1), nn.ReLU(), nn.Conv2d(2048, 256, 1))
        self.m_backbone, self.m_projector, self.m_dense = (copy.deepcopy(self.backbone),
                                                           copy.deepcopy(self.projector), copy.deepcopy(self.dense))
        freeze(self.m_backbone, self.m_projector, self.m_dense)
        self.register_buffer("queue_g", F.normalize(torch.randn(256, K), dim=0))
        self.register_buffer("queue_d", F.normalize(torch.randn(256, K), dim=0))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.last = (float("nan"), float("nan"))
        DIAG.append(lambda: f"densecl global {self.last[0]:.4f} dense {self.last[1]:.4f}")

    def momentum_pairs(self):
        return [(self.backbone, self.m_backbone), (self.projector, self.m_projector), (self.dense, self.m_dense)]

    def forward(self, v1, v2, state):
        self.tick()
        m1 = trunk(self.backbone, v1)                                     # [B, 512, 3, 3]
        f1 = torch.flatten(self.backbone.avgpool(m1), 1)
        q = F.normalize(self.projector(f1), dim=1)
        qd = F.normalize(self.dense(m1).flatten(2), dim=1)               # [B, 256, S]
        with torch.no_grad():
            m2 = trunk(self.m_backbone, v2)
            k = F.normalize(self.m_projector(torch.flatten(self.m_backbone.avgpool(m2), 1)), dim=1)
            kd = F.normalize(self.m_dense(m2).flatten(2), dim=1)
            idx = dense_match(m1.detach().flatten(2), m2.flatten(2))       # [B, S]
            kd_m = kd.gather(2, idx.unsqueeze(1).expand(-1, kd.shape[1], -1))
        lg = infonce(q, k, self.queue_g.clone().detach(), self.t)
        ld = dense_infonce(qd, kd_m, self.queue_d.clone().detach(), self.t)
        self.last = (float(lg), float(ld))
        if self.training:
            with torch.no_grad():
                n, p = k.shape[0], int(self.ptr)
                ii = (torch.arange(n, device=k.device) + p) % self.K
                self.queue_g[:, ii] = k.t()
                self.queue_d[:, ii] = F.normalize(kd.mean(dim=2), dim=1).t()
                self.ptr.fill_((p + n) % self.K)
        return (1 - self.lam) * lg + self.lam * ld, f1


class DINOFix(_Stepper):
    def __init__(self, n_proto=256, t_student=0.1, t0=0.04, t1=0.07, warm_frac=0.3, clip=3.0):
        super().__init__()
        self.ts, self.t0, self.t1, self.warm_frac, self.clip = t_student, t0, t1, warm_frac, clip
        self.n_proto = n_proto
        self.backbone, self.head = S.resnet18(), S.DINOHead(k=n_proto)
        self.m_backbone, self.m_head = copy.deepcopy(self.backbone), copy.deepcopy(self.head)
        freeze(self.m_backbone, self.m_head)
        self.register_buffer("center", torch.zeros(1, n_proto))
        self.stats = (float("nan"), 0, float("nan"))
        PRE_STEP.append(self._pre_step)
        DIAG.append(lambda: f"dinofix teacher t {self.stats[2]:.4f} teacher entropy {self.stats[0]:.3f} "
                            f"(ln K {math.log(self.n_proto):.3f}), prototypes used in batch {self.stats[1]}")

    def momentum_pairs(self):
        return [(self.backbone, self.m_backbone), (self.head, self.m_head)]

    def teacher_t(self, step):
        warm = max(1, round(self.warm_frac * CFG["epochs"] * CFG["spe"]))
        return self.t1 if step >= warm else self.t0 + (self.t1 - self.t0) * step / warm

    def _pre_step(self):
        for p in self.parameters():                          # DINO official clip_gradients (per parameter)
            if p.grad is not None:
                n = p.grad.norm(2)
                c = self.clip / (n + 1e-6)
                if c < 1:
                    p.grad.mul_(c)
        if self.epoch() < 1:                                 # freeze_last_layer = 1 epoch
            self.head.last.grad = None

    def forward(self, v1, v2, state):
        step = self.tick()
        tt = self.teacher_t(step - 1)
        f1, f2 = self.backbone(v1), self.backbone(v2)
        s = [self.head(f1) / self.ts, self.head(f2) / self.ts]
        with torch.no_grad():
            t_raw = torch.cat([self.m_head(self.m_backbone(v1)), self.m_head(self.m_backbone(v2))])
            tp = F.softmax((t_raw - self.center) / tt, dim=-1)
            t = tp.chunk(2)
            if self.training:
                self.center.mul_(0.9).add_(t_raw.mean(dim=0, keepdim=True), alpha=0.1)
            ent = float(-(tp * tp.clamp_min(1e-12).log()).sum(1).mean())
            self.stats = (ent, int(tp.argmax(1).unique().numel()), tt)
        loss = (torch.sum(-t[0] * F.log_softmax(s[1], dim=-1), dim=-1).mean()
                + torch.sum(-t[1] * F.log_softmax(s[0], dim=-1), dim=-1).mean()) / 2
        return loss, f1


S.MODELS.update(moco=MoCo, swav=SwAV, densecl=DenseCL, dinofix=DINOFix)


# ------------------------------------------------------------------------------------------------ optimizer
def make_optimizer_w3(params, lr, weight_decay):
    params = list(params)
    if S.RECIPES.get(CFG["method"], {}).get("optimizer") == "sgd":
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        opt = make_optimizer(params, lr, weight_decay)          # Wave 1 rule (LARS / SimSiam SGD)
    orig = opt.step

    def step(closure=None):
        for h in PRE_STEP:
            h()
        return orig()
    opt.step = step
    return opt


S.LARS = make_optimizer_w3       # Wave 3: same optimisers + per-step hooks (PRE_STEP)


def install_epoch_diag(log_path):
    """Append DIAG lines to the ssl log once per epoch (hooked on the step counter of the model)."""
    state = {"epoch": -1}

    def hook():
        ep = (CFG["step_seen"] - 1) // max(1, CFG["spe"]) if CFG.get("step_seen") else 0
        if (CFG.get("step_seen", 0) % max(1, CFG["spe"])) == 0 and ep != state["epoch"] and DIAG:
            state["epoch"] = ep
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  diag epoch {ep + 1}: " + "; ".join(d() for d in DIAG)
            print(line, flush=True)
            try:
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass
    return hook


# ------------------------------------------------------------------------------------------------ CPU smoke
def cpu_smoke(method, tag, steps=3, bs=16):
    from torch.utils.data import DataLoader
    torch.manual_seed(777)
    CFG.update(method=method, spe=2, epochs=2)
    out = Path.home() / "SSL_Wave3"
    (out / "runs" / tag).mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    rec = S.RECIPES[method]
    ds = S.SceneViews(rec["aug"], bs * steps)
    loader = DataLoader(ds, batch_size=bs, num_workers=0, drop_last=True)
    model = S.MODELS[method]()
    opt = S.LARS([p for p in model.parameters() if p.requires_grad], lr=rec["lr"], weight_decay=rec["wd"])
    model.train()
    losses = []
    for k, x in enumerate(loader):
        v1, v2 = S.to_input(x[:, 0], "cpu"), S.to_input(x[:, 1], "cpu")
        loss, f1 = model(v1, v2, None)
        assert torch.isfinite(loss), f"non-finite loss at step {k}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if hasattr(model, "momentum_pairs"):
            S.ema_update(model, k, steps, rec["tau"])
        losses.append(float(loss))
    diag = "; ".join(d() for d in DIAG)
    res = {"tag": tag, "method": method, "losses": losses, "collapse": S.collapse_index(f1), "diag": diag}
    (out / "runs" / tag / "result.json").write_text(json.dumps(res, indent=1))
    msg = f"SMOKE {method}: losses {[round(v, 4) for v in losses]}, collapse {res['collapse']:.2f}; {diag}"
    with open(out / "logs" / f"{tag}.log", "a", encoding="utf-8") as fh:
        fh.write(msg + f"\nDONE {tag}\n")
    print(msg)
    print(f"DONE {tag}")


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--method")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--samples-per-epoch", type=int, default=32768)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--tag", default=None)
    a, _ = ap.parse_known_args()
    if a.cpu_smoke:
        cpu_smoke(a.method, a.tag or f"smoke_{a.method}")
        return
    CFG["method"] = a.method
    CFG["epochs"] = 1 if a.smoke else a.epochs
    CFG["spe"] = 20 if a.smoke else a.samples_per_epoch // a.batch_size
    log_path = S.LOGS / f"ssl_{a.method}{'_smoke' if a.smoke else ''}.log"
    hook = install_epoch_diag(log_path)

    def count_steps():                     # runs inside optimizer.step(): one call per training step
        CFG["step_seen"] = CFG.get("step_seen", 0) + 1
        hook()
    PRE_STEP.append(count_steps)
    S.main()


if __name__ == "__main__":
    main()
