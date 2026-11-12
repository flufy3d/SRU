"""QAT for the bfp integer program (:mod:`nru.bfp`).

The fake forward runs the float parameters through the *same* quantizers the
exporter applies -- INT8 weight rows on frozen scales, INT8 tables, the
per-frame folded conv0 rows, shared-exponent mantissas, fixed-point
pre-activations, the 8-bit composition -- with straight-through gradients.
Every scale is frozen before training and stored in the checkpoint, so
``python -m nru.bfp --checkpoint <qat>.pth`` exports exactly the grids the
weights were trained on.

The loss is a pure float-teacher distillation (``MSE(qat, float)``): the
quantized model is asked to reproduce the float model, not to refit the data.
That is the recipe the mixed-precision A3 stage settled on (free QAT against
the ground truth drifted the mocap domain by 1.2 dB), and it needs no images:
training batches are motion vectors.

CLI::

    python -m nru.bfp_qat --checkpoint runs/a2p_512_final/best.pth \
        --out runs/<run> --data-root data/pool512 --frame-bits 16 \
        --steps 800 --scope decoder
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bfp import (
    BB,
    FR,
    GB,
    LO,
    LOF,
    PB,
    PBF,
    bfp_thresholds,
    collect_stats,
    default_cfg,
    derive_scales,
    export_bfp,
)

__all__ = ["BfpQat", "run_bfp_qat", "main"]

SCOPES = {
    "decoder": ("renderer.char_decoder", "renderer.scene_decoder", "renderer.char_film", "renderer.scene_film"),
    "tables": ("renderer.char_feature_table", "renderer.scene_feature_table"),
    "basis": ("renderer.char_dyn_basis",),
    "frame": ("frame_net.",),
}


def _rnd(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.floor(x.abs() + 0.5)


def _ste(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return x + (q - x).detach()


def _fix(x: torch.Tensor, bits: int) -> torch.Tensor:
    unit = 2.0 ** (-bits)
    return _ste(x, _rnd(x / unit) * unit)


def _rows(w: torch.Tensor, ws: torch.Tensor, qmax: int = 127) -> torch.Tensor:
    """Per-output-row INT grid (``w`` already carries its input units)."""
    s = ws.reshape((-1,) + (1,) * (w.dim() - 1))
    return _ste(w, _rnd(w / s).clamp(-qmax, qmax) * s)


def _blocks(w: torch.Tensor, ws: torch.Tensor, wk: torch.Tensor) -> torch.Tensor:
    """INT8 mantissas on the block grid ``ws[o] * 2**-wk[o, g]`` (conv2/conv4)."""
    flat = w.reshape(w.shape[0], -1)
    per = flat.shape[1] // wk.shape[1]
    s = ws[:, None] * torch.exp2(-wk.repeat_interleave(per, dim=1))
    return _ste(flat, _rnd(flat / s).clamp(-127, 127) * s).reshape(w.shape)


class BfpQat(nn.Module):
    """Fake-quant forward of the bfp program over a trainable float model."""

    def __init__(self, model: nn.Module, scales: Mapping[str, Any], cfg: Mapping[str, Any]) -> None:
        super().__init__()
        self.model = model
        self.cfg = dict(cfg)
        self.config = model.to_config()
        self.fb = int(self.cfg["frame_bits"])
        for name, value in scales.items():
            self.register_buffer(
                "s_" + name.replace(".", "_"),
                torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float32),
                persistent=False,
            )
        self.register_buffer(
            "thr_in",
            torch.as_tensor(bfp_thresholds(127, int(self.cfg["jmax_in"])), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "thr_hid",
            torch.as_tensor(bfp_thresholds(255, int(self.cfg["jmax_hid"])), dtype=torch.float32),
            persistent=False,
        )

    def s(self, name: str) -> torch.Tensor:
        return getattr(self, "s_" + name.replace(".", "_"))

    # -- quantizers -----------------------------------------------------------
    def _linear(self, x, module: nn.Linear, unit, ws) -> torch.Tensor:
        """INT8 rows on ``ws`` for inputs in units of ``unit``; INT32 bias."""
        w = _rows(module.weight * unit[None, :], ws) / unit[None, :]
        b = _ste(module.bias, _rnd(module.bias / ws) * ws)
        return F.linear(x, w, b)

    def _frame_act(self, a: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
        h = _fix(F.silu(_fix(a, PBF)), PBF)
        if self.fb == 16:
            return h.clamp(-8.0, 8.0 - 2.0**-PBF)
        off = LOF * 2.0**-PBF
        q = _rnd((h + off) / unit).clamp(0, 255)
        return _ste(h, q * unit - off)

    def _warp(self, v: torch.Tensor, key: str) -> torch.Tensor:
        if self.fb == 16:
            return v                         # accumulator -> Q16 offset directly
        unit, lo = self.s(f"{key}.u"), self.s(f"{key}.lo")
        zp = _rnd(-lo / unit)
        q = (_rnd(v / unit) + zp).clamp(0, 255)
        return _ste(v, (q - zp) * unit)

    def _table(self, table: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        s = scale.reshape(-1, 1, 1)
        return _ste(table, _rnd(table / s).clamp(-127, 127) * s)

    def _mantissa(self, f: torch.Tensor, groups: int, thr: torch.Tensor, qmin: int, qmax: int):
        """Integer-valued ``f`` -> ``q << j`` with one exponent per group/pixel."""
        batch, channels, height, width = f.shape
        per = channels // groups
        mag = f.detach().abs().view(batch, groups, per, height, width).amax(dim=2)
        step = torch.exp2(torch.bucketize(mag, thr).to(f.dtype)).repeat_interleave(per, dim=1)
        return _rnd(f / step).clamp(qmin, qmax) * step

    def _hidden(self, v: torch.Tensor) -> torch.Tensor:
        """SiLU on the fixed-point pre-activation, unsigned shared-exponent out."""
        h = F.silu(_fix(v, PB))
        u = _rnd(h * float(1 << PB)) + LO
        q = self._mantissa(u, int(self.cfg["g_hid"]), self.thr_hid, 0, 255)
        return _ste(h, (q - LO) / float(1 << PB))

    # -- forward --------------------------------------------------------------
    def forward(self, motion_input: torch.Tensor, resolution=None) -> dict[str, torch.Tensor]:
        model, r, fn = self.model, self.model.renderer, self.model.frame_net
        if resolution is None:
            height, width = self.config.get("resolution", (512, 512))
        elif isinstance(resolution, (int, np.integer)):
            height = width = int(resolution)
        else:
            height, width = int(resolution[0]), int(resolution[1])
        batch = motion_input.shape[0]
        c = int(model.channels)
        qf = 127 if self.fb == 8 else 32767

        # FrameNet
        s_in = self.s("f.in")
        x = _ste(motion_input, _rnd(motion_input / s_in).clamp(-qf, qf) * s_in)
        h = self._frame_act(self._linear(x, fn.trunk[0], s_in, self.s("f.t0.ws")), self.s("f.h0.u"))
        h = self._frame_act(self._linear(h, fn.trunk[2], self.s("f.h0.u"), self.s("f.t2.ws")), self.s("f.h1.u"))
        u1 = self.s("f.h1.u")
        z = self._linear(h, fn.z_head, u1, self.s("f.z.ws"))
        uz = self.s("f.z.u")
        z = _ste(z, _rnd(z / uz).clamp(-qf, qf) * uz)
        g = model.warp_grid
        cw = self._warp(self._linear(h, fn.char_warp_head, u1, self.s("f.cw.ws")), "f.cw").view(batch, 2, g, g)
        sw = self._warp(self._linear(h, fn.scene_warp_head, u1, self.s("f.sw.ws")), "f.sw").view(batch, 2, g, g)

        base = r._base_grid(batch, height, width, x.device, x.dtype)
        cgrid = r._warp_grid(cw, height, width, base)
        sgrid = r._warp_grid(sw, height, width, base)

        def sample(name, grid):
            table = self._table(getattr(r, f"{name}_feature_table"), self.s(f"{name}.tab"))
            return F.grid_sample(
                table.unsqueeze(0).expand(batch, -1, -1, -1), grid,
                mode="bilinear", padding_mode="border", align_corners=True,
            )

        cfeat = sample("char", cgrid)
        sfeat = sample("scene", sgrid)
        if model.dyn_basis:
            ud, sb = self.s("f.dyn.u"), self.s("dyn.basis")
            d = self._linear(h, fn.dyn_head, u1, self.s("f.dyn.ws")) / ud
            d = _ste(d, _rnd(d).clamp(-127, 127))
            basis = r.char_dyn_basis * ud[:, None, None, None] / sb[None, :, None, None]
            basis = _ste(basis, _rnd(basis).clamp(-127, 127))
            acc = torch.einsum("bk,kchw->bchw", d, basis)
            amax = acc.detach().abs().amax(dim=(2, 3), keepdim=True).clamp_min(1.0)
            table = _ste(acc, _rnd(acc * 127.0 / amax).clamp(-127, 127) * amax / 127.0)
            table = table * sb[None, :, None, None]
            local = (cgrid - r.dyn_center.to(cgrid.dtype)) / r.dyn_half.to(cgrid.dtype)
            dfeat = F.grid_sample(table, local, mode="bilinear", padding_mode="zeros", align_corners=True)
            taper = ((1.0 - local.abs()) * 10.0).clamp(0.0, 1.0)
            cfeat = cfeat + dfeat * (taper[..., 0] * taper[..., 1]).unsqueeze(1)

        qm = 127 if self.fb == 8 else 32767

        def branch(name: str, feat: torch.Tensor) -> torch.Tensor:
            u_in = self.s(f"{name}.in")
            fnorm = feat / u_in[None, :, None, None]
            fint = _rnd(fnorm * float(1 << FR))
            fq = self._mantissa(fint, int(self.cfg["g_in"]), self.thr_in, -127, 127) / float(1 << FR)
            fq = _ste(fnorm, fq)

            film = getattr(r, f"{name}_film")
            gb = self._linear(z, film, uz, self.s(f"{name}.film.ws"))
            gain = _fix(1.0 + gb[:, :c], GB)
            ub = u_in * 2.0**-BB
            beta = gb[:, c:]
            beta = _ste(beta, _rnd(beta / ub) * ub)

            dec = getattr(r, f"{name}_decoder")
            wm_scale = self.s(f"{name}.c0.wm")
            w0 = dec[0].weight[:, :, 0, 0]
            wm = _rows(w0 * u_in[None, :], wm_scale, qm)              # master rows (W * u_in)
            prod = wm[None] * gain[:, None, :]                        # (B, O, C)
            row = (prod.detach().abs().amax(dim=2, keepdim=True) / 127.0).clamp_min(1e-12)
            wf = _ste(prod, _rnd(prod / row).clamp(-127, 127) * row)
            bgrid = wm_scale * 2.0**-BB
            b0 = _ste(dec[0].bias, _rnd(dec[0].bias / bgrid) * bgrid)
            bias = b0[None] + torch.einsum("oc,bc->bo", wm, beta / u_in[None, :])
            v = torch.einsum("boc,bchw->bohw", wf, fq) + bias[:, :, None, None]
            for idx in (2, 4):
                hq = self._hidden(v)
                ws = self.s(f"{name}.c{idx}.ws")
                w = _blocks(dec[idx].weight, ws, self.s(f"{name}.c{idx}.wk"))
                grid_b = ws * 2.0 ** (-PB - int(self.cfg["kw"]))
                b = _ste(dec[idx].bias, _rnd(dec[idx].bias / grid_b) * grid_b)
                v = F.conv2d(hq, w, b)
            p = torch.sigmoid(_fix(v, PB))
            return _ste(p, _rnd(p * 255.0).clamp(0, 255) / 255.0)

        cp = branch("char", cfeat)
        sp = branch("scene", sfeat)
        alpha = cp[:, 3:4]
        image = alpha * cp[:, :3] + (1.0 - alpha) * sp
        image = _ste(image, _rnd(image * 255.0).clamp(0, 255) / 255.0)
        return {"image": image, "alpha": alpha, "char_rgb": cp[:, :3], "scene_rgb": sp}

    # -- keep latent weights inside their grids ---------------------------------
    @torch.no_grad()
    def project(self) -> None:
        """Clamp trainable tensors to the range their frozen grid can represent."""
        model, r, fn = self.model, self.model.renderer, self.model.frame_net
        qm = 127 if self.fb == 8 else 32767

        def rows(module, unit, ws, qmax=127):
            lim = (qmax * ws)[:, None] / unit[None, :]
            w = module.weight
            flat = w.view(w.shape[0], -1)
            flat.copy_(torch.maximum(torch.minimum(flat, lim), -lim))

        rows(fn.trunk[0], self.s("f.in"), self.s("f.t0.ws"))
        rows(fn.trunk[2], self.s("f.h0.u"), self.s("f.t2.ws"))
        u1 = self.s("f.h1.u")
        rows(fn.z_head, u1, self.s("f.z.ws"))
        rows(fn.char_warp_head, u1, self.s("f.cw.ws"))
        rows(fn.scene_warp_head, u1, self.s("f.sw.ws"))
        if model.dyn_basis:
            rows(fn.dyn_head, u1, self.s("f.dyn.ws"))
            lim = 127.0 * self.s("dyn.basis")[None, :, None, None] / self.s("f.dyn.u")[:, None, None, None]
            r.char_dyn_basis.copy_(torch.maximum(torch.minimum(r.char_dyn_basis, lim), -lim))
        for name in ("char", "scene"):
            table = getattr(r, f"{name}_feature_table")
            lim = (127.0 * self.s(f"{name}.tab")).reshape(-1, 1, 1)
            table.copy_(torch.maximum(torch.minimum(table, lim), -lim))
            rows(getattr(r, f"{name}_film"), self.s("f.z.u"), self.s(f"{name}.film.ws"))
            dec = getattr(r, f"{name}_decoder")
            rows(dec[0], self.s(f"{name}.in"), self.s(f"{name}.c0.wm"), qm)
            for idx in (2, 4):
                wk = self.s(f"{name}.c{idx}.wk")
                w = dec[idx].weight
                flat = w.view(w.shape[0], -1)
                per = flat.shape[1] // wk.shape[1]
                lim = 127.0 * self.s(f"{name}.c{idx}.ws")[:, None] * torch.exp2(
                    -wk.repeat_interleave(per, dim=1)
                )
                flat.copy_(torch.maximum(torch.minimum(flat, lim), -lim))


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


@torch.no_grad()
def _validate(qat: BfpQat, teacher: nn.Module, val: Mapping[str, torch.Tensor], resolution, batch: int = 4):
    """Held-out frames: quantization noise vs the float teacher and PSNR vs GT."""
    was = qat.training
    qat.eval()
    noise, pq, pf = [], [], []
    for i in range(0, val["x"].shape[0], batch):
        x = val["x"][i : i + batch]
        target = val["img"][i : i + batch]
        fo = teacher(x, resolution=resolution)["image"].clamp(0, 1)
        qo = qat(x, resolution=resolution)["image"].clamp(0, 1)
        noise.append(((qo - fo) ** 2).flatten(1).mean(1))
        pq.append(-10.0 * torch.log10(((qo - target) ** 2).flatten(1).mean(1)))
        pf.append(-10.0 * torch.log10(((fo - target) ** 2).flatten(1).mean(1)))
    qat.train(was)
    noise = torch.cat(noise).mean().item()
    return {
        "noise_mse": noise,
        "noise_db": -10.0 * math.log10(max(noise, 1e-12)),
        "psnr": torch.cat(pq).mean().item(),
        "float_psnr": torch.cat(pf).mean().item(),
    }


def _save(path: Path, qat: BfpQat, scales: Mapping[str, Any], log: dict) -> None:
    payload = {
        "model": {k: v.detach().cpu() for k, v in qat.model.state_dict().items()},
        "model_config": qat.config,
        "config": {"model": qat.config},
        "bfp": {
            "cfg": qat.cfg,
            "scales": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in scales.items()},
        },
        "qat_log": log,
    }
    torch.save(payload, path)


def run_bfp_qat(
    model: nn.Module,
    teacher: nn.Module,
    scales: Mapping[str, Any],
    cfg: Mapping[str, Any],
    bank: torch.Tensor,
    *,
    out_dir: str | Path,
    val: Mapping[str, torch.Tensor] | None = None,
    scope: Sequence[str] = ("decoder",),
    steps: int = 800,
    batch_size: int = 4,
    lr: float = 5e-4,
    min_lr_ratio: float = 0.05,
    lr_mult: Mapping[str, float] | None = None,
    grad_clip: float = 1.0,
    val_every: int = 100,
    log_every: int = 50,
    seed: int = 0,
    resolution=(512, 512),
    device="cuda",
    mix: float = 0.0,
) -> dict[str, Any]:
    """``mix``: probability of replacing a training vector by a random convex
    combination of two bank vectors.  The teacher labels any input, so this
    widens the coverage of the motion space for free."""
    device = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qat = BfpQat(model, scales, cfg).to(device)
    qat.train()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    lr_mult = dict(lr_mult or {})
    groups = []
    for p in qat.parameters():
        p.requires_grad_(False)
    for key in scope:
        if key not in SCOPES:
            raise ValueError(f"unknown scope {key!r}; choose from {sorted(SCOPES)}")
        params = [p for n, p in qat.model.named_parameters() if any(n.startswith(pre) for pre in SCOPES[key])]
        for p in params:
            p.requires_grad_(True)
        groups.append({"params": params, "base_lr": float(lr) * float(lr_mult.get(key, 1.0)), "name": key})
    trainable = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.Adam([{"params": g["params"], "lr": g["base_lr"]} for g in groups])
    warmup = min(100, max(1, steps // 20))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bank = bank.to(device)
    log: dict[str, Any] = {"scope": list(scope), "steps": int(steps), "lr": float(lr), "val": []}
    best = float("inf")
    if val is not None:
        v0 = _validate(qat, teacher, val, resolution)
        log["val"].append({"step": 0, **v0})
        print(f"[bfp-qat] step 0 val noise {v0['noise_db']:.3f} dB  psnr {v0['psnr']:.4f} (float {v0['float_psnr']:.4f})", flush=True)
        best = v0["noise_mse"]
        _save(out_dir / "qat_best.pth", qat, scales, log)
        log["best_step"] = 0
    started = time.time()
    running = []
    for step in range(1, steps + 1):
        f = factor(step - 1)
        for group, pg in zip(groups, optimizer.param_groups):
            pg["lr"] = group["base_lr"] * f
        idx = torch.randint(0, bank.shape[0], (batch_size,), generator=gen).to(device)
        x = bank[idx]
        if mix > 0.0:
            other = bank[torch.randint(0, bank.shape[0], (batch_size,), generator=gen).to(device)]
            t = torch.rand(batch_size, 1, generator=gen).to(device)
            use = (torch.rand(batch_size, 1, generator=gen) < mix).to(device)
            x = torch.where(use, x + (other - x) * t, x)
        with torch.no_grad():
            target = teacher(x, resolution=resolution)["image"]
        out = qat(x, resolution=resolution)["image"]
        loss = F.mse_loss(out, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip))
        optimizer.step()
        qat.project()
        running.append(float(loss.detach()))
        if step % log_every == 0:
            recent = float(np.mean(running[-log_every:]))
            print(
                f"[bfp-qat] step {step}/{steps} distill mse {recent:.3e} "
                f"({-10*math.log10(max(recent, 1e-12)):.2f} dB) lr x{f:.3f} "
                f"elapsed {time.time()-started:.0f}s",
                flush=True,
            )
        if val is not None and val_every and (step % val_every == 0 or step == steps):
            v = _validate(qat, teacher, val, resolution)
            log["val"].append({"step": step, **v})
            tag = ""
            if v["noise_mse"] < best:
                best = v["noise_mse"]
                log["best_step"] = step
                _save(out_dir / "qat_best.pth", qat, scales, log)
                tag = "  *best*"
            print(f"[bfp-qat] step {step} val noise {v['noise_db']:.3f} dB  psnr {v['psnr']:.4f}{tag}", flush=True)
    _save(out_dir / "qat_last.pth", qat, scales, log)
    (out_dir / "qat_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    return log


def main(argv: Sequence[str] | None = None) -> int:
    from .data import ClipDataset
    from .evaluate import load_checkpoint_model
    from .train import _split_entries

    parser = argparse.ArgumentParser(description="Distillation QAT for the bfp INT8 program.")
    parser.add_argument("--checkpoint", required=True, help="float checkpoint (also the teacher)")
    parser.add_argument("--init", default=None, help="optional bfp QAT checkpoint to continue from")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root", default="data/pool512")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--bank", type=int, default=20000)
    parser.add_argument("--calib-frames", type=int, default=64)
    parser.add_argument("--val-frames", type=int, default=64)
    parser.add_argument("--frame-bits", type=int, default=16, choices=(8, 16))
    parser.add_argument("--g-in", type=int, default=8)
    parser.add_argument("--g-hid", type=int, default=16)
    parser.add_argument("--scope", nargs="+", default=["decoder"], choices=sorted(SCOPES))
    parser.add_argument("--lr-mult", nargs="*", default=[], help="scope=multiplier, e.g. tables=10")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mix", type=float, default=0.0,
                        help="probability of training on a convex mix of two motion vectors")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    res = (args.resolution, args.resolution)

    teacher, _c, _p = load_checkpoint_model(args.checkpoint, device=device)
    model, _c, payload = load_checkpoint_model(args.init or args.checkpoint, device=device)
    base = ClipDataset(args.data_root, split="train", resolution=args.resolution, load_mask=False)
    train_entries, val_entries = _split_entries(base.clips, float(args.val_fraction))
    x_all = np.concatenate(
        [np.concatenate([c.motion, c.velocity], axis=1) for c in train_entries], axis=0
    ).astype(np.float32)

    def pick(count):
        if count <= 0 or count >= len(x_all):
            return x_all
        return x_all[np.linspace(0, len(x_all) - 1, count).round().astype(int)]

    meta = payload.get("bfp") if isinstance(payload, dict) else None
    if meta:
        cfg = default_cfg(**meta["cfg"])
        scales = {k: np.asarray(v, dtype=np.float64) for k, v in meta["scales"].items()}
        print("[bfp-qat] continuing on the frozen scales of", args.init)
    else:
        cfg = default_cfg(frame_bits=args.frame_bits, g_in=args.g_in, g_hid=args.g_hid)
        stats = collect_stats(teacher, pick(args.bank), pick(args.calib_frames), resolution=res, device=device)
        scales = derive_scales(teacher.state_dict(), stats, cfg, teacher.to_config())

    val = None
    if args.val_frames > 0 and val_entries:
        val_ds = ClipDataset(args.data_root, split="train", resolution=args.resolution, load_mask=False, entries=val_entries)
        picks = np.linspace(0, len(val_ds) - 1, args.val_frames).round().astype(int)
        xs, imgs = [], []
        for i in picks:
            s = val_ds[int(i)]
            xs.append(torch.cat([s["motion"], s["velocity"]]))
            imgs.append(s["image"])
        val = {"x": torch.stack(xs).to(device), "img": torch.stack(imgs).to(device)}
        print(f"[bfp-qat] held-out val: {len(val_entries)} clips, {len(picks)} frames")

    lr_mult = {}
    for item in args.lr_mult:
        key, value = item.split("=")
        lr_mult[key] = float(value)
    print(
        f"[bfp-qat] train vectors {len(x_all)} scope={args.scope} steps={args.steps} "
        f"batch={args.batch_size} lr={args.lr} lr_mult={lr_mult} cfg={cfg}"
    )
    log = run_bfp_qat(
        model, teacher, scales, cfg, torch.from_numpy(x_all),
        out_dir=args.out, val=val, scope=args.scope, steps=args.steps,
        batch_size=args.batch_size, lr=args.lr, min_lr_ratio=args.min_lr_ratio,
        lr_mult=lr_mult, val_every=args.val_every, log_every=args.log_every,
        seed=args.seed, resolution=res, device=device, mix=args.mix,
    )
    for tag in ("best", "last"):
        ckpt = Path(args.out) / f"qat_{tag}.pth"
        if not ckpt.exists():
            continue
        m, _c, p = load_checkpoint_model(ckpt, device="cpu")
        export_bfp(
            m, None, Path(args.out) / f"int8_{tag}", cfg=p["bfp"]["cfg"], scales=p["bfp"]["scales"],
            resolution=res, checkpoint=ckpt,
        )
    print(f"[bfp-qat] done; best step {log.get('best_step')}; exported int8_best / int8_last under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
