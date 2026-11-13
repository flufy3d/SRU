"""CLDA phase 2 hook: identity-fitted head swap.

The view-bank stacks and 7-D warp are unchanged.  Only the base mesh path
changes (plus optional identity control maps).  This module intentionally does
not generate previews while the identity head is missing.
"""
from __future__ import annotations

import json
from pathlib import Path

from .clda_viewbank import gate_bank, render_bank, target_actual, target_clay_yaw
from .identity import IdentityHeadMissing, identity_manifest, resolve_identity_head

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "data/residual/mingyue_vita/canonical/phase2"
BANK_ROOT = ROOT / "data/residual/mingyue_vita/canonical/phase1c"


def prepare() -> dict:
    PHASE2.mkdir(parents=True, exist_ok=True)
    try:
        head = resolve_identity_head()
    except IdentityHeadMissing as exc:
        plan = {"version": "clda-v6-phase2-plan", "status": "blocked", "reason": str(exc),
                "checked": ["data/base_family/head_anime_mingyue_h1/mesh.npz", "data/base_family/head_anime_mingyue/mesh.npz",
                            "data/base_family/head_anime_mingyue_identity/mesh.npz",
                            "NRU_IDENTITY_HEAD_MESH", "NRU_IDENTITY_HEAD_DEFORM"],
                "vita_unchanged": True, "previews_generated": False}
        (PHASE2 / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        return plan
    bank_manifest = BANK_ROOT / "manifest.json"
    if not bank_manifest.is_file():
        plan = {"version": "clda-v6-phase2-plan", "status": "blocked", "reason": "phase1c view bank missing",
                "previews_generated": False}
    else:
        bank = json.loads(bank_manifest.read_text(encoding="utf-8"))
        plan = {"version": "clda-v6-phase2-plan", "status": "ready",
                "identity": identity_manifest(head),
                "base_mesh": str(head.mesh_path),
                "control_root": str(head.control_root) if head.control_root else None,
                "view_bank": str(bank_manifest), "views": [v["name"] for v in bank["views"]],
                "use_clay_h3": False,
                "note": "identity mesh supplies the base; clay material is applied to identity geometry; clay_h3 images are not reused",
                "previews_generated": False}
    (PHASE2 / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def render_previews() -> dict:
    head = resolve_identity_head()
    bank_manifest = BANK_ROOT / "manifest.json"
    if not bank_manifest.is_file():
        raise FileNotFoundError("phase1c view bank missing")
    bank = json.loads(bank_manifest.read_text(encoding="utf-8"))["views"]
    out = PHASE2 / "previews_phase2"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for yaw in (0, 20, -20, 30, -30):
        c7, cam, R, C = target_clay_yaw(yaw)
        img, _ = render_bank(bank, c7, cam, R, C, clip="pilot_05_heldout", frame=0,
                             stack_root=BANK_ROOT, base_mesh=head.mesh_path, use_clay_h3=False)
        from PIL import Image
        p = out / f"yaw_{yaw:+03d}.png"
        Image.fromarray(img).save(p)
        results[f"yaw_{yaw:+03d}"] = gate_bank(bank, "pilot_05_heldout", 0, p, synthetic_yaw=yaw,
                                               stack_root=BANK_ROOT, base_mesh=head.mesh_path, use_clay_h3=False)
    for name, clip, frame in (("three_quarter_actual", "pilot_04_turn_pitch", 13),
                              ("side_actual", "pilot_08_heldout_turn", 33)):
        c7, cam, R, C = target_actual(clip, frame)
        img, _ = render_bank(bank, c7, cam, R, C, clip=clip, frame=frame,
                             stack_root=BANK_ROOT, base_mesh=head.mesh_path, use_clay_h3=False)
        from PIL import Image
        p = out / f"{name}.png"
        Image.fromarray(img).save(p)
        results[name] = gate_bank(bank, clip, frame, p, stack_root=BANK_ROOT,
                                  base_mesh=head.mesh_path, use_clay_h3=False)
    plan = prepare()
    plan["previews_generated"] = True
    plan["gate_results"] = results
    (PHASE2 / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan
