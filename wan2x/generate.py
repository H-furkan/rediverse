#!/usr/bin/env python
"""Dev-set renders: teacher or student arm, with the ReDiverse FT / TF arms at student step 1; VBench naming,
shared-directory workers.

  teacher   the family's teacher, UniPC 50 at the repo flow shift, CFG 5 against the card's negative prompt
  <student> a wan2x student with its official sampling contract (wan2x.config), guidance 1

Clip k of VBench prompt i starts from the initial noise of rediverse.seeds.prompt_seed(i, k) (= wan_eval_seed(i, k);
for wan2.1 identical to wan_latent), drawn first on one CPU generator; a re-noising student's step noises are the next
draws of that generator (wan2x.model.clip_noise). Teacher and students therefore share the initial noise per clip.
Clips -> <REDIVERSE_OUT>/<family>/dev/<set>/videos/<prompt>-<k>.mp4 (float32 VAE, H.264 CRF 17), final latents ->
.../latents/v{i:03d}_k{k}.pt, meta.json per set. Workers may share a set (O_EXCL claims, --reverse).

  python -m wan2x.generate --arm teacher --family wan2.1-1.3b
  python -m wan2x.generate --arm dmad-1.3b
  # the released DMAD-1.3B setting (adapter with lora_B x 0.5 baked in, TF band 2), as the project page:
  python -m wan2x.generate --arm dmad-1.3b --adapter <rediverse_ft_0000200_Bx0.5.pth> --tf-band 2 \
      --set-name dmad-1.3b_rd2_b27_s200_Bx0.5
(one prompt with the released .safetensors file: wan2x/hub/generate_dmad.py)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from rediverse import claims, seeds, video_io
from rediverse.data import VBENCH_300, parse_ids, read_prompts
from wan2x import config as C
from wan2x import model as M


def attach_ft(model, path: str, block: int, st: dict = None):
    """The trained ReDiverse-FT LoRA (wan2x.train checkpoint: {'lora': {peft param name: fp32}}) on the student, with
    the training config (rank / alpha from rediverse.data, targets blocks 0..l). Every key must load; lora_B non-zero."""
    from peft import LoraConfig
    from rediverse import data
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["lora"]
    if st is not None:                       # the checkpoint must belong to this student, site and tau
        meta = ck.get("meta") or {}
        assert meta.get("student") == st["name"], f"{path}: adapter of {meta.get('student')!r}, not {st['name']!r}"
        assert meta.get("site") == f"blocks.{block}", f"{path}: site {meta.get('site')!r} != blocks.{block}"
        assert (meta.get("tau") or {}).get("k") == M.tau(st)["k"], f"{path}: tau {meta.get('tau')} != {M.tau(st)}"
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=data.LORA_RANK, lora_alpha=data.LORA_ALPHA, target_modules=C.lora_targets(block)))
    for n, p_ in model.named_parameters():      # float32 LoRA, as trained (peft casts the input to the LoRA dtype)
        if "lora_" in n:
            p_.data = p_.data.float()
    own = {n for n, _ in model.named_parameters() if "lora_" in n}
    assert set(sd) == own, f"adapter keys differ: file-only {sorted(set(sd) - own)[:3]}, model-only {sorted(own - set(sd))[:3]}"
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and not [k for k in missing if "lora_" in k], (unexpected[:3], missing[:3])
    nz = sum(1 for k, v in sd.items() if "lora_B" in k and float(v.abs().sum()) > 0)
    assert nz > 0, "every lora_B is zero: untrained adapter"
    print(f"[wan2x] FT adapter {path}: step {ck.get('step')}, {len(sd)} tensors, {nz} non-zero lora_B", flush=True)
    return model.eval().requires_grad_(False), ck.get("step")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=["teacher"] + list(C.STUDENTS))
    ap.add_argument("--family", default=None, choices=list(C.FAMILIES), help="required for --arm teacher")
    ap.add_argument("--prompt-ids", default=",".join(map(str, C.DEV_PROMPTS)))
    ap.add_argument("--clips", type=int, default=C.DEV_CLIPS)
    ap.add_argument("--set-name", default=None, help="default: the arm name")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--wait", type=float, default=0.0,
                    help="after rendering, wait up to this many hours for clips other workers claimed (exit 2 if missing)")
    ap.add_argument("--adapter", default=None, help="ReDiverse-FT checkpoint (.pth from wan2x.train): FT at step 1 only")
    ap.add_argument("--tf-band", type=float, default=None, help="ReDiverse-TF: alpha ~ U[-band, band] at step 1, block l")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = a.device
    fam = C.family(C.arm_family(a.arm, a.family))
    st = None if a.arm == "teacher" else C.student(a.arm)
    texts = read_prompts(VBENCH_300)
    ids = parse_ids(a.prompt_ids)[::-1 if a.reverse else 1]
    sdir = os.path.join(C.dev_dir(fam["name"]), a.set_name or a.arm)
    vdir, ldir = os.path.join(sdir, "videos"), os.path.join(sdir, "latents")
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(ldir, exist_ok=True)
    work = [(i, k) for i in ids for k in range(a.clips) if not os.path.exists(video_io.clip_path(vdir, texts[i], k))]
    print(f"[wan2x/{a.arm}] {fam['name']}: {len(work)} clips to render -> {sdir}", flush=True)
    if not work:
        print(f"[wan2x/{a.arm}] set complete", flush=True)
        return
    M.ensure_contexts(fam, ids, dev, texts)
    model = M.load_teacher(fam, dev) if st is None else M.load_student(st, dev)
    ft_step, pc = None, None
    if a.adapter or a.tf_band is not None:
        assert st is not None, "FT / TF arms need a student"
        block = C.L_CHOSEN[st["name"]]
        if a.adapter:
            model, ft_step = attach_ft(model, a.adapter, block, st)
        if a.tf_band is not None:
            from rediverse import directions as D
            pc = dict(U=None, s=None, alpha=None, step=0)

            def tf_hook(_m, _i, out):
                if pc["step"] != 0:
                    return None
                return out + D.tf_offset(pc["alpha"], pc["s"], pc["U"]).reshape(out.shape).to(out.dtype)
            model.blocks[block].register_forward_hook(tf_hook)
    neg = M.load_ctx(C.neg_ctx_path(fam["name"]), fam["neg"]).to(dev) if st is None else None
    meta = dict(arm=a.arm, family=fam["name"], code_hash=M.code_hash(), torch=torch.__version__,
                teacher=dict(repo=fam["teacher_repo"], rev=fam["teacher_rev"]),
                geometry=dict(frames=fam["frames"], height=fam["height"], width=fam["width"], fps=fam["fps"],
                              latent=list(fam["latent_shape"])),
                prompt_ids=parse_ids(a.prompt_ids), clips=a.clips,
                seed_rule="CPU generator prompt_seed(i, k) = 1000000 + i*100003 + k: initial noise, then re-noise draws",
                vae="float32, z * latents_std + latents_mean", encoding="libx264 CRF 17 yuv420p")
    if st is None:
        meta["sampling"] = dict(kind="UniPC", steps=fam["teacher_steps"], flow_shift=fam["teacher_shift"],
                                guidance=fam["teacher_guidance"], negative_prompt=fam["neg"], timestep="1-D float32")
    else:
        meta["sampling"] = dict(kind=st["sampler"], schedule=M.student_schedule(st), guidance=1.0, repo=st["repo"],
                                rev=st["rev"], file=st.get("file"))
    if a.adapter or a.tf_band is not None:
        meta["rediverse"] = dict(block=C.L_CHOSEN[st["name"]], ft=a.adapter, ft_step=ft_step, ft_gate="student step 1 only",
                                 tf_band=a.tf_band, tf_dirs=C.direction_dir(st["name"]) if a.tf_band is not None else None,
                                 tf_alpha_seed="rediverse.seeds.tf_alphas(prompt_idx, clip): 7000000 + i*1009 + k")
    M.write_json(os.path.join(sdir, f"meta_{os.getpid()}.json"), meta)
    t0, done = time.time(), 0
    for i, k in work:
        path = video_io.clip_path(vdir, texts[i], k)
        if os.path.exists(path) or not claims.claim(path, C.CLAIM_EXPIRY_S):
            continue
        emb = M.load_ctx(C.ctx_path(fam["name"], i), texts[i]).to(dev)
        if pc is not None and pc.get("prompt") != i:
            from rediverse import directions as D
            dfile = D.direction_file(C.direction_dir(st["name"]), i, "v")
            dm = torch.load(dfile, map_location="cpu", mmap=True, weights_only=False)
            want = dict(k=M.tau(st)["k"], block=C.L_CHOSEN[st["name"]], student=st["name"], prompt_idx=i)
            bad = {kk: (dm.get(kk), v) for kk, v in want.items() if dm.get(kk) != v}
            assert not bad, f"{dfile} does not match this arm: {bad}"
            del dm
            pc["U"], pc["s"] = D.load_directions(dfile, C.N_DIR, dev, prompt=texts[i])
            pc["prompt"] = i
        init, noises = M.clip_noise(fam, seeds.prompt_seed(i, k), 0 if st is None else M.n_renoise(st))
        with torch.no_grad():
            if st is None:
                z = M.sample_teacher(fam, model, init, emb, neg, dev)
            else:
                if a.adapter:
                    model.enable_adapters()
                if pc is not None:
                    pc["alpha"] = seeds.tf_alphas(i, k, k=C.N_DIR, a=a.tf_band).to(dev)
                    pc["step"] = 0

                def step_hook(kk):
                    if pc is not None:
                        pc["step"] = kk
                    if a.adapter and kk == 1:
                        model.disable_adapters()          # FT acts at the first student step only
                z = M.sample_student(st, model, init, noises, emb, dev, step_hook=step_hook)
            v = np.asarray(M.decode(fam, z, dev))[0]
        assert v.shape[0] == fam["frames"], f"decoded {v.shape[0]} frames"
        lp = os.path.join(ldir, f"v{i:03d}_k{k}.pt")
        torch.save(z.float().cpu(), lp + f".tmp{os.getpid()}")
        os.replace(lp + f".tmp{os.getpid()}", lp)
        video_io.write_mp4(v, path, fam["fps"])
        done += 1
        el = time.time() - t0
        print(f"  [{done}/{len(work)}] {el / done:.0f} s/clip  v{i:03d} #{k}  {texts[i][:50]!r}", flush=True)
    print(f"[wan2x/{a.arm}] done {done} clips in {(time.time() - t0) / 3600:.2f} h", flush=True)
    t1 = time.time()
    while True:
        missing = [(i, k) for i in ids for k in range(a.clips) if not os.path.exists(video_io.clip_path(vdir, texts[i], k))]
        if not missing:
            break
        if a.wait <= 0:          # a helper without --wait: the remaining clips belong to other workers' claims
            print(f"[wan2x/{a.arm}] {len(missing)} clips claimed by other workers; not waiting (--wait 0)", flush=True)
            return
        if time.time() - t1 > a.wait * 3600:
            raise SystemExit(f"[wan2x/{a.arm}] {len(missing)} clips missing (claimed elsewhere?), e.g. {missing[:3]}")
        time.sleep(60)
    print(f"[wan2x/{a.arm}] set complete: {len(ids) * a.clips} clips", flush=True)


if __name__ == "__main__":
    main()
