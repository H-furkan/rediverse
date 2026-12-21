#!/usr/bin/env python
"""Renders of the autoregressive (chunk-wise causal) Wan2.1 students through their OFFICIAL inference pipelines,
seed-matched to the bidirectional teacher's clips, with the ReDiverse arms (chunk 1, step 1 only).

  self-forcing  guandeh17/Self-Forcing @33593df3 (Apache-2.0): pipeline.CausalInferencePipeline,
                configs/self_forcing_dmd.yaml (+ default_config.yaml), checkpoint gdhe17/Self-Forcing
                checkpoints/self_forcing_dmd.pt, EMA weights (README: --use_ema); 3-latent-frame chunks, 4 warped steps
                per chunk, DMD re-noise, t = 0 KV context pass
  causvid14     lightx2v/Wan2.1-T2V-14B-CausVid @26f8908a causal_model.pt (flat native-key state dict). Its own LightX2V
                CausVid inference survives only at LightX2V @79842681 (configs/causvid/wan_t2v_causvid.json: 9 steps
                [999, 934, 862, 756, 603, 410, 250, 140, 74], sample_shift 8, 3-frame blocks x 7, 81 x 480 x 832, no
                CFG); the training was "modified from the CausVid repository", so the AR sampler of tianweiy/CausVid
                @adb6a5ec (minimal_inference: causvid.models.wan.causal_inference.InferencePipeline) is used with a 14B
                CausalWanModel (native Wan2.1-14B config) and that step list -- a reconstruction.

Official code is imported from user checkouts at the pinned commits (--code, or $SELF_FORCING_CODE /
$CAUSVID_CODE); nothing of it is copied here (CausVid is CC BY-NC-SA 4.0). Both repos load
"wan_models/Wan2.1-T2V-1.3B/..." relative to the working directory, so the build runs inside a work directory
(<REDIVERSE_CACHE or ~/.cache/rediverse>/ar_work) whose wan_models/Wan2.1-T2V-1.3B holds links into the Hugging Face
cache: config.json + diffusion_pytorch_model.safetensors of Wan-AI/Wan2.1-T2V-1.3B @37ec5126 and the native umT5 /
VAE / tokenizer of Wan-AI/Wan2.1-T2V-14B @a064a6c7 (byte-identical to the 1.3B repo's). CausVid-14B builds its 1.3B
bidirectional parent first (CausalWanDiffusionWrapper calls WanDiffusionWrapper.__init__), so it needs the same files.

Per clip k of prompt i: the initial noise is rediverse.seeds.wan_latent(prompt_seed(i, k)) (the teacher's noise)
permuted to the pipeline's frame-major [1, 21, 16, 60, 104]; the pipeline's re-noise draws (torch.randn_like on CUDA)
come from torch.manual_seed(prompt_seed(i, k)). The text condition is the wan2x UMT5 context (the teacher's),
injected in place of the pipeline's native T5. The output latents are decoded with the same float32 diffusers VAE as
every other arm (wan2x.model.decode). Attention: wan2x.sdpa_patch (exact masked SDPA, no flash-attn needed).
Deviation: the student is frame-chunk causal; the teacher is the bidirectional Wan2.1-T2V on the same 81 frames.

  python -m wan2x.ar_render --student self-forcing --set-name self-forcing_rd2_b27_s200 \
      --adapter <rediverse_ft_0000200.pth | .safetensors> --tf-band 2        (dev prompts x 8 clips)
  python -m wan2x.ar_render --student causvid14 --best-json <REDIVERSE_OUT>/results/best_causvid14.json \
      --prompt-ids 0,20,80,150,170,240 --set-name '{best}'
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

NATIVE_13B = ("Wan-AI/Wan2.1-T2V-1.3B", "37ec512624d61f7aa208f7ea8140a131f93afc9a")
NATIVE_14B = ("Wan-AI/Wan2.1-T2V-14B", "a064a6c71f5be440641209c07bf2a5ce7a2ff5e4")
# wan_models/Wan2.1-T2V-1.3B/<name> -> (repo, revision, path in the repo; a directory for the tokenizer)
WAN_MODELS_FILES = {
    "config.json": NATIVE_13B + ("config.json",),
    "diffusion_pytorch_model.safetensors": NATIVE_13B + ("diffusion_pytorch_model.safetensors",),
    "models_t5_umt5-xxl-enc-bf16.pth": NATIVE_14B + ("models_t5_umt5-xxl-enc-bf16.pth",),
    "Wan2.1_VAE.pth": NATIVE_14B + ("Wan2.1_VAE.pth",),
    "google": NATIVE_14B + ("google",),
}
# attention functions wan2x.sdpa_patch swaps in the official modules (the same list in every ReDiverse render)
SWAPPED = ["attention.flash_attention", "attention.attention", "model.flash_attention", "flash_attention",
           "clip.flash_attention", "causal_model.attention"]
STUDENTS = {
    "self-forcing": dict(code_env="SELF_FORCING_CODE", repo_url="https://github.com/guandeh17/Self-Forcing",
                         commit="33593df3e81fa3ec10239271dd2c100facac6de1", config="configs/self_forcing_dmd.yaml",
                         ckpt=("gdhe17/Self-Forcing", "2f8b779212da279d212c22a509b66ad6552f350e", "checkpoints/self_forcing_dmd.pt"),
                         ema=True, family="wan2.1-1.3b", kind="self_forcing",
                         sdpa_swaps=[f"wan.modules.{x}" for x in SWAPPED]),
    "causvid14": dict(code_env="CAUSVID_CODE", repo_url="https://github.com/tianweiy/CausVid",
                      commit="adb6a5ecd07666b4d0290042915c8406e6d5ce22", config="configs/wan_causal_dmd.yaml",
                      ckpt=("lightx2v/Wan2.1-T2V-14B-CausVid", "26f8908a91bacce5bdbef169c7fda76d75ba689f", "causal_model.pt"),
                      ema=None, family="wan2.1-14b", kind="causvid", size="14B",
                      steps=[999, 934, 862, 756, 603, 410, 250, 140, 74, 0],
                      sdpa_swaps=[f"causvid.models.wan.wan_base.modules.{x}" for x in SWAPPED[:-1]] +
                                 ["causvid.models.wan.causal_model.attention"]),
}


def release_claim(path):
    """Remove the claim lock of `path` (rediverse.claims layout <dir>/.claims/<name>.lock) so a crashed clip is not
    skipped by a rerun until the claim expires."""
    lock = os.path.join(os.path.dirname(path), ".claims", os.path.basename(path) + ".lock")
    if os.path.exists(lock) and not os.path.exists(path):
        os.remove(lock)


def cache_dir() -> str:
    return os.environ.get("REDIVERSE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "rediverse")


def hf_path(repo: str, rev: str, path: str) -> str:
    """Local path of a file (or directory) of a pinned Hub revision (downloaded on first use; HF_HUB_OFFLINE=1
    reads the cache only)."""
    from huggingface_hub import hf_hub_download, snapshot_download
    if "." in os.path.basename(path):
        return hf_hub_download(repo, path, revision=rev)
    return os.path.join(snapshot_download(repo, revision=rev, allow_patterns=[f"{path}/*"]), path)


def hf_snapshot(repo: str, rev: str, patterns) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=rev, allow_patterns=list(patterns))


def work_dir() -> str:
    """<cache>/ar_work with wan_models/Wan2.1-T2V-1.3B linked to the pinned Hub files (the official code's layout)."""
    root = os.path.join(cache_dir(), "ar_work")
    d = os.path.join(root, "wan_models", "Wan2.1-T2V-1.3B")
    os.makedirs(d, exist_ok=True)
    for name, (repo, rev, path) in WAN_MODELS_FILES.items():
        src = hf_path(repo, rev, path)
        assert os.path.exists(src), f"missing {src}"
        dst = os.path.join(d, name)
        if os.path.lexists(dst) and os.path.realpath(dst) != os.path.realpath(src):
            os.remove(dst)
        if not os.path.lexists(dst):
            os.symlink(src, dst)
    return root


def official_code(spec: dict, code: str = None) -> str:
    """The user's checkout of the official repository (--code or $<code_env>), at the pinned commit."""
    code = code or os.environ.get(spec["code_env"])
    if not code:
        raise SystemExit(f"set ${spec['code_env']} (or pass the checkout path) to a clone of {spec['repo_url']} at "
                         f"commit {spec['commit']}:\n  git clone {spec['repo_url']} && git -C {os.path.basename(spec['repo_url'])}"
                         f" checkout {spec['commit']}")
    code = os.path.abspath(os.path.expanduser(code))
    assert os.path.isdir(code), f"{code} is not a directory"
    if os.path.isdir(os.path.join(code, ".git")):
        head = subprocess.run(["git", "-C", code, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head and head != spec["commit"]:
            raise SystemExit(f"{code} is at {head}; the ReDiverse renders use {spec['commit']} "
                             f"(git -C {code} checkout {spec['commit']})")
    else:
        print(f"[ar] warning: {code} has no .git; it must hold {spec['repo_url']} @ {spec['commit']}", flush=True)
    return code


def build(spec, device, code=None):
    """The official pipeline on `device`, bf16, with the student checkpoint loaded strictly (see the module doc)."""
    code = official_code(spec, code)
    wd = work_dir()
    cwd = os.getcwd()
    os.chdir(wd)
    try:
        # the official repo ships its own top-level `wan` package; ours (repo wan/) is already imported by wan2x.model
        # and stays referenced there, so it is moved out of sys.modules while the official one loads
        ours = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "wan" or k.startswith("wan.")}
        if code in sys.path:
            sys.path.remove(code)
        sys.path.insert(0, code)
        import torch
        from omegaconf import OmegaConf
        _ = ours
        if spec["kind"] == "self_forcing":
            import wan as _official_wan
            assert os.path.abspath(_official_wan.__file__).startswith(code), _official_wan.__file__
            from pipeline import CausalInferencePipeline
            config = OmegaConf.merge(OmegaConf.load(os.path.join(code, "configs/default_config.yaml")),
                                     OmegaConf.load(os.path.join(code, spec["config"])))
            pipe = CausalInferencePipeline(config, device=device)
        else:
            from causvid.models.wan.causal_inference import InferencePipeline
            config = OmegaConf.load(os.path.join(code, spec["config"]))
            if spec.get("size") == "14B":
                import types
                from accelerate import init_empty_weights
                from causvid.models.wan.causal_model import CausalWanModel
                cfg14 = CausalWanModel.load_config(hf_snapshot(*NATIVE_14B, ["config.json"]))

                def build14(*_a, **_kw):          # replaces from_pretrained("wan_models/Wan2.1-T2V-1.3B/"): 14B skeleton on meta
                    with init_empty_weights():
                        return CausalWanModel.from_config(cfg14)
                CausalWanModel.from_pretrained = staticmethod(build14)
                config.denoising_step_list = list(spec["steps"])
            pipe = InferencePipeline(config, device=device)
            if spec.get("size") == "14B":
                H, NB = cfg14["num_heads"], cfg14["num_layers"]
                pipe.num_transformer_blocks = NB

                def kv(self, batch_size, dtype, device):
                    self.kv_cache1 = [{"k": torch.zeros([batch_size, 32760, H, 128], dtype=dtype, device=device),
                                       "v": torch.zeros([batch_size, 32760, H, 128], dtype=dtype, device=device)} for _ in range(NB)]

                def xa(self, batch_size, dtype, device):
                    self.crossattn_cache = [{"k": torch.zeros([batch_size, 512, H, 128], dtype=dtype, device=device),
                                             "v": torch.zeros([batch_size, 512, H, 128], dtype=dtype, device=device),
                                             "is_init": False} for _ in range(NB)]
                pipe._initialize_kv_cache = types.MethodType(kv, pipe)
                pipe._initialize_crossattn_cache = types.MethodType(xa, pipe)
        from huggingface_hub import hf_hub_download
        ck = hf_hub_download(spec["ckpt"][0], spec["ckpt"][2], revision=spec["ckpt"][1])
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        if spec.get("size") == "14B":                # flat native-key state dict into the meta skeleton
            pipe.generator.model.load_state_dict(sd, strict=True, assign=True)
            key, n = "causal_model.pt (flat, strict, assign)", len(sd)
        else:
            key = "generator_ema" if spec["ema"] else "generator"
            pipe.generator.load_state_dict(sd[key], strict=True)
            n = len(sd[key])
        pipe = pipe.to(dtype=torch.bfloat16)
    finally:
        os.chdir(cwd)
    return pipe, dict(ckpt=ck, key=key, keys_top=sorted(sd.keys())[:8], n_tensors=n, config=OmegaConf.to_container(config),
                      official_code=code, official_commit=spec["commit"])


def patch_attention(spec, device):
    """wan2x.sdpa_patch on the loaded official modules; the number of swapped names is that of every page render."""
    from wan2x import sdpa_patch
    swapped = sdpa_patch.patch()
    print(f"[ar] SDPA patch: {len(swapped)} swaps {swapped}; selftest {sdpa_patch.selftest(device)}", flush=True)
    assert swapped, "no Wan attention module found to patch"
    assert sorted(swapped) == sorted(spec["sdpa_swaps"]), f"swapped {swapped}, the renders swapped {spec['sdpa_swaps']}"
    return swapped


def rd_setup(a, pipe, fam, dev, dirs=None):
    """ReDiverse at chunk 1, step 1 only: a pre-hook on the generator opens the gate for its FIRST call of a clip that
    is at current_start 0 and timestep denoising_step_list[0] (chunk 1, step 1); FT = gated LoRA on blocks 0..l at
    --ft-scale, TF = alpha . s . U added to blocks[l]'s output (chunk-1 rows, 4,680 tokens); a post-hook closes it.
    a: student, adapter (training .pth or release .safetensors, or None), ft_scale, tf_band (None = no TF).
    rdc["enabled"] = False finds the site but applies nothing (the student alone, e.g. --compare)."""
    from rediverse import directions as D
    from wan2x import ar_rd
    st = a.student
    if st == "causvid14":                             # the 14B recipe lives in ar_rd_cv14 (same LoRA layout / gate)
        from wan2x import ar_rd_cv14
        block, ddir = ar_rd_cv14.BLOCK, ar_rd_cv14.direction_dir()
    else:
        assert st in ar_rd.AR, f"no ReDiverse recipe for {st}"
        block, ddir = ar_rd.AR[st]["block"], ar_rd.direction_dir(st)
    if dirs is not None:
        ddir = dirs
    gen = pipe.generator
    rdc = dict(band=a.tf_band, dirs=ddir if a.tf_band is not None else None, D=D, U=None, s=None,
               alpha=None, fired=0, on=False, loras=None, enabled=True)
    t_first = float(pipe.denoising_step_list[0])
    ad_meta = None
    if a.adapter:
        rdc["loras"] = ar_rd.attach_lora(gen.model, block)
        ad_meta = ar_rd.load_any_lora(rdc["loras"], a.adapter)
        assert ad_meta.get("student") == st and ad_meta.get("lora_blocks") == f"0..{block}", ad_meta.get("student")

    def pre(_m, args, kwargs):
        ts, cs = kwargs.get("timestep"), kwargs.get("current_start", 0)
        first = cs == 0 and ts is not None and float(ts.max()) == t_first and float(ts.min()) == t_first
        rdc["on"] = bool(first and rdc["fired"] == 0)
        if rdc["on"]:
            rdc["fired"] += 1
            if not rdc["enabled"]:
                rdc["on"] = False
            elif rdc["loras"] is not None:
                ar_rd.set_gate(rdc["loras"], a.ft_scale)

    def post(_m, _i, _o):
        if rdc["on"] and rdc["loras"] is not None:
            ar_rd.set_gate(rdc["loras"], 0.0)
        rdc["on"] = False
    gen.register_forward_pre_hook(pre, with_kwargs=True)
    gen.register_forward_hook(post)
    if a.tf_band is not None:
        def tf_hook(_m, _i, out):
            if not rdc["on"]:
                return None
            h = out[0] if isinstance(out, tuple) else out
            assert tuple(h.shape[1:]) == (ar_rd.ROWS, fam["dim"]), tuple(h.shape)
            h = h + D.tf_offset(rdc["alpha"], rdc["s"], rdc["U"]).reshape(h.shape).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        gen.model.blocks[block].register_forward_hook(tf_hook)
    rdc["meta"] = dict(student=st, block=block, gate="chunk 1, step 1 (first generator call: current_start 0, "
                       f"timestep {t_first})", adapter=a.adapter, ft_scale=a.ft_scale if a.adapter else None,
                       adapter_step=None if ad_meta is None else ad_meta.get("steps"), tf_band=a.tf_band, tf_dirs=rdc["dirs"],
                       tf_alpha_seed="rediverse.seeds.tf_alphas(prompt_idx, clip)", tools_hash=ar_rd.tools_hash())
    print(f"[ar] ReDiverse {rdc['meta']}", flush=True)
    return rdc


def install_context(pipe) -> dict:
    """The pipeline's text encoder returns ctx["emb"] (our UMT5 context) instead of encoding the prompt."""
    ctx = {}

    def text_forward(text_prompts):
        return {"prompt_embeds": ctx["emb"]}
    pipe.text_encoder.forward = text_forward
    return ctx


def render_clip(pipe, fam, rdc, text: str, i: int, k: int, dev):
    """Clip k of prompt index i (seed rule in the module doc) -> (latents [1, 16, 21, 60, 104] float32, uint8 video)."""
    import torch
    from rediverse import seeds
    from wan2x import model as M
    seed = seeds.prompt_seed(i, k)
    if rdc is not None:
        rdc["fired"] = 0
        if rdc["band"] is not None:
            rdc["alpha"] = seeds.tf_alphas(i, k, k=rdc["U"].shape[0], a=rdc["band"]).to(dev)
    init, _ = M.clip_noise(fam, seed, 0)          # the teacher's initial noise ([1, C, T, H, W]; = wan_latent for 2.1)
    noise = init.permute(0, 2, 1, 3, 4).contiguous().to(dev, torch.bfloat16)
    torch.manual_seed(seed)
    with torch.no_grad():
        _video, lat = pipe.inference(noise=noise, text_prompts=[text], return_latents=True)
        z = lat.permute(0, 2, 1, 3, 4).float()
        v = np.asarray(M.decode(fam, z, dev))[0]
    if rdc is not None:
        assert rdc["fired"] == 1, f"the chunk-1 step-1 gate fired {rdc['fired']} times"
    return z, v


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--student", required=True, choices=list(STUDENTS))
    ap.add_argument("--code", default=None, help="official checkout (default $SELF_FORCING_CODE / $CAUSVID_CODE)")
    ap.add_argument("--device", default="cuda:0")
    # ReDiverse arms (chunk 1, step 1 only). Without them the student renders exactly as the official pipeline.
    ap.add_argument("--prompt-ids", default=None, help="VBench ids (default: the dev prompts)")
    ap.add_argument("--set-name", default=None, help="set dir under <family>/dev (default: --student); may be ../more6/x")
    ap.add_argument("--adapter", default=None, help="ReDiverse-FT adapter (ar_rd train .pth or the release .safetensors)")
    ap.add_argument("--ft-scale", type=float, default=1.0, help="LoRA gate while active (0.5 = the B x 0.5 arm)")
    ap.add_argument("--tf-band", type=float, default=None, help="ReDiverse-TF: alpha ~ U[-band, band] at block l")
    ap.add_argument("--best-json", default=None, help="take adapter / ft-scale / tf-band from the best rule")
    a = ap.parse_args()
    spec = STUDENTS[a.student]
    import torch
    from rediverse import claims, video_io
    from rediverse.data import VBENCH_300, parse_ids, read_prompts
    from wan2x import config as C
    from wan2x import model as M
    fam = C.family(spec["family"])
    texts = read_prompts(VBENCH_300)
    ids = parse_ids(a.prompt_ids) if a.prompt_ids else list(C.DEV_PROMPTS)
    if a.best_json:                                   # the page arm picked by the best rule
        bj = json.load(open(a.best_json))
        assert bj["student"] == a.student, (bj["student"], a.student)
        a.adapter, a.ft_scale, a.tf_band = bj["adapter"], bj["ft_scale"] or 1.0, bj["tf_band"]
        if a.set_name and "{best}" in a.set_name:
            a.set_name = a.set_name.replace("{best}", bj["best"])
    rd = a.adapter is not None or a.tf_band is not None
    dev = a.device
    M.ensure_contexts(fam, ids, dev, texts)          # before the build (which swaps the official `wan` in)
    sdir = os.path.abspath(os.path.normpath(os.path.join(C.dev_dir(fam["name"]), a.set_name or a.student)))
    pipe, info = build(spec, dev, a.code)
    # no flash-attn 2 needed: exact masked-SDPA replacement of the Wan-codebase flash_attention / attention
    patch_attention(spec, dev)
    print(f"[ar] {a.student}: built; {info['key']} {info['n_tensors']} tensors; denoising_step_list "
          f"{list(map(float, pipe.denoising_step_list))}; frames/block {getattr(pipe, 'num_frame_per_block', '?')}", flush=True)
    pipe.generator.to(dev)
    pipe.vae.to(dev)
    ctx = install_context(pipe)
    rdc = None
    if rd:
        rdc = rd_setup(a, pipe, fam, dev)
    vdir, ldir = os.path.join(sdir, "videos"), os.path.join(sdir, "latents")
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(ldir, exist_ok=True)
    M.write_json(os.path.join(sdir, f"meta_{os.getpid()}.json"), dict(
        arm=a.student, official_code=f"{spec['repo_url']} @ {spec['commit']}", ckpt="/".join(spec["ckpt"]),
        weights=info["key"], code_hash=M.code_hash(),
        seed_rule="initial noise = wan_latent(prompt_seed(i, k)) permuted frame-major; re-noise RNG torch.manual_seed(prompt_seed(i, k))",
        text="wan2x UMT5 context (the teacher's)", vae="wan2x float32 diffusers VAE", deviation="AR chunk-causal vs bidirectional teacher",
        rediverse=None if rdc is None else rdc["meta"], prompt_ids=ids))
    t0, n = time.time(), 0
    for i in ids:
        ctx["emb"] = M.load_ctx(C.ctx_path(fam["name"], i), texts[i]).to(dev, torch.bfloat16)
        if rdc is not None and rdc["band"] is not None:
            rdc["U"], rdc["s"] = rdc["D"].load_directions(rdc["D"].direction_file(rdc["dirs"], i, "v"), C.N_DIR, dev,
                                                          prompt=texts[i])
        for k in range(C.DEV_CLIPS):
            path = video_io.clip_path(vdir, texts[i], k)
            if os.path.exists(path) or not claims.claim(path, C.CLAIM_EXPIRY_S):
                continue
            try:
                z, v = render_clip(pipe, fam, rdc, texts[i], i, k, dev)
                torch.save(z.cpu(), os.path.join(ldir, f"v{i:03d}_k{k}.pt"))
                video_io.write_mp4(v, path, fam["fps"])
            except BaseException:
                release_claim(path)
                raise
            n += 1
            print(f"  [{n}] {(time.time() - t0) / n:.0f} s/clip v{i:03d} #{k}", flush=True)


if __name__ == "__main__":
    main()
