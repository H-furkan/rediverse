#!/usr/bin/env python
"""Renders of krea/krea-realtime-video (Wan2.1-14B, AR Self-Forcing distillation) through its official Modular
Diffusers pipeline (the repo's trust_remote_code blocks @9a2ceea2), as the card's T2V example: ModularPipeline + load
components, fuse_projections on every block's self-attention, then one pipeline call per block (block_idx
0..num_blocks-1) on a shared PipelineState; num_inference_steps 6 (the card's example). 81 frames at 832x480 = 21
latent frames = 7 blocks of 3 (the 14B teacher's geometry; the card's example uses 9 blocks). With the ReDiverse
arms (wan2x.ar_rd_krea.rd_setup: chunk 1, step 1 only).

Components are passed explicitly from pinned Hub snapshots (the repo's model index points at
Wan-AI/Wan2.1-T2V-14B-Diffusers@main for text_encoder / tokenizer / vae / scheduler): transformer = the repo's
diffusers-format transformer/ (AutoModel, trust_remote_code, bf16); scheduler = Wan2.1-14B-Diffusers scheduler
(@38ec498c); text_encoder / tokenizer / vae = Wan2.1-1.3B-Diffusers (@0fad780a; LFS-identical to the 14B repo's; the
pipeline's VAE stays float16: from block 2 on the KV recompute re-encodes the first decoded frame). Seed-matched:
init_latents = wan_latent(prompt_seed(i, k)) (the teacher's noise, [1, 16, 21, 60, 104]); the pipeline's own
re-noise draws come from a CUDA generator seeded with prompt_seed(i, k). Text: the wan2x UMT5 context as
prompt_embeds. The 7 block latents are concatenated along frames and decoded with the same float32 VAE as every arm.
Attention: wan2x.sdpa_patch (exact masked SDPA). Deviation: AR chunk-causal student vs the bidirectional 14B teacher.

  python -m wan2x.krea_render --set-name krea-realtime-14b_rd4_b37_s200_Bx0.5 --adapter <adapter> --ft-scale 0.5 --tf-band 4
"""
import os
import time

import numpy as np
import torch

KREA = ("krea/krea-realtime-video", "9a2ceea280e5d584c6a28d384a9c19e38c810f8c")
KREA_PATTERNS = ("*.py", "*.json", "transformer/*")       # pipeline blocks + configs + diffusers-format transformer
W14D = ("Wan-AI/Wan2.1-T2V-14B-Diffusers", "38ec498cb3208fb688890f8cc7e94ede2cbd7f68")
W13D = ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "0fad780a534b6463e45facd96134c9f345acfa5b")
SET, N_BLOCKS, STEPS = "krea-realtime-14b", 7, 6
SDPA_SWAPS = ["diffusers_modules.local.attention.flash_attention", "diffusers_modules.local.attention.attention",
              "diffusers_modules.local.model.flash_attention", "diffusers_modules.local.causal_model.attention"]


def release_claim(path):
    """Remove the claim lock of `path` (rediverse.claims layout <dir>/.claims/<name>.lock) so a crashed clip is not
    skipped by a rerun until the claim expires."""
    lock = os.path.join(os.path.dirname(path), ".claims", os.path.basename(path) + ".lock")
    if os.path.exists(lock) and not os.path.exists(path):
        os.remove(lock)


def snapshots():
    """(Krea repo, Wan2.1-14B-Diffusers, Wan2.1-1.3B-Diffusers) snapshot directories at the pinned revisions."""
    from huggingface_hub import snapshot_download
    K = snapshot_download(KREA[0], revision=KREA[1], allow_patterns=list(KREA_PATTERNS))
    W14 = snapshot_download(W14D[0], revision=W14D[1], allow_patterns=["scheduler/*"])
    W13 = snapshot_download(W13D[0], revision=W13D[1], allow_patterns=["text_encoder/*", "tokenizer/*", "vae/*"])
    return K, W14, W13


REMOTE_CODE = (("", "modular_config.json", "ModularPipelineBlocks", "modular_blocks.WanRTBlocks"),
               ("transformer", "config.json", "AutoModel", "causal_model.CausalWanModel"))


def stage_remote_code(K):
    """Copy the repo's trust_remote_code modules (pipeline blocks at the repo root, the transformer in transformer/)
    into the diffusers modules cache before anything imports them, then reset the import system's directory caches.

    Both sets land in one package, HF_MODULES_CACHE/diffusers_modules/local. Without this step a cold modules cache can
    fail: ModularPipeline.from_pretrained imports that package, AutoModel.from_pretrained then copies
    transformer/{causal_model,attention,model}.py into it and executes causal_model.py at once, and its
    `from .attention import` goes through the package's cached directory listing, which Python refreshes only when the
    directory mtime changes (1 s resolution on some file systems) -> ModuleNotFoundError. Here every file is in place
    before the first import. The two loaders copy the same files again (same content); nothing else changes.
    Returns {file: sha256} of the staged modules, each checked byte-equal to the snapshot."""
    import hashlib
    import importlib
    import json
    from diffusers.utils import HF_MODULES_CACHE
    from diffusers.utils.dynamic_modules_utils import get_cached_module_file, get_relative_imports
    staged = {}
    for sub, cfg, key, ref in REMOTE_CODE:
        root = os.path.join(K, sub) if sub else K               # the path form the loader uses (subfolder None)
        with open(os.path.join(root, cfg)) as f:
            got = json.load(f)["auto_map"][key]
        assert got == ref, f"{cfg} auto_map[{key}] = {got}, expected {ref} (Krea @ {KREA[1]})"
        module_file = ref.split(".")[0] + ".py"
        dst = os.path.dirname(os.path.join(HF_MODULES_CACHE, get_cached_module_file(root, module_file, trust_remote_code=True)))
        for name in [module_file] + sorted(m + ".py" for m in get_relative_imports(os.path.join(root, module_file))):
            with open(os.path.join(root, name), "rb") as f:
                src = f.read()
            with open(os.path.join(dst, name), "rb") as f:
                assert f.read() == src, f"staged {name} differs from the snapshot"
            assert name not in staged, f"{name} provided twice"
            staged[name] = hashlib.sha256(src).hexdigest()
    importlib.invalidate_caches()
    return staged


def load_remote(K):
    """The repo's trust_remote_code parts after stage_remote_code: the modular pipeline (blocks + configs; components
    are set by build) and the transformer (AutoModel -> transformer/causal_model.CausalWanModel, bf16, on the CPU)."""
    from diffusers import AutoModel, ModularPipeline
    stage_remote_code(K)
    pipe = ModularPipeline.from_pretrained(K, trust_remote_code=True)
    assert pipe.blocks is not None, f"no pipeline blocks loaded from {K}"
    tr = AutoModel.from_pretrained(os.path.join(K, "transformer"), trust_remote_code=True, torch_dtype=torch.bfloat16)
    return pipe, tr


def build(dev):
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler
    from transformers import AutoTokenizer, UMT5EncoderModel
    K, W14, W13 = snapshots()
    pipe, tr = load_remote(K)
    tr = tr.to(dev)
    sch = UniPCMultistepScheduler.from_pretrained(W14, subfolder="scheduler")
    te = UMT5EncoderModel.from_pretrained(W13, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(dev)
    tok = AutoTokenizer.from_pretrained(W13, subfolder="tokenizer")
    vae = AutoencoderKLWan.from_pretrained(W13, subfolder="vae", torch_dtype=torch.float16).to(dev)
    pipe.update_components(transformer=tr, scheduler=sch, text_encoder=te, tokenizer=tok, vae=vae)
    for block in pipe.transformer.blocks:
        block.self_attn.fuse_projections()
    return pipe, dict(transformer=type(tr).__name__, n_params=sum(p.numel() for p in tr.parameters()))


def patch_attention(dev):
    """Krea's attention() falls back to SDPA without its padding mask when flash-attn is missing; swap in the exact
    masked-SDPA flash_attention / attention (wan2x.sdpa_patch) in its trust_remote_code modules."""
    from wan2x import sdpa_patch
    swapped = sdpa_patch.patch()
    print(f"[krea] SDPA patch: {len(swapped)} swaps {swapped}; selftest {sdpa_patch.selftest(dev)}", flush=True)
    assert swapped, "no Krea attention module found to patch"
    assert sorted(swapped) == sorted(SDPA_SWAPS), f"swapped {swapped}, the renders swapped {SDPA_SWAPS}"
    return swapped


def rollout(pipe, emb, init, gen, fam, rdc=None):
    """The official per-block loop (one pipeline call per block_idx on a shared PipelineState) -> 7 block latents.
    output_type "pt", not "latent": the repo's decoder block leaves `videos` unbound for "latent" (decoders.py:146),
    and the KV-cache recompute of blocks >= 2 re-encodes the first DECODED frame (before_denoise.py:1231
    frame_cache_context[0]), so in-pipeline decoding is part of the algorithm. rdc (ReDiverse arm): rdc["block"] is
    set before each call so its gate opens only in block 0."""
    from diffusers.modular_pipelines import PipelineState
    state, lats = PipelineState(), []
    for b in range(N_BLOCKS):
        if rdc is not None:
            rdc["block"] = b
        state = pipe(state, prompt_embeds=emb, num_inference_steps=STEPS, num_blocks=N_BLOCKS, block_idx=b,
                     generator=gen, init_latents=init, height=fam["height"], width=fam["width"], output_type="pt")
        lb = state.values["latents"]
        assert tuple(lb.shape) == (1, 16, 3, 60, 104), (b, tuple(lb.shape))
        lats.append(lb.detach().clone())
    if rdc is not None:
        rdc["block"] = None
    return lats


def render_clip(pipe, fam, rdc, emb, i: int, k: int, dev):
    """Clip k of prompt index i (seed rule in the module doc) -> (latents [1, 16, 21, 60, 104] float32, uint8 video)."""
    from rediverse import seeds
    from wan2x import model as M
    seed = seeds.prompt_seed(i, k)
    init = seeds.wan_latent(seed, fam["frames"]).to(dev, torch.bfloat16)
    gen = torch.Generator(device=dev).manual_seed(seed)
    if rdc is not None:
        rdc["fired"] = 0
        if rdc["band"] is not None:
            rdc["alpha"] = seeds.tf_alphas(i, k, k=rdc["U"].shape[0], a=rdc["band"]).to(dev)
    with torch.no_grad():
        lats = rollout(pipe, emb, init, gen, fam, rdc)
        if rdc is not None:
            assert rdc["fired"] == 1, f"the chunk-1 step-1 gate fired {rdc['fired']} times"
        z = torch.cat([x.float() for x in lats], dim=2)
        assert z.shape[1:] == (16, 21, 60, 104), tuple(z.shape)
        v = np.asarray(M.decode(fam, z, dev))[0]
    return z, v


def main():
    import argparse
    import json
    from rediverse import claims, video_io
    from rediverse.data import VBENCH_300, parse_ids, read_prompts
    from wan2x import config as C
    from wan2x import model as M
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true", help="1 clip of the first prompt (all 7 blocks) -> a scratch set")
    # ReDiverse arms (wan2x.ar_rd_krea; chunk 1, step 1 only). Without them Krea renders exactly as the official pipeline.
    ap.add_argument("--prompt-ids", default=None, help="VBench ids (default: the dev prompts)")
    ap.add_argument("--set-name", default=None, help="set dir under wan2.1-14b/dev (default krea-realtime-14b)")
    ap.add_argument("--adapter", default=None, help="ReDiverse-FT adapter (training .pth or the release .safetensors)")
    ap.add_argument("--ft-scale", type=float, default=1.0)
    ap.add_argument("--tf-band", type=float, default=None)
    ap.add_argument("--best-json", default=None, help="adapter / ft-scale / tf-band (and {best} in --set-name) from the best rule")
    ap.add_argument("--save-latents", action="store_true", help="also write latents/v{i:03d}_k{k}.pt")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = a.device
    fam = C.family("wan2.1-14b")
    texts = read_prompts(VBENCH_300)
    ids = parse_ids(a.prompt_ids) if a.prompt_ids else list(C.DEV_PROMPTS)
    set_name = SET
    if a.smoke:
        ids, set_name = ids[:1], SET + "_smoke"
    if a.best_json:
        bj = json.load(open(a.best_json))
        a.adapter, a.ft_scale, a.tf_band = bj["adapter"], bj["ft_scale"] or 1.0, bj["tf_band"]
        if a.set_name and "{best}" in a.set_name:
            a.set_name = a.set_name.replace("{best}", bj["best"])
    if a.set_name:
        set_name = a.set_name
    M.ensure_contexts(fam, ids, dev, texts)
    pipe, info = build(dev)
    patch_attention(dev)
    print(f"[krea] built: {info}; guider {getattr(pipe, 'guider', None)}", flush=True)
    rdc = None
    if a.adapter is not None or a.tf_band is not None:
        from wan2x import ar_rd_krea
        rdc = ar_rd_krea.rd_setup(a, pipe, dev)
    sdir = os.path.join(C.dev_dir(fam["name"]), set_name)
    vdir = os.path.join(sdir, "videos")
    os.makedirs(vdir, exist_ok=True)
    M.write_json(os.path.join(sdir, f"meta_{os.getpid()}.json"), dict(
        arm=set_name, official_code=f"{KREA[0]} modular pipeline @{KREA[1][:8]}", steps=STEPS, num_blocks=N_BLOCKS,
        frames_per_block=3, seed_rule="init_latents = wan_latent(prompt_seed(i, k)); CUDA generator seeded prompt_seed(i, k)",
        text="wan2x UMT5 context as prompt_embeds", vae="wan2x float32 VAE on the concatenated block latents",
        deviation="AR chunk-causal vs the bidirectional 14B teacher", code_hash=M.code_hash(),
        rediverse=None if rdc is None else rdc["meta"], prompt_ids=ids))
    t0, n = time.time(), 0
    for i in ids:
        emb = M.load_ctx(C.ctx_path(fam["name"], i), texts[i]).to(dev, torch.bfloat16)
        if rdc is not None and rdc["band"] is not None:
            rdc["U"], rdc["s"] = rdc["D"].load_directions(rdc["D"].direction_file(rdc["dirs"], i, "v"), C.N_DIR, dev,
                                                          prompt=texts[i])
        for k in range(1 if a.smoke else C.DEV_CLIPS):
            path = video_io.clip_path(vdir, texts[i], k)
            if os.path.exists(path) or not claims.claim(path, C.CLAIM_EXPIRY_S):
                continue
            try:
                z, v = render_clip(pipe, fam, rdc, emb, i, k, dev)
                if a.save_latents:
                    os.makedirs(os.path.join(sdir, "latents"), exist_ok=True)
                    torch.save(z.cpu(), os.path.join(sdir, "latents", f"v{i:03d}_k{k}.pt"))
                video_io.write_mp4(v, path, fam["fps"])
            except BaseException:
                release_claim(path)
                raise
            n += 1
            print(f"  [{n}] {(time.time() - t0) / n:.0f} s/clip v{i:03d} #{k}", flush=True)


if __name__ == "__main__":
    main()
