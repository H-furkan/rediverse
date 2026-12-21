"""FastFrames-L and its frame-causal teacher: loading, text contexts, rollouts and the ReDiverse hooks.

Apple's reference code is imported from the user's checkout as `apple_fastframes` (ff()); nothing of it is copied
here. Every DiT call goes through CausalWanModel.forward_frame, one latent frame (1,560 tokens) against a per-layer
KV cache, so the hooks below see exactly the tensors of the released inference path:

  student_rollout   Apple's FastFrames.rollout (refiner context), fed our seed-rule noises, with an optional
                    intervention on the first forward of the frames in `intervene_frames`: the ReDiverse-FT LoRA
                    switched on and/or a ReDiverse-TF offset added to the output of block l. That forward always
                    runs the reference (non-fused) path, in every student arm, so the arms differ only by the
                    intervention.
  teacher_rollout   the causal teacher, frame by frame: 48 Euler steps per frame with CFG 5 (conditional and
                    negative branches batched, each with its own KV cache), then a clean t = 0 pass that
                    writes the frame into both caches (the teacher-forcing context it was trained with).
  teacher_frame0    the first `n_forwards` teacher forwards of latent frame 0 from given noises (no context),
                    returning the conditional block-l activation of the last one: the FT target and the TF
                    estimation sample.

The ReDiverse-FT LoRA is never merged: LoRALinear keeps A and B in float32 and adds (alpha / r) B A x to the frozen
layer's output (under FF-L's bf16 autocast, as every render and the training ran it).
"""
from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import math
import os
import subprocess
import sys

import torch
import torch.nn as nn

from fastframes import config as C

DTYPE = torch.bfloat16
_FF = None


def _check_commit(code: str):
    """The checkout must be at config.CODE_COMMIT (a warning when it has no .git)."""
    if os.path.isdir(os.path.join(code, ".git")):
        head = subprocess.run(["git", "-C", code, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head and head != C.CODE_COMMIT:
            raise SystemExit(f"{code} is at {head}; ReDiverse on FastFrames-L uses {C.CODE_COMMIT} "
                             f"(git -C {code} checkout {C.CODE_COMMIT})")
    else:
        print(f"[fastframes] warning: {code} has no .git; it must hold {C.CODE_URL} @ {C.CODE_COMMIT}", flush=True)


def ff():
    """Apple's `fastframes` package of the user's checkout (config.code_dir()), registered as `apple_fastframes`."""
    global _FF
    if _FF is None:
        code = C.code_dir()
        root = os.path.join(code, "fastframes")
        if not os.path.isfile(os.path.join(root, "pipeline.py")):
            raise SystemExit(f"{code} is not a checkout of {C.CODE_URL} (no fastframes/pipeline.py)")
        if "apple_fastframes" not in sys.modules:
            _check_commit(code)
            spec = importlib.util.spec_from_file_location("apple_fastframes", os.path.join(root, "__init__.py"),
                                                          submodule_search_locations=[root])
            mod = importlib.util.module_from_spec(spec)
            sys.modules["apple_fastframes"] = mod
            spec.loader.exec_module(mod)
        for sub in ("pipeline", "checkpoints", "wan.model", "wan.causal_model", "wan.scheduler", "wan.text_encoder",
                    "wan.vae", "models.kv_refinement", "models.pixel_decoder", "video", "training.flow_matching"):
            importlib.import_module(f"apple_fastframes.{sub}")
        _FF = sys.modules["apple_fastframes"]
    return _FF


# ------------------------------------------------------------------ files --
def _snapshot(repo, revision, patterns):
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, revision=revision, allow_patterns=list(patterns), local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet
        return snapshot_download(repo, revision=revision, allow_patterns=list(patterns))


def ffl_dir(teacher: bool = False) -> str:
    pats = ["fastframes-l-intermediate/causal_teacher/*"] if teacher else ["fastframes-l/*"]
    return _snapshot(C.REPO, C.REVISION, pats)


def wan_dir() -> str:
    return _snapshot(C.WAN_REPO, C.WAN_REVISION, C.WAN_FILES)


# ------------------------------------------------------------------ models --
def _cudnn_sdpa_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        q = torch.randn(1, 40, 1560, 128, device="cuda", dtype=torch.bfloat16)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[fastframes] cuDNN SDPA unavailable ({type(e).__name__}: {str(e)[:120]}); using PyTorch dispatch",
              flush=True)
        return False


def configure():
    """TF32 matmuls as FF-L was evaluated; the released code's cuDNN SDPA, or PyTorch's own dispatch when
    FF_ATTENTION=auto or cuDNN attention is unavailable on this GPU."""
    F = ff()
    F.pipeline.configure_backends(F.pipeline.FF_L)
    if os.environ.get("FF_ATTENTION", "") == "auto" or not _cudnn_sdpa_ok():
        from apple_fastframes.wan import attention as A
        A.attention.__defaults__ = (False, 0.0, "auto")
        A.set_cross_attention_backend("auto")


class _NoTextEncoder:
    """Stands in for Apple's TextEncoder inside FastFrames.from_pretrained when the umT5 encoder is not wanted."""

    def __init__(self, *args, **kwargs):
        pass

    def to(self, *args, **kwargs):
        return None


def load_student(device, fast_ops: bool = True, text_encoder: bool = False):
    """The released FF-L pipeline, built by Apple's FastFrames.from_pretrained (DiT, KV refiner, pixel decoder, and
    the umT5 encoder when text_encoder=True; every stage but the hub script uses cached contexts, so by default the
    encoder is not loaded: its constructor is swapped for a stub during the call)."""
    F = ff()
    configure()
    d = ffl_dir()
    cfg = F.pipeline.FF_L if fast_ops else dataclasses.replace(F.pipeline.FF_L, fast_ops=False)
    real = F.pipeline.TextEncoder
    if not text_encoder:
        F.pipeline.TextEncoder = _NoTextEncoder
    try:
        pipe = F.pipeline.FastFrames.from_pretrained(
            cfg, wan_dir(), os.path.join(d, C.STUDENT_DIT), os.path.join(d, C.STUDENT_REFINER),
            os.path.join(d, C.STUDENT_DECODER), device=device)
    finally:
        F.pipeline.TextEncoder = real
    assert (pipe.text_encoder is not None) == text_encoder
    return pipe


def load_teacher(device, dtype=DTYPE):
    """The frame-causal teacher (FP32 export of update 1700) on `device`, cast to bf16 by default (dtype=float32
    keeps the FP32 masters; every teacher call runs under bf16 autocast either way)."""
    F = ff()
    configure()
    state = F.checkpoints.load_state_dict(os.path.join(ffl_dir(teacher=True), C.TEACHER_INDEX))
    return F.checkpoints.build_wan(C.WAN_MODEL, state, dtype=dtype, device=device)


def load_vae(device):
    F = ff()
    return F.wan.vae.VideoVAE(os.path.join(wan_dir(), "Wan2.1_VAE.pth")).to(device, DTYPE)


def load_text_encoder(device):
    F = ff()
    return F.wan.text_encoder.TextEncoder(wan_dir()).to(device, dtype=DTYPE)


@torch.no_grad()
def encode(encoder, texts):
    """umT5 contexts, one [n_tokens, 4096] bf16 CPU tensor per text (padding rows dropped; the DiT re-pads
    with zeros, which is what the encoder writes there)."""
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for t in texts:
            ids, mask = encoder.tokenizer([t], return_mask=True, add_special_tokens=True)
            n = int(mask.gt(0).sum())
            e = encoder([t])["prompt_embeds"][0, :n]
            out.append(e.to(DTYPE).cpu())
    return out


def load_ctx(path, prompt=None):
    d = torch.load(path, map_location="cpu")
    if prompt is not None and d["prompt"] != prompt:
        raise ValueError(f"{path} holds {d['prompt']!r}, expected {prompt!r}")
    return d["emb"]


def save_ctx(path, prompt, emb):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"             # per process: two workers may encode the same prompt
    torch.save(dict(prompt=prompt, emb=emb), tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------ noise --
def clip_noise(seed: int):
    """(initial noise [1, 21, 16, 60, 104], transition noise [3, 1, 21, 16, 60, 104]), CPU float32.

    One CPU generator seeded with `seed`: the initial latent first, drawn in Wan 2.1's layout [1, 16, 21, 60, 104]
    (so a seed gives the same initial noise as the Wan 2.1 rule wan_latent(seed)) and permuted to FastFrames'
    frame-major layout; then the student's three per-frame re-noising draws (FF-L's "pregenerated" convention).
    The teacher uses the initial noise only."""
    g = torch.Generator("cpu").manual_seed(int(seed))
    n = torch.randn((1, 16, C.LATENT_FRAMES, *C.LATENT_HW), generator=g).permute(0, 2, 1, 3, 4).contiguous()
    tr = torch.randn((3, 1, C.LATENT_FRAMES, 16, *C.LATENT_HW), generator=g)
    return n, tr


def frame0_noise(seed: int):
    """Latent frame 0 of clip_noise(seed): [1, 1, 16, 60, 104] CPU float32 (the same draw, without the rest)."""
    g = torch.Generator("cpu").manual_seed(int(seed))
    n = torch.randn((1, 16, C.LATENT_FRAMES, *C.LATENT_HW), generator=g)
    return n[:, :, :1].permute(0, 2, 1, 3, 4).contiguous()


# ------------------------------------------------------------------- LoRA --
class LoRALinear(nn.Module):
    """y = W x + b + enabled * (alpha / r) B A x; A Kaiming-uniform, B zero, both FP32 (never merged into W)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = False

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            d = (x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
            y = y + (d * self.scale).to(y.dtype)
        return y


def _resolve(block, path):
    parent = block
    parts = path.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def add_lora(dit, last_block: int, rank=C.LORA_RANK, alpha=C.LORA_ALPHA, targets=C.LORA_TARGETS):
    """Wrap the target Linears of blocks 0..last_block. Returns {name: LoRALinear}."""
    out = {}
    for i in range(last_block + 1):
        blk = dit.blocks[i]
        for t in targets:
            parent, leaf = _resolve(blk, t)
            base = parent[int(leaf)] if isinstance(parent, nn.Sequential) else getattr(parent, leaf)
            if isinstance(base, LoRALinear):
                out[f"blocks.{i}.{t}"] = base
                continue
            m = LoRALinear(base, rank, alpha)
            if isinstance(parent, nn.Sequential):
                parent[int(leaf)] = m
            else:
                setattr(parent, leaf, m)
            out[f"blocks.{i}.{t}"] = m
    return out


def lora_state(mods) -> dict:
    sd = {}
    for n, m in mods.items():
        sd[f"{n}.lora_A"] = m.lora_A.detach().float().cpu().contiguous()
        sd[f"{n}.lora_B"] = m.lora_B.detach().float().cpu().contiguous()
    return sd


def save_adapter(path, mods, meta: dict):
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file(lora_state(mods), path + ".tmp", metadata={k: str(v) for k, v in meta.items()})
    os.replace(path + ".tmp", path)


def adapter_meta(path) -> dict:
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        return dict(f.metadata() or {})


def check_adapter(path, block: int, tau: int = C.TAU_FRAME0) -> dict:
    """The adapter's metadata must name this site (block, tau, latent frame 0). Returns the metadata."""
    meta = adapter_meta(path)
    want = dict(block=str(block), tau=str(tau), frame="0")
    bad = {k: (meta.get(k), v) for k, v in want.items() if k in meta and meta[k] != v}
    if bad:
        raise SystemExit(f"{path} was trained for another site: {bad} (file, run)")
    return meta


def load_adapter(dit, path):
    """Wrap and fill the LoRA modules named in `path` (keys blocks.{i}.<module>.lora_{A,B}, float32); returns the
    module dict (disabled). Every tensor of the file is consumed."""
    from safetensors.torch import load_file
    sd = load_file(path)
    meta = adapter_meta(path)
    rank, alpha = int(meta.get("rank", C.LORA_RANK)), float(meta.get("alpha", C.LORA_ALPHA))
    last = max(int(k.split(".")[1]) for k in sd)
    targets = sorted({".".join(k.split(".")[2:-1]) for k in sd})
    mods = add_lora(dit, last, rank, alpha, targets)
    for n, m in mods.items():
        m.lora_A.data.copy_(sd[f"{n}.lora_A"])
        m.lora_B.data.copy_(sd[f"{n}.lora_B"])
        m.requires_grad_(False)
    assert len(mods) * 2 == len(sd), f"{path}: {len(sd)} tensors for {len(mods)} modules"
    return mods


@contextlib.contextmanager
def lora_enabled(mods, on: bool = True):
    prev = {n: m.enabled for n, m in (mods or {}).items()}
    for m in (mods or {}).values():
        m.enabled = on
    try:
        yield
    finally:
        for n, m in (mods or {}).items():
            m.enabled = prev[n]


@contextlib.contextmanager
def block_offset(dit, block: int, offset):
    """Adds `offset` ([B or 1, 1560, 5120]) to the output of dit.blocks[block] while active (None: no-op)."""
    if offset is None:
        yield
        return

    def hook(_m, _i, out):
        return out + offset.to(out.dtype)

    h = dit.blocks[block].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@contextlib.contextmanager
def block_capture(dit, block: int, store: dict, key="h"):
    def hook(_m, _i, out):
        store[key] = out.detach()

    h = dit.blocks[block].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def check_direction_file(path, prompt: str, prompt_idx: int = None, block: int = None, k: int = C.TAU_FRAME0):
    """A ReDiverse-TF direction file must hold this prompt (and prompt index, the seed of its latents) at this site
    (block l, teacher forward k, latent frame 0, FastFrames-L). Only the metadata is read (memory-mapped)."""
    d = torch.load(path, map_location="cpu", mmap=True)
    want = dict(prompt=prompt, k=k, frame=0, backbone=C.BACKBONE)
    if prompt_idx is not None:
        want["prompt_idx"] = prompt_idx
    if block is not None:
        want["block"] = block
    bad = {key: (d.get(key), v) for key, v in want.items() if d.get(key) != v}
    if tuple(d["U"].shape[1:]) not in ((C.FRAME_TOKENS * C.DIM,), (C.FRAME_TOKENS, C.DIM)):
        bad["U.shape"] = (tuple(d["U"].shape), (C.FRAME_TOKENS, C.DIM))
    if bad:
        raise SystemExit(f"{path} does not hold the directions of this run: {bad} (file, run)")


# --------------------------------------------------------------- forwards --
def time_cond(dit, t: float, device):
    tt = torch.full((1, 1), float(t), device=device, dtype=torch.float32)
    e0, e_head = dit.time_conditioning(tt, DTYPE)
    return e0, e_head


def text_cache(dit, embs, batch: int = None):
    """Per-layer cross-attention K/V of a list of contexts (one batch row each), optionally repeated to
    `batch` rows (a single context)."""
    tc = dit.text_cache([e.to(dit.patch_embedding.weight.device) for e in embs])
    if batch is not None and batch != len(embs):
        assert len(embs) == 1
        tc = [{k: v.expand(batch, *v.shape[1:]).contiguous() for k, v in c.items()} for c in tc]
    return tc


def kv_cache(dit, frames: int, batch: int, device):
    return ff().wan.causal_model.allocate_kv_cache(dit, frames, C.FRAME_TOKENS, batch_size=batch, device=device)


def teacher_sigmas(device):
    s = ff().training.flow_matching.shifted_sigmas(C.TEACHER_LEVELS, C.SHIFT, device)
    return s, torch.cat([s[1:], s.new_zeros(1)])


def bf16_timestep(sigma) -> float:
    """The teacher saw BF16-rounded timesteps in training (fastframes.training.*)."""
    return float((sigma * 1000.0).to(torch.bfloat16).float())


# ---------------------------------------------------------------- teacher --
@torch.no_grad()
def teacher_rollout(dit, cond, neg, noise, guidance=C.TEACHER_GUIDANCE, frames=None, log=None):
    """Latents [1, F, 16, 60, 104] (bf16) of the causal teacher from `noise` [1, 21, 16, 60, 104]."""
    dev = dit.patch_embedding.weight.device
    F = frames or noise.shape[1]
    sig, sig_next = teacher_sigmas(dev)
    cache = kv_cache(dit, F, 2, dev)
    lat = torch.empty((1, F, 16, *C.LATENT_HW), device=dev, dtype=DTYPE)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):   # also for FP32-master weights
        tcache = text_cache(dit, [cond, neg])
        e_zero = time_cond(dit, 0.0, dev)
        for f in range(F):
            x = noise[:, f:f + 1].to(dev, torch.float32)
            for j in range(C.TEACHER_LEVELS):
                e0, eh = time_cond(dit, bf16_timestep(sig[j]), dev)
                flow, _ = dit.forward_frame(x.to(DTYPE).expand(2, -1, -1, -1, -1), e0, eh, tcache, cache, f)
                v = flow[1:2].float() + guidance * (flow[0:1].float() - flow[1:2].float())
                x = x + v * (sig_next[j] - sig[j])
            lat[:, f:f + 1] = x.to(DTYPE)
            dit.forward_frame(lat[:, f:f + 1].expand(2, -1, -1, -1, -1), *e_zero, tcache, cache, f)
            if log and (f + 1) % 7 == 0:
                log(f"    teacher frame {f + 1}/{F}")
    del cache
    return lat


@torch.no_grad()
def teacher_frame0(dit, cond, neg, noise0, n_forwards: int, block, guidance=C.TEACHER_GUIDANCE):
    """Conditional block output(s) [B, 1560, 5120] at teacher forward `n_forwards` (1-based) of latent frame 0
    from noises noise0 [B, 1, 16, 60, 104]: n_forwards - 1 Euler steps, then that forward. `guidance` is the CFG
    scale against `neg` (the FT targets: 5); guidance=None runs the conditional branch only, no negative rows
    (the TF directions). `block` is an int (returns a tensor) or a list of ints (returns {block: tensor})."""
    dev = dit.patch_embedding.weight.device
    B = noise0.shape[0]
    blocks = [block] if isinstance(block, int) else list(block)
    sig, sig_next = teacher_sigmas(dev)
    cfg = guidance is not None
    rows = 2 * B if cfg else B
    cache = kv_cache(dit, 1, rows, dev)
    store = {}
    x = noise0.to(dev, torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):   # also for FP32-master weights
        if cfg:
            tc = dit.text_cache([cond.to(dev), neg.to(dev)])
            tcache = [{k: torch.cat([v[0:1].expand(B, *v.shape[1:]), v[1:2].expand(B, *v.shape[1:])]).contiguous()
                       for k, v in c.items()} for c in tc]      # rows 0..B-1 conditional, B..2B-1 negative
        else:
            tcache = text_cache(dit, [cond], batch=B)
        for j in range(n_forwards):
            e0, eh = time_cond(dit, bf16_timestep(sig[j]), dev)
            xb = (torch.cat([x, x]) if cfg else x).to(DTYPE)
            if j == n_forwards - 1:
                with contextlib.ExitStack() as st:
                    for b in blocks:
                        st.enter_context(block_capture(dit, b, store, key=b))
                    dit.forward_frame(xb, e0, eh, tcache, cache, 0)
                break
            flow, _ = dit.forward_frame(xb, e0, eh, tcache, cache, 0)
            v = flow[B:].float() + guidance * (flow[:B].float() - flow[B:].float()) if cfg else flow.float()
            x = x + v * (sig_next[j] - sig[j])
    del cache
    out = {b: store[b][:B] for b in blocks}
    return out[block] if isinstance(block, int) else out


# ---------------------------------------------------------------- student --
@contextlib.contextmanager
def _rollout_inputs(pipe, noise, transition, intervene_frames, text_cache_site, lora, tf_offset, block):
    """While active, pipe.rollout() draws `noise` / `transition` instead of its own seeded noise, and the first
    dit.forward_frame call of each frame in `intervene_frames` runs the reference path (fast=None) with the
    LoRA on (cross-attention K/V of `text_cache_site`) and the TF offset added to block `block`."""
    dit = pipe.dit
    prev_noise = pipe.__dict__.get("_noise")
    pipe._noise = lambda seed: (noise, lambda step, frame: transition[step, :, frame])
    seen = set()
    forward_frame = dit.forward_frame               # the bound method of CausalWanModel

    def forward_frame_site(latent, e0, e_head, text_cache, kv_cache, frame, fast=None):
        if frame in intervene_frames and frame not in seen:   # step 1 of this frame (not frame 0's t = 0 pass)
            seen.add(frame)
            with lora_enabled(lora, bool(lora)), block_offset(dit, block, tf_offset):
                return forward_frame(latent, e0, e_head, text_cache_site if lora else text_cache, kv_cache, frame,
                                     fast=None)
        return forward_frame(latent, e0, e_head, text_cache, kv_cache, frame, fast=fast)

    if intervene_frames:
        dit.forward_frame = forward_frame_site
    try:
        yield
    finally:
        if intervene_frames:
            del dit.forward_frame
        if prev_noise is None:
            del pipe._noise
        else:
            pipe._noise = prev_noise


@torch.no_grad()
def student_rollout(pipe, emb, noise, transition, lora=None, tf_offset=None, block: int = None,
                    intervene_frames=C.INTERVENE_FRAMES):
    """FastFrames.rollout (refiner context) from given noises (clip_noise), with the ReDiverse interventions on the
    first forward of each frame in `intervene_frames`. Returns (latents, decoder features, modulation)."""
    dev = pipe.device
    noise = noise.to(dev, DTYPE)
    transition = transition.to(dev, DTYPE)
    intervene_frames = tuple(intervene_frames)
    tcache_lora = None
    if lora and intervene_frames:                   # the LoRA on the cross-attention k / v changes the text K/V
        with pipe.autocast(), lora_enabled(lora):
            tcache_lora = pipe.dit.text_cache([emb.to(dev)])
    with _rollout_inputs(pipe, noise, transition, intervene_frames, tcache_lora, lora, tf_offset, block):
        return pipe.rollout([emb.to(dev)], seed=0)


def embed_context(dit, emb, batch: int):
    """dit.embed_text of one context, repeated to `batch` rows: [B, 512, 5120] (the cross-attention input)."""
    c = dit.embed_text([emb.to(dit.patch_embedding.weight.device)])
    return c.expand(batch, -1, -1)


def student_first_forward(dit, context, x, block: int, grad: bool = False):
    """Output of block `block` [B, 1560, 5120] at the student's first forward of latent frame 0 (t = 1000), from
    x [B, 1, 16, 60, 104]; the forward stops after that block. Uses CausalWanAttentionBlock.forward_frame_train
    (no KV cache; frame 0 attends to itself only; text K/V computed from `context` = embed_context(), so LoRA on
    the cross-attention k/v takes effect). Numerically the reference (non-fused) forward_frame path."""
    dev = x.device
    B = x.shape[0]
    e0, _ = time_cond(dit, C.T_FIRST, dev)
    if dit.freqs.device != dev:
        dit.freqs = dit.freqs.to(dev)
    h = dit.patch_embedding(x.permute(0, 2, 1, 3, 4)).flatten(2).transpose(1, 2)
    grid = torch.tensor([[1, C.LATENT_HW[0] // 2, C.LATENT_HW[1] // 2]] * B, dtype=torch.long)
    for i in range(block + 1):
        blk = dit.blocks[i]
        if grad:
            h = torch.utils.checkpoint.checkpoint(
                lambda hh, b=blk: b.forward_frame_train(hh, e0, grid, dit.freqs, context, None, 0)[0],
                h, use_reentrant=False)
        else:
            h = blk.forward_frame_train(h, e0, grid, dit.freqs, context, None, 0)[0]
    return h


# ----------------------------------------------------------------- decode --
@torch.no_grad()
def decode_student(pipe, feats, mods):
    """[81, 480, 832, 3] uint8 (CPU) from the pixel decoder."""
    return ff().pipeline.to_uint8(pipe.decode(feats, mods)[0]).cpu()


@torch.no_grad()
def decode_vae(vae, latents):
    """[81, 480, 832, 3] uint8 (CPU) from the Wan2.1 VAE."""
    px = vae.decode_to_pixel(latents.to(DTYPE))[0]
    return ff().pipeline.to_uint8(px).cpu()


def save_mp4(path, frames_uint8):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.mp4"
    ff().video.save_video(tmp, frames_uint8.numpy() if hasattr(frames_uint8, "numpy") else frames_uint8)
    os.replace(tmp, path)


def code_hash() -> str:
    """sha256 (16 hex) of this package's .py files (recorded in the hub script's run.json)."""
    import glob
    import hashlib
    h = hashlib.sha256()
    root = os.path.dirname(os.path.abspath(__file__))
    for p in sorted(glob.glob(os.path.join(root, "*.py")) + glob.glob(os.path.join(root, "hub", "*.py"))):
        h.update(os.path.relpath(p, root).encode())
        h.update(open(p, "rb").read())
    return h.hexdigest()[:16]
