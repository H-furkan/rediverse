"""HunyuanVideo-1.5 480p T2V teacher and lightx2v 4-step student: loading, text contexts, forward, samplers, decode.

Forward (`denoise`, `forward_to_block`). diffusers' HunyuanVideo15Transformer3DModel ops, with two changes that
follow the official Tencent and LightX2V code rather than the diffusers pipeline:
  * the timestep stays float32: its sinusoid is computed in fp32 and cast to the model dtype before the MLP
    (the diffusers pipeline casts t itself to the latent dtype, which rounds t to multiples of 4 near 1000 in bf16);
  * the context is compacted: the padded text / ByT5 / SigLIP slots, masked as keys AND queries in diffusers'
    dense S x S attention mask (S ~ 35k), are dropped and the blocks run unmasked SDPA (LightX2V attn_no_pad,
    official flash varlen). Video tokens never attend to masked slots, so this is the same function; check.py
    compares it with the masked model.forward in fp32.
Batch 1 only (cond and uncond are separate calls, as diffusers' guider runs them).

Samplers. Teacher: FlowMatchEulerDiscreteScheduler of the repo (shift 5) on linspace(1, 0, 51)[:-1], CFG 6,
latents in the model dtype between steps (the pipeline's scheduler.step semantics). Student: LightX2V
HunyuanVideo15StepDistillScheduler: sigmas = shift(linspace(1, 0, 1001)[:-1])[1000 - [1000, 750, 500, 250]],
x0 = x - sigma v, x' = x0 + sigma_next v, latents in bf16 between steps.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

from hunyuan import config as C

DTYPE = torch.bfloat16


# ------------------------------------------------------------------ hub files --

def _snapshot(repo: str, rev: str, subfolders=(), files=()) -> str:
    from huggingface_hub import constants, snapshot_download
    return snapshot_download(repo, revision=rev, allow_patterns=[f"{s}/*" for s in subfolders] + list(files),
                             local_files_only=constants.HF_HUB_OFFLINE)


def teacher_dir(*subfolders: str, files: tuple = ()) -> str:
    return _snapshot(C.TEACHER_REPO, C.TEACHER_REVISION, subfolders, files)


def student_file() -> str:
    from huggingface_hub import constants, hf_hub_download
    return hf_hub_download(C.STUDENT_REPO, C.STUDENT_FILE, revision=C.STUDENT_REVISION,
                           local_files_only=constants.HF_HUB_OFFLINE)


def code_hash() -> str:
    """sha256 (16 hex) of the hunyuan package's .py files, recorded in every output's metadata."""
    d = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for n in sorted(f for f in os.listdir(d) if f.endswith(".py")):
        h.update(n.encode()); h.update(open(os.path.join(d, n), "rb").read())
    return h.hexdigest()[:16]


def model_dtype(model) -> torch.dtype:
    return next(model.parameters()).dtype


# ------------------------------------------------------------------- attention --

def _processor_cls():
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.embeddings import apply_rotary_emb
    from diffusers.models.transformers.transformer_hunyuan_video15 import HunyuanVideo15AttnProcessor2_0

    # Adapted from huggingface/diffusers HunyuanVideo15AttnProcessor2_0 (Apache-2.0, The HuggingFace Team).
    class HYAttnProcessor(HunyuanVideo15AttnProcessor2_0):
        """The diffusers processor when a mask is given (model.forward, the pipeline); unmasked SDPA when
        attention_mask is None (our compacted forward, every token valid)."""

        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                     image_rotary_emb=None):
            if attention_mask is not None:
                return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)
            query = attn.to_q(hidden_states).unflatten(2, (attn.heads, -1))
            key = attn.to_k(hidden_states).unflatten(2, (attn.heads, -1))
            value = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1))
            query = attn.norm_q(query)
            key = attn.norm_k(key)
            if image_rotary_emb is not None:
                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
            if encoder_hidden_states is not None:
                eq = attn.add_q_proj(encoder_hidden_states).unflatten(2, (attn.heads, -1))
                ek = attn.add_k_proj(encoder_hidden_states).unflatten(2, (attn.heads, -1))
                ev = attn.add_v_proj(encoder_hidden_states).unflatten(2, (attn.heads, -1))
                if attn.norm_added_q is not None:
                    eq = attn.norm_added_q(eq)
                if attn.norm_added_k is not None:
                    ek = attn.norm_added_k(ek)
                query = torch.cat([query, eq], dim=1)
                key = torch.cat([key, ek], dim=1)
                value = torch.cat([value, ev], dim=1)
            hidden_states = dispatch_attention_fn(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                                                  backend=self._attention_backend, parallel_config=self._parallel_config)
            hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
            if encoder_hidden_states is not None:
                n = encoder_hidden_states.shape[1]
                hidden_states, encoder_hidden_states = hidden_states[:, :-n], hidden_states[:, -n:]
                hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
            return hidden_states, encoder_hidden_states

    return HYAttnProcessor


def set_processors(model):
    """Our processor on the 54 MMDiT blocks only (the token refiner keeps its own)."""
    cls = _processor_cls()
    for b in model.transformer_blocks:
        b.attn.set_processor(cls())
    return model


# --------------------------------------------------------------------- models --

def load_student_state(model) -> dict:
    """The lightx2v file converted for `model` (key set and tensor count asserted)."""
    from safetensors.torch import load_file
    from hunyuan.convert import convert_native

    sd = load_file(student_file())
    assert len(sd) == C.STUDENT_N_TENSORS, f"{len(sd)} tensors in the student file, want {C.STUDENT_N_TENSORS}"
    dts = {v.dtype for v in sd.values()}
    assert dts == {torch.bfloat16}, f"student dtypes {dts}"
    return convert_native(sd, model)


def load_transformer(arm: str, device, dtype=DTYPE):
    """Frozen HunyuanVideo15Transformer3DModel in `dtype`, eval mode, our attention processor.

    arm  "teacher"   480p_t2v (fp32 weights in the repo, cast to dtype)
         "student"   teacher config skeleton + converted lightx2v 4-step weights (bf16, cast to dtype)"""
    from diffusers import HunyuanVideo15Transformer3DModel as M

    if arm == "teacher":
        model = M.from_pretrained(teacher_dir("transformer"), subfolder="transformer", torch_dtype=dtype)
    elif arm == "student":
        from accelerate import init_empty_weights
        cfg = M.load_config(teacher_dir(files=("transformer/config.json",)), subfolder="transformer")
        with init_empty_weights(include_buffers=False):
            model = M.from_config(cfg)
        model.load_state_dict(load_student_state(model), strict=True, assign=True)
        model = model.to(dtype)
    else:
        raise ValueError(arm)
    bad = sorted(n for n, p in model.named_parameters() if p.dtype != dtype)
    assert not bad, f"non-{dtype} parameters: {bad[:4]}"
    assert len(model.transformer_blocks) == C.N_BLOCKS, len(model.transformer_blocks)
    assert not model.config.use_meanflow, model.config.use_meanflow
    set_processors(model)
    return model.to(device).eval().requires_grad_(False)


# ------------------------------------------------------------------- text --

def text_pipeline(device, dtype=DTYPE):
    """HunyuanVideo15Pipeline holding only the text side (Qwen2.5-VL-7B + ByT5 glyph encoder on `device`);
    the VAE is loaded on CPU because the pipeline's __init__ reads its config. encode_prompt is then exactly the
    pipeline's prompt path."""
    # Components are loaded one by one: model_index.json names Qwen2TokenizerFast, which transformers 5 does not have.
    from diffusers import AutoencoderKLHunyuanVideo15, HunyuanVideo15Pipeline
    from transformers import AutoTokenizer, ByT5Tokenizer, Qwen2_5_VLTextModel, T5EncoderModel
    path = teacher_dir("text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "vae",
                       files=("model_index.json",))
    te = Qwen2_5_VLTextModel.from_pretrained(path, subfolder="text_encoder", dtype=dtype)
    te2 = T5EncoderModel.from_pretrained(path, subfolder="text_encoder_2", dtype=dtype)
    pipe = HunyuanVideo15Pipeline(
        text_encoder=te.to(device).eval().requires_grad_(False),
        tokenizer=AutoTokenizer.from_pretrained(path, subfolder="tokenizer"),
        transformer=None,
        vae=AutoencoderKLHunyuanVideo15.from_pretrained(path, subfolder="vae", torch_dtype=dtype),
        scheduler=None,
        text_encoder_2=te2.to(device).eval().requires_grad_(False),
        tokenizer_2=ByT5Tokenizer.from_pretrained(path, subfolder="tokenizer_2"),
        guider=None)
    return pipe


@torch.no_grad()
def embed(pipe, text: str, device) -> dict:
    """One context: Qwen hidden_states[-3] after crop 108 ([1, 1000, 3584]) + ByT5 glyph ([1, 256, 1472]) and masks."""
    emb, mask, emb2, mask2 = pipe.encode_prompt(prompt=[text], device=device, dtype=DTYPE, batch_size=1,
                                                num_videos_per_prompt=1)
    assert emb.shape == (1, C.TEXT_LEN, C.TEXT_DIM) and emb2.shape == (1, C.TEXT2_LEN, C.TEXT2_DIM), (emb.shape, emb2.shape)
    return dict(emb=emb.cpu(), mask=mask.long().cpu(), emb2=emb2.cpu(), mask2=mask2.long().cpu(), text=text,
                n_tokens=int(mask.sum()), n_glyph=int(mask2.sum()))


def load_ctx(path: str, device=None, dtype=DTYPE) -> dict:
    """A saved context on `device`: embeddings and masks in `dtype` (the pipeline casts masks to the model dtype)."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    assert d["emb"].shape == (1, C.TEXT_LEN, C.TEXT_DIM), d["emb"].shape
    out = {k: d[k].to(device, dtype) for k in ("emb", "mask", "emb2", "mask2")}
    out["text"] = d["text"]
    return out


# -------------------------------------------------------------- schedules --

def teacher_scheduler(device=None, steps: int = C.TEACHER_STEPS):
    """Fresh FlowMatchEulerDiscreteScheduler of the repo, set as the pipeline sets it."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(teacher_dir("scheduler"), subfolder="scheduler")
    assert float(sch.config.shift) == C.TEACHER_SHIFT and not sch.config.use_dynamic_shifting, sch.config
    sch.set_timesteps(sigmas=np.linspace(1.0, 0.0, steps + 1)[:-1], device=device)
    assert abs(float(sch.sigmas[0]) - 1.0) < 1e-6 and float(sch.sigmas[-1]) == 0.0
    return sch


def student_schedule(shift: float = C.STUDENT_SHIFT, step_list=C.STUDENT_STEP_LIST):
    """(sigmas incl. the terminal 0, timesteps) of LightX2V's HunyuanVideo15StepDistillScheduler, float32 values."""
    s = torch.linspace(1.0, 0.0, 1001)[:-1]
    s = shift * s / (1 + (shift - 1) * s)
    idx = [1000 - int(x) for x in step_list]
    sig = s[idx]
    ts = sig * 1000
    return [float(v) for v in sig] + [0.0], [float(v) for v in ts]


def tau_table(shift: float = C.STUDENT_SHIFT, top: int = 3) -> dict:
    """Teacher forwards k (1-based: reads sigmas[k-1], lands at sigmas[k]) nearest the student's sigma after step 1."""
    sch = teacher_scheduler(None)
    sg = [float(v) for v in sch.sigmas]
    target = student_schedule(shift)[0][1]
    ks = sorted(range(1, len(sg)), key=lambda k: abs(sg[k] - target))[:top]
    return dict(student_shift=shift, student_sigma1=target,
                nearest=[dict(k=k, sigma_in=sg[k - 1], sigma_out=sg[k], err=sg[k] - target) for k in ks])


# --------------------------------------------------------------- forwards --

def _model_input(lat, dtype):
    """[latent, cond latent (zeros), mask (zeros)] -> 65 channels, the T2V input of the pipeline and LightX2V."""
    b, c, f, h, w = lat.shape
    z = torch.zeros(b, c + 1, f, h, w, dtype=dtype, device=lat.device)
    return torch.cat([lat.to(dtype), z], dim=1)


def _tvec(t, device) -> torch.Tensor:
    return t.reshape(1).to(device, torch.float32) if torch.is_tensor(t) else \
        torch.full((1,), float(t), dtype=torch.float32, device=device)


# Adapted from huggingface/diffusers HunyuanVideo15Transformer3DModel.forward (Apache-2.0, The HuggingFace Team).
def _prologue(model, x, t, ctx):
    """Everything before the first block, batch 1: (video tokens, compacted context tokens, temb, rope)."""
    assert x.shape[0] == 1, "batch 1 only (cond and uncond are separate calls)"
    dtype = model_dtype(model)
    rope = model.rope(x)
    te = model.time_embed
    temb = te.timestep_embedder(te.time_proj(t).to(dtype))                 # fp32 sinusoid -> dtype -> MLP
    h = model.x_embedder(x)
    ehs = model.context_embedder(ctx["emb"], t, ctx["mask"])                # token refiner (casts its sinusoid)
    ehs = ehs + model.cond_type_embed(torch.zeros_like(ehs[:, :, 0], dtype=torch.long))
    ehs2 = model.context_embedder_2(ctx["emb2"])
    ehs2 = ehs2 + model.cond_type_embed(torch.ones_like(ehs2[:, :, 0], dtype=torch.long))
    img = ctx.get("image_embeds")
    if img is None:
        img = torch.zeros(1, C.VISION_TOKENS, C.VISION_DIM, dtype=dtype, device=x.device)
    ehs3 = model.image_embedder(img)
    if torch.all(img == 0):
        ehs3 = ehs3 * 0.0
        m3 = torch.zeros(ehs3.shape[:2], dtype=torch.bool, device=x.device)
    else:
        m3 = torch.ones(ehs3.shape[:2], dtype=torch.bool, device=x.device)
    ehs3 = ehs3 + model.cond_type_embed(2 * torch.ones_like(ehs3[:, :, 0], dtype=torch.long))
    m1, m2 = ctx["mask"].bool(), ctx["mask2"].bool()
    # valid tokens in the model's order (image, ByT5, Qwen); the padded slots that follow them are dropped
    e = torch.cat([ehs3[0][m3[0]], ehs2[0][m2[0]], ehs[0][m1[0]]], dim=0)[None]
    return h, e, temb, rope


def _epilogue(model, h, temb, shape):
    b, _, f, hh, ww = shape
    p_t, p = model.config.patch_size_t, model.config.patch_size
    h = model.proj_out(model.norm_out(h, temb))
    h = h.reshape(b, f // p_t, hh // p, ww // p, -1, p_t, p, p).permute(0, 4, 1, 5, 2, 6, 3, 7)
    return h.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def denoise(model, lat, t, ctx):
    """Velocity for latent `lat` [1, 32, F, H, W] at timestep t (float32), model dtype."""
    dtype = model_dtype(model)
    x = _model_input(lat, dtype)
    t = _tvec(t, x.device)
    h, e, temb, rope = _prologue(model, x, t, ctx)
    for block in model.transformer_blocks:
        h, e = block(h, e, temb, None, rope)
    return _epilogue(model, h, temb, x.shape)


def forward_to_block(model, lat, t, ctx, n_blocks: int, checkpoint: bool = False):
    """Prologue + blocks 0..n_blocks-1; the video rows [1, TOKENS, 2048] of block n_blocks-1's output."""
    assert 1 <= n_blocks <= len(model.transformer_blocks), n_blocks
    x = _model_input(lat, model_dtype(model))
    h, e, temb, rope = _prologue(model, x, _tvec(t, x.device), ctx)
    use_ckpt = checkpoint and torch.is_grad_enabled()
    for block in model.transformer_blocks[:n_blocks]:
        if use_ckpt:
            h, e = torch.utils.checkpoint.checkpoint(block, h, e, temb, None, rope, use_reentrant=False)
        else:
            h, e = block(h, e, temb, None, rope)
    return h


def model_forward(model, lat, t, ctx, t_dtype=None):
    """The unmodified diffusers forward (dense masked attention), pipeline call convention: timestep in
    t_dtype (default the model dtype, as the pipeline does), zero image embeds."""
    dtype = model_dtype(model)
    x = _model_input(lat, dtype)
    b = x.shape[0]
    t = _tvec(t, x.device).expand(b).to(t_dtype or dtype)
    img = torch.zeros(b, C.VISION_TOKENS, C.VISION_DIM, dtype=dtype, device=x.device)
    rep = lambda v: v.expand(b, *v.shape[1:])
    return model(hidden_states=x, timestep=t, encoder_hidden_states=rep(ctx["emb"]),
                 encoder_attention_mask=rep(ctx["mask"]), encoder_hidden_states_2=rep(ctx["emb2"]),
                 encoder_attention_mask_2=rep(ctx["mask2"]), image_embeds=img, return_dict=False)[0]


# --------------------------------------------------------------- samplers --

@torch.no_grad()
def sample_teacher(model, lat, ctx, neg, device, steps: int = C.TEACHER_STEPS,
                   guidance: float = C.TEACHER_GUIDANCE, step_cb=None, stop_after: int = None):
    """Euler 50 at shift 5, CFG v = vu + g (vc - vu); latents in the model dtype (pipeline semantics).
    step_cb(i, lat_after, vc, vu) after each step; stop_after ends the loop early (parity checks)."""
    sch = teacher_scheduler(device, steps)
    lat = lat.to(device, model_dtype(model))
    for i, t in enumerate(sch.timesteps):
        vc = denoise(model, lat, t, ctx)
        vu = denoise(model, lat, t, neg)
        v = vu + guidance * (vc - vu)
        lat = sch.step(v, t, lat, return_dict=False)[0]
        if step_cb is not None:
            step_cb(i, lat, vc, vu)
        if stop_after is not None and i + 1 >= stop_after:
            break
    return lat


@torch.no_grad()
def sample_student(model, lat, ctx, device, shift: float = C.STUDENT_SHIFT, step_hook=None, step_cb=None,
                   adapter_gate: bool = False):
    """LightX2V step-distill sampler (4 steps, guidance 1); latents in the model dtype between steps.
    step_hook(k) before step k; adapter_gate disables adapters from the second step on."""
    sig, ts = student_schedule(shift)
    lat = lat.to(device, model_dtype(model))
    n = len(ts)
    for k in range(n):
        if step_hook is not None:
            step_hook(k)
        if adapter_gate and k == 1:
            model.disable_adapters()
        v = denoise(model, lat, ts[k], ctx).float()
        x = lat.float() - sig[k] * v
        if k < n - 1:
            x = x + v * sig[k + 1]
        lat = x.to(lat.dtype)
        if step_cb is not None:
            step_cb(k, lat, v)
    return lat


# ------------------------------------------------------------------ decode --

_VAE: dict = {}


def vae(device, dtype=DTYPE):
    """AutoencoderKLHunyuanVideo15 (repo fp32 weights in `dtype`), tiling on as in the pipeline examples."""
    key = (str(device), str(dtype))
    v = _VAE.get(key)
    if v is None:
        from diffusers import AutoencoderKLHunyuanVideo15
        v = AutoencoderKLHunyuanVideo15.from_pretrained(teacher_dir("vae"), subfolder="vae", torch_dtype=dtype)
        v.enable_tiling()
        _VAE[key] = v = v.to(device).eval().requires_grad_(False)
    return v


@torch.no_grad()
def decode(lat, device) -> np.ndarray:
    """Latents -> uint8 [B, T, H, W, 3]: z / scaling_factor, VAE decode, ((x / 2 + 0.5).clamp(0, 1) * 255).round()."""
    m = vae(device)
    vid = m.decode(lat.to(device, m.dtype) / m.config.scaling_factor, return_dict=False)[0]   # [B, 3, T, H, W]
    vid = ((vid.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
    return vid.permute(0, 2, 3, 4, 1).contiguous().cpu().numpy()


def noise(prompt_idx: int, clip: int) -> torch.Tensor:
    """Initial latent of clip k of VBench prompt i: rediverse.seeds.wan_eval_seed(i, k) (the video rule),
    CPU float32 [1, 32, 21, 30, 53]; teacher and student start from this same tensor."""
    from rediverse.seeds import cpu_randn, wan_eval_seed
    return cpu_randn(wan_eval_seed(prompt_idx, clip), (1,) + C.LATENT_SHAPE)


# --------------------------------------------------------------- ReDiverse --

def check_tau(tau: int, shift: float = C.STUDENT_SHIFT) -> dict:
    """Assert that teacher forward `tau` is the nearest-sigma_out forward to the student's sigma after step 1, or
    the runner-up of a tie within 1e-4; returns its sigmas (recorded in banks, adapters and direction files)."""
    tt = tau_table(shift)
    near = tt["nearest"]
    assert tau == near[0]["k"] or (tau == near[1]["k"] and abs(abs(near[1]["err"]) - abs(near[0]["err"])) < 1e-4), \
        f"tau {tau} is not the nearest teacher forward: {near[:2]}"
    n = next(x for x in near if x["k"] == tau)
    return dict(k=tau, sigma_in=n["sigma_in"], sigma_out=n["sigma_out"], student_sigma1=tt["student_sigma1"],
                student_shift=shift, runner_up=[x["k"] for x in near if x["k"] != tau][0])


def file_sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
