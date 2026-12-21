"""Loading, text contexts, schedules, samplers, noise and decode for the wan2x students.

Dtype policy as in wan/: `_keep_in_fp32_modules` neutralised while loading (every parameter in the requested dtype),
RoPE buffers left alone, latents carried in float32 (float64 inside the rcm loop, as upstream), timesteps float32.
Parity runs pass dtype=torch.float32.

rcm-format students (DMAD, rCM) are rcm `WanModel` state dicts in native Wan key names. They are converted exactly as
upstream loads them (DMAD sample_videos.load_dit_weights: generator/generator_ema unwrap, "model." / "net." /
"_fsdp_wrapped_module." prefixes stripped, patch_embedding reshaped), then renamed by diffusers'
convert_wan_transformer_to_diffusers into a WanTransformer3DModel built from the teacher config; the key set is asserted.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

import torch

from wan2x import config as C
from wan import model as WM          # pure helpers only (embed, _prologue, forward_to_block, assert_truncation_matches)

DTYPE = torch.bfloat16


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))):
        h.update(os.path.basename(p).encode()); h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ hub files --
def snapshot(repo: str, rev: str, patterns) -> str:
    from huggingface_hub import constants, snapshot_download
    return snapshot_download(repo, revision=rev, allow_patterns=list(patterns), local_files_only=constants.HF_HUB_OFFLINE)


AUX_SUBFOLDERS = ("text_encoder", "tokenizer", "vae")


def teacher_dir(fam: dict, *subfolders: str, files: tuple = ()) -> str:
    """Teacher snapshot; for a family with aux_repo the text_encoder / tokenizer / vae come from that repo
    (LFS-identical files, so they are not downloaded twice)."""
    repo, rev = fam["teacher_repo"], fam["teacher_rev"]
    if fam.get("aux_repo") and subfolders and not files and all(x in AUX_SUBFOLDERS for x in subfolders):
        repo, rev = fam["aux_repo"], fam["aux_rev"]
    aux = fam.get("aux") or {}
    if aux and subfolders and not files and all(x in aux for x in subfolders):
        srcs = {aux[x] for x in subfolders}
        assert len(srcs) == 1, f"subfolders {subfolders} come from different repos: {srcs}"
        repo, rev = srcs.pop()
    return snapshot(repo, rev, [f"{s}/*" for s in subfolders] + list(files))


def student_path(st: dict) -> str:
    if st["fmt"] == "diffusers":
        return snapshot(st["repo"], st["rev"], ["transformer/*", "model_index.json"])
    from huggingface_hub import constants, hf_hub_download
    return hf_hub_download(st["repo"], st["file"], revision=st["rev"], local_files_only=constants.HF_HUB_OFFLINE)


# --------------------------------------------------------------------- models --
def _neutral_fp32():
    from diffusers import WanTransformer3DModel

    class _Ctx:
        def __enter__(self):
            self.saved = WanTransformer3DModel._keep_in_fp32_modules
            WanTransformer3DModel._keep_in_fp32_modules = None

        def __exit__(self, *a):
            WanTransformer3DModel._keep_in_fp32_modules = self.saved
    return _Ctx()


def _finish(model, fam, dtype, device):
    bad = sorted(n for n, p in model.named_parameters() if p.dtype != dtype)
    assert not bad, f"non-{dtype} parameters: {bad[:4]}"
    assert len(model.blocks) == fam["n_blocks"], f"{len(model.blocks)} blocks, want {fam['n_blocks']}"
    return model.to(device).eval().requires_grad_(False)


def teacher_config(fam: dict) -> dict:
    from diffusers import WanTransformer3DModel
    return WanTransformer3DModel.load_config(teacher_dir(fam, files=("transformer/config.json",)), subfolder="transformer")


def load_teacher(fam: dict, device, dtype=DTYPE):
    from diffusers import WanTransformer3DModel
    with _neutral_fp32():
        m = WanTransformer3DModel.from_pretrained(teacher_dir(fam, "transformer"), subfolder="transformer", torch_dtype=dtype)
    return _finish(m, fam, dtype, device)


RCM_TRAINING_COUNTERS = ("accum_image_sample_counter", "accum_iteration", "accum_train_in_hours",
                         "accum_video_sample_counter")


def rcm_native_state_dict(path: str):
    """The upstream (DMAD sample_videos.load_dit_weights) view of an rcm-format checkpoint, plus a report."""
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    rep = dict(top_keys=sorted(sd.keys())[:8] if isinstance(sd, dict) else type(sd).__name__, n_top=len(sd))
    for key in ["generator", "generator_ema"]:             # upstream order: `generator` wins when both exist
        if key in sd.keys():
            rep.setdefault("unwrapped", []).append(key)
            sd = sd[key]
    stripped = {}
    for prefix in ["model.", "net.", "_fsdp_wrapped_module."]:
        n = sum(1 for k in sd if k.startswith(prefix))
        if n:
            stripped[prefix] = n
        sd = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in sd.items()}
    rep["stripped_prefixes"] = stripped
    # training counters stored next to the weights in the rCM .pt (rcm's own loader ignores them via strict=False)
    dropped = {k: (float(sd[k]) if torch.is_tensor(sd[k]) and sd[k].numel() == 1 else repr(sd[k])[:40])
               for k in RCM_TRAINING_COUNTERS if k in sd}
    sd = {k: v for k, v in sd.items() if k not in RCM_TRAINING_COUNTERS}
    rep["dropped_training_counters"] = dropped
    bad = sorted(k for k, v in sd.items() if not torch.is_tensor(v))
    assert not bad, f"non-tensor entries left after dropping the known counters: {bad[:6]}"
    rep["n_tensors"] = len(sd)
    rep["dtypes"] = sorted({str(v.dtype) for v in sd.values()})
    return sd, rep


def load_student(st: dict, device, dtype=DTYPE, report: dict = None):
    """Frozen WanTransformer3DModel of a student, every parameter in `dtype`."""
    from diffusers import WanTransformer3DModel
    fam = C.family(st["family"])
    if st["fmt"] == "diffusers":
        with _neutral_fp32():
            m = WanTransformer3DModel.from_pretrained(student_path(st), subfolder="transformer", torch_dtype=dtype)
        return _finish(m, fam, dtype, device)
    from accelerate import init_empty_weights
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

    cfg = teacher_config(fam)
    with init_empty_weights(include_buffers=False):
        model = WanTransformer3DModel.from_config(cfg)
    if st["fmt"] == "native_st":                    # native Wan keys in one safetensors file (wan.model._load_student)
        from safetensors.torch import load_file
        sd = load_file(student_path(st))
        assert len(sd) == st["n_tensors"], f"{len(sd)} tensors, want {st['n_tensors']}"
        rep = dict(n_tensors=len(sd), dtypes=sorted({str(v.dtype) for v in sd.values()}))
    else:
        sd, rep = rcm_native_state_dict(student_path(st))
    pe = model.patch_embedding.weight.shape
    for k in list(sd):
        if k.endswith("patch_embedding.weight") and tuple(sd[k].shape) != tuple(pe):
            rep["patch_embedding_reshaped_from"] = list(sd[k].shape)
            sd[k] = sd[k].reshape(pe)
    sd = convert_wan_transformer_to_diffusers(dict(sd))
    want, got = set(model.state_dict().keys()), set(sd.keys())
    assert got == want, (f"key sets differ: student-only {sorted(got - want)[:4]}, model-only {sorted(want - got)[:4]} "
                         f"({len(got)} vs {len(want)})")
    sd = {k: v.to(dtype) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True, assign=True)
    if report is not None:
        report.update(rep, n_converted=len(got))
    return _finish(model, fam, dtype, device)


# ------------------------------------------------------------------- text --
def text_encoder(fam: dict, device):
    """(T5Tokenizer, UMT5EncoderModel bf16) of the family's teacher repo (the wan/ convention)."""
    from transformers import T5Tokenizer, UMT5EncoderModel
    path = teacher_dir(fam, "tokenizer", "text_encoder")
    tok = T5Tokenizer.from_pretrained(path, subfolder="tokenizer")
    enc = UMT5EncoderModel.from_pretrained(path, subfolder="text_encoder", torch_dtype=DTYPE)
    return tok, enc.to(device).eval().requires_grad_(False)


def _save_ctx(path, emb, **meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    assert emb.shape == (1, C.TEXT_LEN, C.TEXT_DIM) and emb.dtype == DTYPE, (emb.shape, emb.dtype)
    torch.save(dict(encoder_hidden_states=emb.cpu(), **meta), path + f".tmp{os.getpid()}")
    os.replace(path + f".tmp{os.getpid()}", path)


def ensure_contexts(fam: dict, ids, device, texts):
    """UMT5 contexts of the VBench prompts `ids` and of the family's negative prompt (wan.model.embed convention)."""
    jobs = [(C.ctx_path(fam["name"], i), texts[i], dict(prompt_idx=i, prompt=texts[i])) for i in ids]
    jobs.append((C.neg_ctx_path(fam["name"]), fam["neg"], dict(prompt=fam["neg"])))
    todo = [j for j in jobs if not os.path.exists(j[0])]
    if not todo:
        return
    tok, enc = text_encoder(fam, device)
    for path, text, meta in todo:
        emb, seq_len = WM.embed(tok, enc, text, device)
        _save_ctx(path, emb, seq_len=seq_len, teacher_repo=fam["teacher_repo"], teacher_rev=fam["teacher_rev"], **meta)
        print(f"[ctx] {os.path.basename(path)} seq_len={seq_len} {text[:60]!r}", flush=True)
    del enc
    torch.cuda.empty_cache()


def load_ctx(path: str, prompt: str = None):
    d = torch.load(path, map_location="cpu", weights_only=True)
    if prompt is not None:
        assert d["prompt"] == prompt, f"{path} holds {d['prompt']!r}, expected {prompt!r}"
    e = d["encoder_hidden_states"]
    assert e.shape == (1, C.TEXT_LEN, C.TEXT_DIM), e.shape
    return e


# -------------------------------------------------------------- schedules --
def teacher_scheduler(fam: dict, device=None, steps: int = None):
    """The teacher's repo UniPCMultistepScheduler (its flow shift asserted), `steps` steps from index 0."""
    from diffusers import UniPCMultistepScheduler
    sch = UniPCMultistepScheduler.from_pretrained(teacher_dir(fam, "scheduler"), subfolder="scheduler")
    assert float(sch.config.flow_shift) == fam["teacher_shift"], (sch.config.flow_shift, fam["teacher_shift"])
    sch.set_timesteps(steps or fam["teacher_steps"], device=device)
    sch.set_begin_index(0)
    assert abs(float(sch.sigmas[0]) - 1.0) < 1e-5
    return sch


def teacher_forwards(fam: dict) -> list[dict]:
    sch = teacher_scheduler(fam)
    ts, sg = [float(t) for t in sch.timesteps], [float(s) for s in sch.sigmas]
    return [dict(k=k, t=ts[k - 1], sigma_in=sg[k - 1], sigma_out=sg[k]) for k in range(1, len(ts) + 1)]


def bf16_timestep(t: float, mul: str) -> float:
    """The value upstream feeds the net: (t * 1000).to(bf16), multiplied in float64 (DMAD) or float32 (rCM)."""
    x = torch.tensor(t, dtype=torch.float64)
    x = x * 1000.0 if mul == "float64" else x.float() * 1000.0
    return float(x.to(torch.bfloat16))


def fastvideo_table(shift: float, n: int = 1000):
    """FastVideo FlowMatchEulerDiscreteScheduler(shift).__init__ tables (float32): timesteps, sigmas."""
    import numpy as np
    ts = torch.from_numpy(np.linspace(1, n, n, dtype=np.float32)[::-1].copy()).to(torch.float32)
    s = ts / n
    s = shift * s / (1 + (shift - 1) * s)
    return s * n, s


def fastvideo_sigma(t: float, shift: float, f64: bool) -> float:
    """sigma of timestep t by nearest-timestep lookup (pred_noise_to_pred_video uses the float64 tables,
    add_noise the float32 ones)."""
    ts, s = fastvideo_table(shift)
    if f64:
        ts, s = ts.double(), s.double()
    i = int(torch.argmin((ts - t).abs()))
    return float(s[i])


def euler_sigmas(st: dict) -> list[float]:
    """wan.model.student_sigmas: shift * b / (1 + (shift - 1) b) on linspace(1, 0, steps + 1), float64."""
    b = torch.linspace(1, 0, st["euler_steps"] + 1, dtype=torch.float64)
    sh = st["euler_shift"]
    return [float(v) for v in sh * b / (1.0 + (sh - 1.0) * b)]


def student_schedule(st: dict) -> list[dict]:
    """Per student step: net timestep, sigma read, sigma landed after the step."""
    if st["sampler"] == "euler":
        sg = euler_sigmas(st)
        return [dict(step=k + 1, t_net=sg[k] * 1000.0, sigma_in=sg[k], sigma_out=sg[k + 1]) for k in range(len(sg) - 1)]
    if st["sampler"] == "rcm":
        rf = st["rf_t"]
        return [dict(step=k + 1, t_net=bf16_timestep(rf[k], st["timestep_mul"]), sigma_in=rf[k], sigma_out=rf[k + 1])
                for k in range(len(rf) - 1)]
    ts = st["dmd_t"]
    return [dict(step=k + 1, t_net=float(ts[k]), sigma_in=fastvideo_sigma(ts[k], st["dmd_shift"], True),
                 sigma_out=(fastvideo_sigma(ts[k + 1], st["dmd_shift"], False) if k + 1 < len(ts) else 0.0))
            for k in range(len(ts))]


def tau(st: dict) -> dict:
    """tau = the teacher forward whose sigma_out is nearest the student's sigma after its first step (checklist 6),
    from the real schedules (teacher repo UniPC, student contract)."""
    fam = C.family(st["family"])
    s1 = student_schedule(st)[0]["sigma_out"]
    r = min(teacher_forwards(fam), key=lambda r: abs(r["sigma_out"] - s1))
    return dict(r, student_sigma_after_step1=s1, err=abs(r["sigma_out"] - s1))


def student_first_input(st: dict, eps):
    """The student's first-step net input from the unit noise eps, as upstream builds it: rcm x = (eps in float64)
    * t0 cast to bf16; FastVideo DMD eps in bf16. Returns (bf16 input, float32 net timestep)."""
    s0 = student_schedule(st)[0]
    x = eps.to(torch.float64) * s0["sigma_in"] if st["sampler"] == "rcm" else eps
    return x.to(DTYPE), s0["t_net"]


@torch.no_grad()
def teacher_tau_activation(fam: dict, model, lat, emb, neg, device, k: int, block: int, guidance: float = None):
    """blocks[block] output of the teacher's CONDITIONAL branch at forward k of its repo UniPC schedule, after k-1
    steps from `lat` [B, ...] (float32 unit noise). guidance=None: conditional-only rollout (TF directions);
    otherwise CFG v = vu + w (v - vu) on the k-1 rollout steps (FT bank). Forward k is truncated after `block`
    (wan.model.forward_to_block, bit-exact with the full forward). Returns (h [B, tokens, dim] bf16, where)."""
    sch = teacher_scheduler(fam, device)
    x = lat.to(device, torch.float32)
    for i in range(k - 1):
        t = sch.timesteps[i]
        v = call(model, x, emb, float(t), device)
        if guidance is not None:
            vu = call(model, x, neg, float(t), device)
            v = vu + guidance * (v - vu)
        x = sch.step(v, t, x, return_dict=False)[0]
    t = sch.timesteps[k - 1]
    b = x.shape[0]
    dt = next(model.parameters()).dtype
    tt = torch.full((b,), float(t), dtype=torch.float32, device=device)
    h = WM.forward_to_block(model, x.to(dt), tt, emb.to(device, dt).expand(b, -1, -1), block + 1, checkpoint=False)
    return h, dict(k=k, t=float(t), sigma_in=float(sch.sigmas[k - 1]), sigma_out=float(sch.sigmas[k]))


def n_renoise(st: dict) -> int:
    return 0 if st["sampler"] == "euler" else len(student_schedule(st)) - 1


# ------------------------------------------------------------------- noise --
def clip_noise(fam: dict, seed: int, n_extra: int):
    """(initial noise [1, *latent_shape], [n_extra re-noise draws of the same shape]), CPU float32.
    One CPU generator: the initial latent first (for wan2.1 identical to rediverse.seeds.wan_latent(seed)),
    then the student's re-noising draws (the fastframes.model.clip_noise convention)."""
    g = torch.Generator("cpu").manual_seed(int(seed))
    shape = (1, *fam["latent_shape"])
    init = torch.randn(shape, generator=g)
    return init, [torch.randn(shape, generator=g) for _ in range(n_extra)]


# --------------------------------------------------------------- forwards --
def call(model, lat, emb, t_val: float, device):
    """One denoiser call in the model's dtype; float32 timestep [B]; returns the velocity in the model's dtype."""
    dt = next(model.parameters()).dtype
    b = lat.shape[0]
    t = torch.full((b,), float(t_val), dtype=torch.float32, device=device)
    with torch.no_grad():
        return model(hidden_states=lat.to(device, dt), timestep=t,
                     encoder_hidden_states=emb.to(device, dt).expand(b, -1, -1), return_dict=False)[0]


@torch.no_grad()
def sample_teacher(fam: dict, model, lat, emb, neg, device, steps: int = None, guidance: float = None,
                   n_steps_run: int = None, record: list = None):
    """UniPC (repo shift), CFG v = vu + w (v - vu) on the model-dtype velocities, fp32 latent update
    (the WanPipeline arithmetic). record gets (first conditional velocity, latents after each step)."""
    sch = teacher_scheduler(fam, device, steps)
    g = fam["teacher_guidance"] if guidance is None else guidance
    lat = lat.to(device, torch.float32)
    for i, t in enumerate(sch.timesteps):
        if n_steps_run is not None and i >= n_steps_run:
            break
        v = call(model, lat, emb, float(t), device)
        vu = call(model, lat, neg, float(t), device)
        if record is not None and i == 0:
            record.append(v.float().cpu())
        v = vu + g * (v - vu)
        lat = sch.step(v, t, lat, return_dict=False)[0]
        if record is not None:
            record.append(lat.float().cpu())
    return lat


@torch.no_grad()
def sample_rcm(st: dict, model, init, noises, emb, device, step_hook=None, record: list = None):
    """The rcm re-noise loop (DMAD sample_bidirectional / rcm infer): float64 latents, bf16-rounded net timesteps."""
    sched = student_schedule(st)
    x = init.to(device, torch.float64) * sched[0]["sigma_in"]
    for k, s in enumerate(sched):
        if step_hook is not None:
            step_hook(k)
        v = call(model, x, emb, s["t_net"], device).to(torch.float64)
        if record is not None and k == 0:
            record.append(v.float().cpu())
        tc, tn = s["sigma_in"], s["sigma_out"]
        x = (1 - tn) * (x - tc * v) + (tn * noises[k].to(device, torch.float64) if k < len(noises) else 0.0)
        if record is not None:
            record.append(x.float().cpu())
    return x.float()


@torch.no_grad()
def sample_fastvideo_dmd(st: dict, model, init, noises, emb, device, step_hook=None, record: list = None):
    """Transcription of FastVideo DmdDenoisingStage (commit in config): model input bf16, x0 = x - sigma v in float64
    cast to the prediction dtype, re-noise (1 - s') x0 + s' n with the float32 table, result in the noise dtype
    (bf16: the noise is drawn in the prediction dtype upstream; here our float32 draw is rounded to it)."""
    sched = student_schedule(st)
    lat = init.to(device, torch.float32)
    for k, s in enumerate(sched):
        if step_hook is not None:
            step_hook(k)
        v = call(model, lat, emb, s["t_net"], device)
        if record is not None and k == 0:
            record.append(v.float().cpu())
        x0 = (lat.double() - s["sigma_in"] * v.double()).to(v.dtype)
        if k < len(sched) - 1:
            n = noises[k].to(device, v.dtype)
            sn = torch.tensor(s["sigma_out"], dtype=torch.float32, device=device)
            lat = ((1 - sn) * x0 + sn * n).type_as(n)
        else:
            lat = x0
        if record is not None:
            record.append(lat.float().cpu())
    return lat.float()


@torch.no_grad()
def sample_euler(st: dict, model, init, noises, emb, device, step_hook=None, record: list = None):
    """Flow Euler (wan.model.sample_student): float32 latent, v cast to float32, t = 1000 sigma, guidance 1."""
    sched = student_schedule(st)
    lat = init.to(device, torch.float32)
    for k, s in enumerate(sched):
        if step_hook is not None:
            step_hook(k)
        v = call(model, lat, emb, s["t_net"], device)
        if record is not None and k == 0:
            record.append(v.float().cpu())
        lat = lat + (s["sigma_out"] - s["sigma_in"]) * v.float()
        if record is not None:
            record.append(lat.float().cpu())
    return lat


def sample_student(st: dict, model, init, noises, emb, device, step_hook=None, record=None):
    f = dict(rcm=sample_rcm, euler=sample_euler).get(st["sampler"], sample_fastvideo_dmd)
    return f(st, model, init, noises, emb, device, step_hook=step_hook, record=record)


# ----------------------------------------------------------------- decode --
_VAE: dict = {}


def vae(fam: dict, device):
    key = (fam["name"], str(device))
    if key not in _VAE:
        from diffusers import AutoencoderKLWan
        v = AutoencoderKLWan.from_pretrained(teacher_dir(fam, "vae"), subfolder="vae", torch_dtype=torch.float32)
        _VAE[key] = v.to(device).eval().requires_grad_(False)
    return _VAE[key]


def decode(fam: dict, lat, device):
    """Latents -> uint8 [B, T, H, W, 3] with the family's float32 VAE (z * std + mean, as WanPipeline)."""
    m_vae = vae(fam, device)
    cfg = m_vae.config
    z = cfg.z_dim
    assert lat.shape[1] == z == len(cfg.latents_mean) == len(cfg.latents_std)
    m = torch.tensor(cfg.latents_mean, dtype=torch.float32, device=device).view(1, z, 1, 1, 1)
    s = torch.tensor(cfg.latents_std, dtype=torch.float32, device=device).view(1, z, 1, 1, 1)
    with torch.no_grad():
        vid = m_vae.decode((lat.to(device, torch.float32) * s + m).to(m_vae.dtype), return_dict=False)[0]
    vid = ((vid.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
    return vid.permute(0, 2, 3, 4, 1).contiguous().cpu().numpy()


def write_json(path: str, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + f".tmp{os.getpid()}", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + f".tmp{os.getpid()}", path)
