"""Kandinsky 6.0 Pro on FastGen: the PDD student, its teacher, text contexts, the first-step read, decoding.

Student   `load_student` builds FastGen's Kandinsky6PDD network from the overlay configuration as the student's model card
          does (the network from the teacher repository, then every transformer weight replaced by the student's) and
          prepares it in bf16. `sample_student` runs FastGen's PDD sampler (`PDDModel.generator_fn`) unmodified, from our noise
          and text contexts: 8 network calls, no CFG.
Teacher   `load_teacher` / `sample_teacher`: FastGen's Kandinsky6 network and its native sampler (50 Euler steps, shift 5, CFG 5),
          the network that PDD distils from.
Blocks    Fused block l returns (video rows [B, 50220, 4096], audio rows). ReDiverse reads and edits the video rows only.
          `StudentFirstStep` is the student's first sampler call truncated after block l; `teacher_state` + `teacher_read` give
          the teacher's rows at forward tau. Both use FastGen's own early-exit feature path.
Precision bf16 weights and states, float32 time and modulation math (FastGen's native contract). The transformers run with
          the CUDA flags of the student's recipe (`set_backend`), text encoding and decoding with TF32 off (`plain_backend`).

Seeds: clip k of prompt index i starts from seeds.wan_eval_seed(i, k) (video) and seeds.h3_eval_audio_seed(i) (audio, one draw
per prompt), both drawn on the CPU in float32 and rounded to bf16 once.
"""
from __future__ import annotations

import copy
import gc
import json
import os
import subprocess
import time

import numpy as np
import torch

from kandinsky6 import config as C
from rediverse import seeds
from rediverse.video_io import write_mp4

DTYPE = torch.bfloat16


def is_cuda(device) -> bool:
    return str(device).startswith("cuda")


def peak_gib(device) -> float:
    return torch.cuda.max_memory_allocated(device) / 2 ** 30 if is_cuda(device) else 0.0


def check_gpu(device) -> str:
    """The name of the GPU, after checking that this PyTorch build has kernels for it and multiplies bf16 matrices correctly."""
    if not is_cuda(device):
        return "cpu"
    arch, cap = torch.cuda.get_arch_list(), torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    assert f"sm_{cap[0]}{cap[1]}" in arch, f"torch {torch.__version__} has no sm_{cap[0]}{cap[1]} kernels for {name}: {arch}"
    g = torch.Generator("cpu").manual_seed(0)
    a, b = torch.randn(512, 512, generator=g), torch.randn(512, 512, generator=g)
    ref = a.to(DTYPE).float() @ b.to(DTYPE).float()
    err = rel((a.to(device, DTYPE) @ b.to(device, DTYPE)).float().cpu(), ref)
    assert err < 1e-2, f"bf16 matmul on {name}: relative error {err}"
    return name


def rel(a, b) -> float:
    """|| a - b || / || b ||."""
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


# ------------------------------------------------------------------ noise --

def video_noise(i: int, k: int) -> torch.Tensor:
    """Initial video latent of clip k of prompt index i: [1, 16, 31, 60, 108] bf16."""
    return seeds.cpu_randn(seeds.wan_eval_seed(i, k), C.LATENT_SHAPE).to(DTYPE)


def audio_noise(i: int) -> torch.Tensor:
    """Initial audio latent of prompt index i, shared by all its clips: [1, 40, 218] bf16."""
    return seeds.cpu_randn(seeds.h3_eval_audio_seed(i), (1, C.AUDIO_CHANNELS, C.AUDIO_LENGTH)).to(DTYPE)


def train_video(ci: int, ni: int) -> torch.Tensor:
    """Training noise ni of caption ci (rediverse.seeds.train_noise)."""
    return seeds.train_noise(ci, ni, C.LATENT_SHAPE).to(DTYPE)


def train_audio(ci: int) -> torch.Tensor:
    return seeds.cpu_randn(C.TRAIN_AUDIO_SEED0 + ci, (1, C.AUDIO_CHANNELS, C.AUDIO_LENGTH)).to(DTYPE)


# ----------------------------------------------------------------- FastGen --

def fastgen_config():
    """The student's FastGen configuration (the overlay file of kandinsky6/setup_fastgen.sh)."""
    C.use_fastgen()
    from fastgen.configs.experiments.Kandinsky6.config_pdd_t2va import create_config
    return create_config()


def set_backend(cfg):
    """The CUDA flags of the student's recipe, set by FastGen: TF32 matmuls, no TF32 convolutions, deterministic cuDNN."""
    from fastgen.utils.scripts import set_cuda_backend
    t = cfg.trainer
    set_cuda_backend(t.cudnn.deterministic, t.cudnn.benchmark, t.tf32_matmul, t.tf32_conv, t.fp16_reduced_precision_reduction,
                     torch_compile_enabled=False)


def plain_backend():
    """The flags of text encoding and decoding: no TF32, cuDNN defaults. Set through the same PyTorch interface as FastGen's
    set_cuda_backend, because PyTorch does not accept a mix with the older allow_tf32 switches."""
    torch.backends.cudnn.deterministic = torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.conv.fp32_precision = torch.backends.cuda.matmul.fp32_precision = "ieee"


def free(device):
    gc.collect()
    if is_cuda(device):
        torch.cuda.empty_cache()


# ------------------------------------------------------------ text contexts --

def negative_prompt() -> str:
    """The teacher's default negative prompt."""
    from diffusers import Kandinsky6TI2VAPipeline
    return Kandinsky6TI2VAPipeline._DEFAULT_NEGATIVE_PROMPT


def load_text_encoder(device):
    """FastGen's Kandinsky 6 text encoder: Qwen2.5-VL in bf16 and the CLIP text model in float32 (teacher repository)."""
    C.use_fastgen()
    from fastgen.networks.Kandinsky6.preprocessors import Kandinsky6TextEncoder
    enc = Kandinsky6TextEncoder(C.teacher_dir(), None, C.MAX_TEXT_TOKENS)
    enc.prepare_module(device, precision_model=DTYPE, precision_opt=None, trainable=False)
    return enc


@torch.no_grad()
def encode_text(enc, text: str, idx: int | None = None) -> dict:
    """One prompt's context on the CPU: tokens [1, 1024, 3584] and pooled [1, 768] in bf16, mask [1, 1024] bool."""
    tokens, pooled, mask = enc.encode([text])
    return dict(tokens=tokens.to(DTYPE).cpu(), pooled=pooled.to(DTYPE).cpu(), mask=mask.cpu(), text=text, idx=idx,
                max_seq=C.MAX_TEXT_TOKENS, teacher_rev=C.TEACHER_REVISION, code=C.code_hash())


def read_ctx(path: str) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=False)
    assert d["teacher_rev"] == C.TEACHER_REVISION and d["max_seq"] == C.MAX_TEXT_TOKENS, path
    assert d["tokens"].dtype == DTYPE and d["pooled"].dtype == DTYPE and d["mask"].dtype == torch.bool, path
    return d


def load_ctx(kind: str, idx: int | None = None) -> dict:
    """A context written by kandinsky6.encode_prompts."""
    return read_ctx(C.ctx_path(kind, idx))


def condition(ctx: dict, device) -> dict:
    return {"text": (ctx["tokens"].to(device), ctx["pooled"].to(device), ctx["mask"].to(device))}


# ----------------------------------------------------------------- student --

def read_safetensors(path: str) -> dict:
    """The whole file by one sequential read (much faster than memory-mapped page faults on network file systems)."""
    from safetensors.torch import load
    with open(path, "rb") as f:
        return load(f.read())


def load_student(device, cfg=None, gradient_checkpointing: bool = False):
    """(FastGen's Kandinsky6PDD network with the student's weights in bf16 on `device`, info).

    The network is built from the teacher repository, as on the student's model card; then every transformer tensor is
    replaced by the student's, shard by shard, and the key sets are compared."""
    cfg = cfg or fastgen_config()
    from fastgen.configs.instantiate import instantiate
    ncfg = copy.deepcopy(cfg.model.net)
    ncfg.model_id_or_local_path, ncfg.revision = C.teacher_dir(), None          # a local directory of the pinned revision
    ncfg.gradient_checkpointing = gradient_checkpointing
    t0 = time.time()
    net = instantiate(ncfg, student_grid_cfg=cfg.model.student_grid_cfg)
    t_build, tr = time.time() - t0, net.transformer
    dtypes = {k: v.dtype for k, v in tr.state_dict().items()}
    mid = f"visual_transformer_blocks.{len(tr.visual_transformer_blocks) // 2}."
    probe = sorted(k for k, v in tr.state_dict().items() if k.startswith(mid) and k.endswith("weight") and v.ndim == 2)[0]
    before = tr.state_dict()[probe].float().clone()
    sdir = os.path.join(C.student_dir(), "transformer")
    with open(os.path.join(sdir, "diffusion_pytorch_model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    seen = set()
    t0 = time.time()
    for shard in sorted(set(weight_map.values())):
        sd = {k: v.to(dtypes.get(k, v.dtype)) for k, v in read_safetensors(os.path.join(sdir, shard)).items()}
        res = tr.load_state_dict(sd, strict=False, assign=True)
        assert not res.unexpected_keys and not (seen & set(sd)), f"{shard}: unexpected keys {res.unexpected_keys[:5]} or duplicates"
        seen |= set(sd)
        del sd
    assert seen == set(dtypes) == set(weight_map), f"student keys differ: {sorted(seen ^ set(dtypes))[:5]}"
    info = dict(tensors=len(seen), params=sum(p.numel() for p in tr.parameters()),
                student_vs_teacher={probe: round(rel(tr.state_dict()[probe], before), 6)},
                build_s=round(t_build, 1), load_s=round(time.time() - t0, 1))
    net.prepare_module(device, precision_model=DTYPE, precision_opt=None, trainable=False)
    net.eval()
    gc.collect()
    print(f"[student] {C.STUDENT_REPO}@{C.STUDENT_REVISION[:8]} loaded: {info}", flush=True)
    return net, info


def sampler(cfg=None):
    """FastGen's PDDModel without its networks and optimizers: only what its samplers read (the configuration and the
    precisions derived from it)."""
    cfg = cfg or fastgen_config()
    from fastgen.methods import PDDModel
    from fastgen.utils.tensor import precision_to_dtype
    m = object.__new__(PDDModel)
    torch.nn.Module.__init__(m)
    mc = copy.deepcopy(cfg.model)
    mc.inference = True
    m.config = mc
    m.precision = precision_to_dtype(mc.precision)
    m.precision_model = precision_to_dtype(mc.precision_model, default=m.precision)
    m.precision_amp_infer = precision_to_dtype(mc.precision_amp_infer)
    m.precision_decoding = precision_to_dtype(mc.precision_decoding, default=m.precision)
    assert m.precision == m.precision_model == m.precision_decoding == DTYPE
    return m


def on_device(net, vnoise, anoise) -> dict:
    dev = next(net.parameters()).device
    return {"video": vnoise.to(dev, DTYPE), "audio": anoise.to(dev, DTYPE)}


@torch.no_grad()
def sample_student(net, smp, ctx, vnoise, anoise) -> dict:
    """The student's 8 steps (FastGen's generator_fn). Returns the final latents on the CPU: video [1, 16, 31, 60, 108] and
    audio [1, 40, 218], bf16."""
    x = on_device(net, vnoise, anoise)
    out = smp.generator_fn(net, x, condition=condition(ctx, x["video"].device))
    return {k: v.detach().cpu() for k, v in out.items()}


# ----------------------------------------------------------------- teacher --

def load_teacher(device, cfg=None):
    """FastGen's Kandinsky6 network with the teacher's weights in bf16 on `device`."""
    cfg = cfg or fastgen_config()
    from fastgen.configs.instantiate import instantiate
    tcfg = copy.deepcopy(cfg.model.teacher)
    tcfg.model_id_or_local_path, tcfg.revision, tcfg.gradient_checkpointing = C.teacher_dir(), None, False
    t0 = time.time()
    net = instantiate(tcfg)
    assert not hasattr(net, "pdd_steps")                    # the plain network, without the student's widened heads
    net.prepare_module(device, precision_model=DTYPE, precision_opt=None, trainable=False)
    net.eval()
    gc.collect()
    print(f"[teacher] {C.TEACHER_REPO}@{C.TEACHER_REVISION[:8]} loaded in {time.time() - t0:.0f} s", flush=True)
    return net


def teacher_times(device="cpu") -> torch.Tensor:
    """The native sampler's grid, float32: linspace(1, 0, 51), shifted by 5, end points exact."""
    t = torch.linspace(1, 0, C.TEACHER_STEPS + 1, device=device, dtype=torch.float32)
    t = C.SHIFT * t / (1 + (C.SHIFT - 1) * t)
    t[0], t[-1] = 1.0, 0.0
    return t


@torch.no_grad()
def sample_teacher(net, smp, ctx, neg, vnoise, anoise) -> dict:
    """FastGen's native teacher sampler, unmodified: Euler, 50 steps, shift 5, CFG 5 against `neg`."""
    assert float(smp.config.guidance_cfg.cfg.scale) == C.TEACHER_GUIDANCE
    x = on_device(net, vnoise, anoise)
    dev = x["video"].device
    out = smp.sample(net, x, condition=condition(ctx, dev), neg_condition=condition(neg, dev), sample_steps=C.TEACHER_STEPS,
                     shift=C.SHIFT)
    return {k: v.detach().cpu() for k, v in out.items()}


# -------------------------------------------------------------- block reads --

def check_tau(tau: int = C.TAU) -> dict:
    """tau is the teacher forward whose sigma_out is nearest the student's sigma after its first step (unique)."""
    times = [float(x) for x in teacher_times()]
    u = np.linspace(1, 0, C.PDD_HEADS + 1)[C.PDD_HEADS // C.STUDENT_STEPS]
    s1 = float(C.SHIFT * u / (1 + (C.SHIFT - 1) * u))
    err = sorted((abs(times[q] - s1), q) for q in range(1, len(times)))
    assert err[0][1] == tau and err[0][0] < err[1][0], f"tau {tau}: nearest forwards {err[:2]} to the student's sigma {s1}"
    return dict(k=tau, sigma_in=times[tau - 1], sigma_out=times[tau], student_sigma1=s1, runner_up=err[1][1])


def block_rows(net, state, t, cond, blocks) -> dict:
    """{block: video rows [B, 50220, 4096]} of one network call that stops after the deepest block of `blocks`. (The plain
    Kandinsky6.forward: the PDD network's own forward does not return features, and the blocks do not depend on its heads.)"""
    from fastgen.networks.Kandinsky6.network import Kandinsky6
    blocks = sorted(set(blocks))
    feats = Kandinsky6.forward(net, state, t, cond, feature_indices=set(blocks), return_features_early=True)
    rows = lambda v: v.permute(0, 2, 3, 4, 1).reshape(v.shape[0], -1, v.shape[1])        # [B, C, T, H, W] -> the block's rows
    return {b: rows(f["video"] if isinstance(f, dict) else f) for b, f in zip(blocks, feats)}


class StudentFirstStep:
    """The student's first sampler call (the state and the time that PDDModel feeds the network in step 1), read at blocks.
    With grad=True it is the forward pass of ReDiverse-FT training."""

    def __init__(self, net, smp):
        self.net, self.dev = net, next(net.parameters()).device
        grid = net.noise_scheduler.student_grid(device=self.dev)
        plan = smp._pdd_student_grid_plan(net, num_steps=len(grid) - 1, device=self.dev)
        self.t_init, self.t = grid[0], net.pdd_base_grid(device=self.dev)[int(plan.student_grid_indices[0])]

    def __call__(self, ctx, vnoise, anoise, blocks, grad: bool = False) -> dict:
        state = self.net.noise_scheduler.latents(on_device(self.net, vnoise, anoise), t_init=self.t_init)
        with torch.set_grad_enabled(grad):
            return block_rows(self.net, state, self.t.expand(vnoise.shape[0]), condition(ctx, self.dev), blocks)


@torch.no_grad()
def teacher_state(net, ctx, neg, vnoise, anoise, tau: int = C.TAU, guidance: float | None = C.TEACHER_GUIDANCE) -> dict:
    """{video, audio}: the teacher's state x_{tau-1} after tau - 1 Euler steps, with the arithmetic of FastGen's native sampler;
    CFG against `neg`, or conditional only with guidance None. It does not depend on the block."""
    x = on_device(net, vnoise, anoise)
    dev, b = x["video"].device, vnoise.shape[0]
    times = teacher_times(dev)
    deltas = times.diff()
    state = {k: net.cast_to_model_precision(v).clone() for k, v in x.items()}
    cond, negc = condition(ctx, dev), None if guidance is None else condition(neg, dev)
    for q in range(tau - 1):
        t = times[q].to(net.noise_scheduler.t_precision).expand(b)
        vel = net(state, t, cond, output_dtype=net.precision_model)
        if guidance is not None:
            ng = net(state, t, negc, output_dtype=net.precision_model)
            vel = {k: ng[k] + guidance * (vel[k] - ng[k]) for k in vel}
        state = {k: (state[k] + deltas[q] * vel[k]).to(state[k].dtype) for k in state}
    return state


@torch.no_grad()
def teacher_read(net, ctx, state, tau: int, blocks) -> dict:
    """{block: rows} of the conditional call of teacher forward tau from the state x_{tau-1}."""
    dev = next(net.parameters()).device
    state = {k: v.to(dev) for k, v in state.items()}
    assert all(v.dtype == DTYPE for v in state.values())
    t = teacher_times(dev)[tau - 1].to(net.noise_scheduler.t_precision).expand(state["video"].shape[0])
    return block_rows(net, state, t, condition(ctx, dev), blocks)


# ------------------------------------------------------------------ decoding --

def load_decoder(device):
    """The teacher repository's codecs: HunyuanVideo VAE (bf16, tiled), MMAudio VAE and vocoder."""
    from diffusers import Kandinsky6TI2VAPipeline
    pipe = Kandinsky6TI2VAPipeline.from_pretrained(C.teacher_dir(), transformer=None, text_encoder=None, tokenizer=None,
                                                   text_encoder_2=None, tokenizer_2=None, torch_dtype=DTYPE)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_tiling()
    return pipe


@torch.no_grad()
def decode(pipe, video, audio):
    """Final latents -> (uint8 frames [121, 480, 864, 3], mono float32 waveform at 44.1 kHz), as the diffusers pipeline does."""
    dev = pipe._execution_device
    v = pipe.vae.decode(video.to(dev).to(pipe.vae.dtype) / pipe.vae.config.scaling_factor, return_dict=False)[0]
    frames = pipe.video_processor.postprocess_video(v, output_type="np")[0]
    a = audio.to(dev).to(pipe.audio_vae.dtype) / pipe.audio_vae.config.scaling_factor
    mel = pipe.audio_vae.decode(a, return_dict=False)[0]
    wave = pipe.vocoder(mel.to(pipe.vocoder.dtype), return_dict=False)[0][:, 0].float().cpu().numpy()[0]
    return (np.clip(frames, 0.0, 1.0) * 255.0).round().astype(np.uint8), wave


def write_clip(path: str, frames, wave=None):
    """H.264 clip (rediverse.video_io.write_mp4); with `wave`, its soundtrack is added as AAC without touching the video."""
    if wave is None:
        return write_mp4(frames, path, C.FPS)
    silent, tmp = path + ".silent.mp4", path + ".tmp.mp4"
    write_mp4(frames, silent, C.FPS)
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-f", "f32le", "-ar", str(C.AUDIO_RATE), "-ac", "1",
                        "-i", "-", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", tmp],
                       input=np.asarray(wave, dtype="<f4").tobytes(), capture_output=True)
    assert p.returncode == 0, p.stderr.decode()[:400]
    os.replace(tmp, path)
    os.remove(silent)


# --------------------------------------------------------------------- files --

def save_atomic(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path: str, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(kw, f, indent=1, default=str)
    os.replace(tmp, path)
