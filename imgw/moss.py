"""MOSS-Image family: OpenMOSS `pipeline_moss_image.py` (MOSSImageTransformer / MOSSImageScheduler / MOSSImagePipeline,
the repos' trust_remote_code file, imported from the pinned snapshot), Qwen3.5-9B text encoder, FLUX.2 VAE.

Teachers  OpenMOSS-Team/MOSS-Image-SFT and -Base (release defaults): 50 steps of MOSSImageScheduler (shift 5, sigmas
          snapped to the training grid), CFG 3 as uncond + 3 (cond - uncond) in fp32, negative prompt "", and the
          NEGATIVE branch skips main block 22 (uncond_skip_layers=(22,), the pipeline default).
Students  the base's bf16 transformer + a kohya LoRA (rank 128 on every block's proj.{q,k,v,o,ffn_up_gate,ffn_down})
          applied UNMERGED in fp32, y = W x + strength (alpha / rank) up(down(x.float())) cast to the output dtype
          (akhaliq's apply_lora.py arithmetic; a bf16 merge rounds away small distillation deltas), and
          the release scheduler at the student's step count, CFG 1 (the pipeline runs CFG only for g != 1):
  mosssft8     lodestones/MOSS-Image-SFT-8-steps-dmd lora_latest.safetensors at strength 0.7 (its README's
               recommendation for this file), 8 steps of the release scheduler (the README's data-space sampler section
               is marked deprecated); the card's demo Space keeps the LoRA in bf16 under autocast, we run it in
               fp32. ReDiverse site: l = 40 (step-1 probe), tau = 7 (the sigma rule).
Latents   [128, 64, 64] fp32 (2x2-patchified FLUX.2 latents, BatchNorm-normalised); the DiT runs per sample
          (each at its true text length), so every arm renders at batch 1.
Blocks    the 42 main `layers` on [image; text] (image rows first, 4096 at 1024^2), dim 3072. The 2 text-refiner
          blocks are not probed.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import os
import sys

import torch

DTYPE = torch.float32 if os.environ.get("IMGPORT_FP32") == "1" else torch.bfloat16   # DiT; fp32: parity only
TE_DTYPE = torch.bfloat16                                                             # text encoder (both modes)

SFT = ("OpenMOSS-Team/MOSS-Image-SFT", "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9")
AKH = ("akhaliq/MOSS-Image-SFT-4-steps", "2ded95c37a029360245926fe72e475e30039bbfb")   # apply_lora.py: --check only
LOD = ("lodestones/MOSS-Image-SFT-8-steps-dmd", "f95df83b5e90ae91ea412434b3f9b7f1c8c6314f")
LORA_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
UNCOND_SKIP = (22,)

VARIANTS = {   # tau: the sigma rule's teacher forward (asserted; IMGPORT_TAU overrides), the default of --k
    "mosssft8": dict(base=SFT, lora=(LOD, "lora_latest.safetensors"), strength=0.7, steps=8, anchor=40, tau=7),
}

_MODS = {}


def _exec_no_bytecode(spec, mod):
    """spec.loader.exec_module without writing __pycache__ next to the file (a model snapshot in the HF cache)."""
    dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = dont_write


def moss_module(repo=SFT):
    """The release pipeline_moss_image.py of the pinned snapshot, imported as a module (what trust_remote_code runs;
    no __pycache__ is written into the snapshot)."""
    from imgw.core import snapshot_dir
    path = os.path.join(snapshot_dir(*repo), "pipeline_moss_image.py")
    if path not in _MODS:
        name = "moss_release_" + hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        _exec_no_bytecode(spec, mod)
        _MODS[path] = mod
    return _MODS[path]


def peft_moss_class():
    """MOSSImageTransformer + diffusers' PeftAdapterMixin (add_adapter / enable_adapters / disable_adapters for the
    ReDiverse-FT adapter); the release class lacks the mixin. Forward and weights are the release class's."""
    from diffusers.loaders import PeftAdapterMixin
    M = moss_module()
    if not hasattr(M, "MOSSImageTransformerPeft"):
        M.MOSSImageTransformerPeft = type("MOSSImageTransformerPeft", (M.MOSSImageTransformer, PeftAdapterMixin), {})
    return M.MOSSImageTransformerPeft


def lora_file(v) -> str:
    from imgw.core import snapshot_dir
    (repo, fname) = v["lora"]
    return os.path.join(snapshot_dir(*repo), fname)


@torch.no_grad()
def attach_student_lora(model, path: str, strength: float, device) -> dict:
    """fp32 LoRA as forward hooks on the 42 x 6 target Linears (module names unchanged, so ReDiverse-FT can stack on
    top): out + (up(down(x.float())) * (alpha / rank * strength)).to(out.dtype), as akhaliq's LoRALinear."""
    from safetensors.torch import load_file
    sd = load_file(path)
    n, tot, ranks, alphas = 0, 0.0, set(), set()
    used = set()
    for i, layer in enumerate(model.layers):
        for name in LORA_TARGETS:
            key = f"diffusion_model.layers.{i}.proj.{name}"
            down = sd[f"{key}.lora_down.weight"].to(device, torch.float32)
            up = sd[f"{key}.lora_up.weight"].to(device, torch.float32)
            alpha = float(sd[f"{key}.alpha"])
            used |= {f"{key}.lora_down.weight", f"{key}.lora_up.weight", f"{key}.alpha"}
            lin = layer.proj[name]
            assert tuple(lin.weight.shape) == (up.shape[0], down.shape[1]), (key, lin.weight.shape)
            scale = alpha / down.shape[0] * strength
            nz = float(up.abs().sum()) * float(down.abs().sum())
            assert nz > 0, f"zero LoRA factor at {key}"

            def hook(_m, inp, out, _d=down, _u=up, _s=scale):
                delta = torch.nn.functional.linear(torch.nn.functional.linear(inp[0].to(torch.float32), _d), _u)
                return out + (delta * _s).to(out.dtype)
            lin.register_forward_hook(hook)
            n += 1
            tot += float((up @ down).norm()) * scale
            ranks.add(down.shape[0])
            alphas.add(alpha)
    assert used == set(sd), f"unconsumed LoRA tensors: {sorted(set(sd) - used)[:4]}"
    return dict(path=path, strength=strength, n_modules=n, n_tensors=len(sd), ranks=sorted(ranks),
                alphas=sorted(alphas), sum_delta_norm=tot)


class Moss:
    res = 1024
    n_img = 64 * 64
    d_model = 3072
    n_blocks = 42
    latent_shape = (128, 64, 64)
    dtype = torch.float32          # latents and Euler updates (the pipeline's)
    act_dtype = DTYPE

    def __init__(self, name: str):
        v = VARIANTS[name]
        self.name, self.v = name, v
        self.text_key = "moss-te"   # SFT and Base share the text encoder / tokenizer files (LFS sha256)
        self.steps = dict(teacher=50, student=v["steps"])
        self.guidance = dict(teacher=3.0, student=0.0)
        self.anchor_block = int(os.environ.get("IMGPORT_ANCHOR", v.get("anchor", -1)))
        self.tau = int(os.environ.get("IMGPORT_TAU", v["tau"] if v["tau"] is not None else -1))
        self.repos = dict(teacher=v["base"], student=v["base"])
        self._sched, self._sg = {}, {}
        self.lora_info = None

    def snapshot(self, role: str) -> str:
        from imgw.core import snapshot_dir
        return snapshot_dir(*self.repos[role])

    def meta(self) -> dict:
        (repo, fname) = self.v["lora"]
        return dict(lora=dict(repo=list(repo), file=fname, strength=self.v["strength"], unmerged_fp32=True),
                    uncond_skip_layers=list(UNCOND_SKIP), negative_prompt="", batch1=True)

    # ------------------------------------------------------------ text --
    def load_text(self, device):
        from transformers import AutoModel, AutoTokenizer
        d = os.path.join(self.snapshot("teacher"))
        tok = AutoTokenizer.from_pretrained(os.path.join(d, "tokenizer"))
        te = AutoModel.from_pretrained(os.path.join(d, "text_encoder"), dtype=TE_DTYPE).eval().to(device)
        return tok, te

    @torch.no_grad()
    def encode(self, h, prompts):
        """MOSSImagePipeline.encode_prompt: chat template (enable_thinking=True), last_hidden_state, valid tokens.
        The empty prompt is the pipeline's negative prompt: its context carries the negative branch's skip layers."""
        tok, te = h
        out = []
        for p in prompts:
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True)
            inputs = tok(text, return_tensors="pt", truncation=True, max_length=4096).to(te.device)
            hs = te(**inputs, use_cache=False, return_dict=True).last_hidden_state[0]
            out.append(dict(text=hs.cpu(), skip=list(UNCOND_SKIP) if p == "" else []))
        return out

    # ------------------------------------------------------------ model --
    def load_transformer(self, role: str, device):
        M = moss_module()
        m = M.MOSSImageTransformer.from_pretrained(os.path.join(self.snapshot(role), "transformer"), torch_dtype=DTYPE)
        m.__class__ = peft_moss_class()          # same object, weights and forward; adds the peft adapter API
        assert len(m.layers) == self.n_blocks, len(m.layers)
        m.requires_grad_(False).eval()
        m = m.to(device)
        if role == "student":
            self.lora_info = attach_student_lora(m, lora_file(self.v), self.v["strength"], device)
            print(f"[{self.name}] student LoRA (fp32, unmerged): {self.lora_info}", flush=True)
        return m

    def block_modules(self, model):
        return list(model.layers)

    def extract(self, out):
        return out[:, :self.n_img]

    def inject(self, out, delta):
        o = out.clone()
        o[:, :self.n_img] += delta.to(o.dtype)
        return o

    # ------------------------------------------------------------ schedules --
    def schedule(self, role: str) -> dict:
        if role not in self._sched:
            sch = moss_module().MOSSImageScheduler.from_pretrained(self.snapshot(role), subfolder="scheduler")
            sch.set_timesteps(self.steps[role])
            self._sched[role] = dict(shift=float(sch.config.shift), timesteps=[float(t) for t in sch.timesteps],
                                     sigmas=[float(s) for s in sch.sigmas])
            assert len(self._sched[role]["timesteps"]) == self.steps[role], (role, self._sched[role])
        return self._sched[role]

    def _sigmas(self, role):
        if role not in self._sg:
            self._sg[role] = torch.tensor(self.schedule(role)["sigmas"], dtype=torch.float32)
        return self._sg[role]

    @staticmethod
    def _text(ctx, b, device):
        t = ctx["text"].to(device)
        return t.unsqueeze(0).expand(b, -1, -1), torch.ones((b, t.shape[0]), dtype=torch.bool, device=device)

    def forward(self, model, x, ctx, j: int, role: str):
        b = x.shape[0]
        e, m = self._text(ctx, b, x.device)
        t = torch.tensor(self.schedule(role)["timesteps"][j], dtype=torch.float32, device=x.device)
        skip = ctx.get("skip") or None
        return model(x.to(torch.float32), t, e, m, skip_layers=skip).sample.float()

    @staticmethod
    def cfg(v_c, v_u, g: float):
        return v_u + g * (v_c - v_u)            # MOSSImagePipeline, fp32

    def euler(self, x, v, j: int, role: str):
        sg = self._sigmas(role)
        dt = sg[j + 1] - sg[j]
        return (x.to(torch.float32) + dt * v.to(torch.float32)).to(torch.float32)

    def forward_to_blocks(self, model, x, ctx, j: int, role: str, blocks, checkpoint: bool = False) -> dict:
        """Image rows of the requested layers, up to max(blocks), per sample (as MOSSImageTransformer.forward)."""
        from torch.utils.checkpoint import checkpoint as ckpt
        blocks = sorted(set(int(b) for b in blocks))
        b, _, H, W = x.shape
        dev = x.device
        e, msk = self._text(ctx, b, dev)
        times = torch.tensor(self.schedule(role)["timesteps"][j], dtype=torch.float32, device=dev).reshape(-1).expand(b)
        half = model.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=dev, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).float()
        time = model.time_embedding(emb.to(model.time_embedding[0].weight.dtype)).float()
        mod = model.shared_block_modulation(time.to(model.shared_block_modulation.weight.dtype)).view(b, 6, -1)
        skip = set(ctx.get("skip") or [])
        use_ck = checkpoint and torch.is_grad_enabled()
        rows = {k: [] for k in blocks}
        for i in range(b):
            context = e[i:i + 1, msk[i].bool()]
            video = x[i:i + 1].to(torch.float32).flatten(2).transpose(1, 2)
            video = model.video_embedder(video.to(model.video_embedder.weight.dtype).contiguous())
            rope = model.rope(H, W, context.shape[1], dev).to(video.dtype)
            h = torch.cat((video, model.text_embedder(context, rope[:, H * W:])), 1)
            for li, layer in enumerate(model.layers):
                if li > blocks[-1]:
                    break
                if li not in skip:
                    h = ckpt(layer, h, rope, mod[i:i + 1], use_reentrant=False) if use_ck else layer(h, rope, mod[i:i + 1])
                if li in rows:
                    rows[li].append(h[:, :self.n_img])
        return {k: torch.cat(v, 0) for k, v in rows.items()}

    @torch.no_grad()
    def check_truncation(self, model, ctx, device, role="student", blocks=None) -> float:
        """imgport.core.check_truncation at batch 1 (the DiT loops over samples, so block hooks fire once per sample)."""
        from imgw.core import hooked_blocks
        blocks = blocks or [0, self.n_blocks // 2, self.n_blocks - 1]
        x = torch.randn(1, *self.latent_shape, generator=torch.Generator("cpu").manual_seed(0)).to(device, self.dtype)
        ref = hooked_blocks(self, model, lambda: self.forward(model, x, ctx, 0, role), blocks)
        mine = self.forward_to_blocks(model, x, ctx, 0, role, blocks)
        return max(float((mine[b].float() - ref[b].float()).norm() / ref[b].float().norm()) for b in blocks)

    # ------------------------------------------------------------ VAE --
    def load_vae(self, device):
        from diffusers import AutoencoderKLFlux2
        return AutoencoderKLFlux2.from_pretrained(self.snapshot("teacher"), subfolder="vae",
                                                  torch_dtype=torch.float32).to(device).eval()

    def to_pipeline_latents(self, vae, x):
        return x

    from_pipeline_latents = to_pipeline_latents

    @torch.no_grad()
    def decode(self, vae, x):
        """MOSSImagePipeline's decode (BatchNorm de-normalisation, 2x2 unpatchify, VAE, clamp, postprocess)."""
        from PIL import Image
        out = []
        for k in range(x.shape[0]):
            z = x[k:k + 1].to(device=vae.device, dtype=vae.dtype)
            bn, eps = vae.bn, vae.config.batch_norm_eps
            z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
            b, c, h, w = z.shape
            z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
            img = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
            img = (img / 2 + 0.5).clamp(0, 1)
            arr = img[0].permute(1, 2, 0).float().cpu().numpy()
            out.append(Image.fromarray((arr * 255).round().astype("uint8")))
        return out

    # ------------------------------------------------------------ LoRA (ReDiverse-FT) --
    def lora_targets(self, model, last_block: int) -> list[str]:
        from imgw.core import linear_targets
        return linear_targets(model, [f"layers.{b}." for b in range(last_block + 1)])

    # ------------------------------------------------------------ parity --
    def _pipe(self, role, device):
        """Reference: the release MOSSImagePipeline; students get the LoRA through akhaliq's apply_lora.py
        (LoRALinear module replacement, fp32, unmerged), an implementation independent of our hooks."""
        M = moss_module()
        tr = M.MOSSImageTransformer.from_pretrained(os.path.join(self.snapshot(role), "transformer"),
                                                    torch_dtype=DTYPE).eval()
        if role == "student":
            from imgw.core import snapshot_dir
            path = os.path.join(snapshot_dir(*AKH), "apply_lora.py")
            spec = importlib.util.spec_from_file_location("akhaliq_apply_lora", path)
            al = importlib.util.module_from_spec(spec)
            _exec_no_bytecode(spec, al)
            (repo, fname) = self.v["lora"]
            al.apply_turbo_lora(tr, repo=repo[0], strength=self.v["strength"], filename=fname)
        sch = M.MOSSImageScheduler.from_pretrained(self.snapshot(role), subfolder="scheduler")
        p = M.MOSSImagePipeline(transformer=tr, scheduler=sch).to(device)
        p.set_progress_bar_config(disable=True)
        return p

    def _pipe_kwargs(self, role, ctx, uctx, latents, device):
        b = latents.shape[0]
        e, m = self._text(ctx, b, device)
        kw = dict(prompt_embeds=e, prompt_attention_mask=m, latents=latents.to(device, torch.float32),
                  height=self.res, width=self.res, num_inference_steps=self.steps[role],
                  guidance_scale=self.guidance[role] if self.guidance[role] else 1.0, output_type="latent")
        if self.guidance[role]:
            ue, um = self._text(uctx, b, device)
            kw.update(negative_prompt_embeds=ue, negative_prompt_attention_mask=um)
        return kw

    @torch.no_grad()
    def pipeline_trace(self, role: str, ctx, uctx, latents, device, k: int):
        """(first conditional DiT output, latents after steps 1..k): the release pipeline has no step callback, so
        scheduler.step is wrapped and the run stops after step k."""
        pipe = self._pipe(role, device)
        outs, states = [], []
        h = pipe.transformer.register_forward_hook(
            lambda _m, _i, o: outs.append(o.sample.float().clone()) if not outs else None)
        step0 = pipe.scheduler.step

        class Done(BaseException):          # stops the run after step k (not an error)
            pass

        def step(*a, **kw):
            r = step0(*a, **kw)
            states.append(r[0].detach().float().clone())
            if len(states) == k:
                raise Done
            return r
        pipe.scheduler.step = step
        try:
            pipe(**self._pipe_kwargs(role, ctx, uctx, latents, device))
        except Done:
            pass
        finally:
            h.remove()
        ps, mine = [float(s) for s in pipe.scheduler.sigmas], self.schedule(role)["sigmas"]
        assert ps == mine, (ps[:4], mine[:4])
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        return outs[0], states

    @torch.no_grad()
    def pipeline_reference(self, role: str, ctx, uctx, latents, device):
        pipe = self._pipe(role, device)
        out = pipe(**self._pipe_kwargs(role, ctx, uctx, latents, device)).images
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        return out
