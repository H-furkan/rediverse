"""Z-Image family: ZImagePipeline (diffusers 0.39), ZImageTransformer2DModel (S3-DiT, single stream).

Teacher  Tongyi-MAI/Z-Image        50 FlowMatchEuler steps (static shift 6), CFG 4 as the pipeline applies it
                                   (pred = pos + 4 (pos - neg), negative prompt ""), no CFG normalisation (model card)
Student  Tongyi-MAI/Z-Image-Turbo  9 scheduler steps (static shift 3), guidance 0 (model card); Decoupled-DMD + DMDR
The teacher is the released SFT sibling, not the pre-RL checkpoint Turbo was distilled from (the Krea Raw confound).
Both share the Qwen3 text encoder (hidden_states[-2], valid tokens only, variable length) and the VAE.

Blocks   the 30 main `layers` on the unified [image; caption] sequence (image rows FIRST: 4096 rows at 1024^2, a
         multiple of SEQ_MULTI_OF = 32, so no image padding), dim 3840. The two noise / context refiners before them
         are not probed. Probed tensor: image rows [4096, 3840].
Latents  [16, 128, 128] float32 (the pipeline keeps latents and the Euler update in fp32; the DiT runs in bf16).
         The DiT output is negated before the Euler step (noise_pred = -out), as the pipeline does.
"""
from __future__ import annotations

import gc
import os

import numpy as np
import torch

DTYPE = torch.float32 if os.environ.get("IMGPORT_FP32") == "1" else torch.bfloat16   # fp32: parity check only

VARIANTS = {
    "zimageturbo": dict(
        teacher=("Tongyi-MAI/Z-Image", "04cc4abb7c5069926f75c9bfde9ef43d49423021"),
        student=("Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6"),
        steps=dict(teacher=50, student=9), guidance=dict(teacher=4.0, student=0.0), anchor=26,
        tau=10),   # student sigma1 0.9600 (9 forwards, as diffusers runs num_inference_steps=9), teacher forward 10 lands 0.9600
                   # l = 26 from the step-1 probe (the released adapter: train/b26_mse)
}


def _snapshot(repo: str, rev: str) -> str:
    from imgport.core import snapshot_dir
    return snapshot_dir(repo, rev)


class ZImage:
    res = 1024
    lat_hw = 128
    n_img = 64 * 64
    d_model = 3840
    n_blocks = 30
    latent_shape = (16, 128, 128)
    dtype = torch.float32           # latents and Euler updates
    act_dtype = DTYPE               # DiT activations, probe staging, bank targets
    max_seq_len = 512

    def __init__(self, name: str):
        v = VARIANTS[name]
        self.name, self.v = name, v
        self.text_key = "zimage-te"
        self.steps, self.guidance = dict(v["steps"]), dict(v["guidance"])
        self.anchor_block = int(os.environ.get("IMGPORT_ANCHOR", v["anchor"] if v["anchor"] is not None else -1))
        self.tau = int(os.environ.get("IMGPORT_TAU", v["tau"] if v["tau"] is not None else -1))
        self.repos = dict(teacher=v["teacher"], student=v["student"])
        self._sched = {}

    def snapshot(self, role: str) -> str:
        return _snapshot(*self.repos[role])

    # ------------------------------------------------------------ text --
    def load_text(self, device):
        from diffusers import ZImagePipeline
        return ZImagePipeline.from_pretrained(self.snapshot("student"), transformer=None, vae=None,
                                              torch_dtype=DTYPE).to(device)

    @torch.no_grad()
    def encode(self, pipe, prompts):
        out = []
        for p in prompts:
            emb = pipe._encode_prompt(prompt=[p], device=pipe._execution_device, max_sequence_length=self.max_seq_len)
            out.append(dict(cap=emb[0].to(DTYPE).cpu()))
        return out

    # ------------------------------------------------------------ model --
    def load_transformer(self, role: str, device):
        from diffusers import ZImageTransformer2DModel
        m = ZImageTransformer2DModel.from_pretrained(self.snapshot(role), subfolder="transformer", torch_dtype=DTYPE)
        assert len(m.layers) == self.n_blocks, len(m.layers)
        m.requires_grad_(False).eval()
        return m.to(device)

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
            from diffusers import FlowMatchEulerDiscreteScheduler
            from diffusers.pipelines.z_image.pipeline_z_image import calculate_shift
            sch = FlowMatchEulerDiscreteScheduler.from_pretrained(self.snapshot(role), subfolder="scheduler")
            n = self.steps[role]
            mu = calculate_shift(self.n_img, sch.config.get("base_image_seq_len", 256),
                                 sch.config.get("max_image_seq_len", 4096), sch.config.get("base_shift", 0.5),
                                 sch.config.get("max_shift", 1.15))
            sch.set_timesteps(sigmas=torch.linspace(1.0, 1 / n, n).tolist(), mu=mu)
            self._sched[role] = dict(shift=float(sch.config.shift), timesteps=[float(t) for t in sch.timesteps],
                                     sigmas=[float(s) for s in sch.sigmas])
        return self._sched[role]

    def _t(self, j: int, role: str, b: int, device):
        """(1000 - t) / 1000 in fp32, broadcast, as ZImagePipeline computes the DiT's timestep."""
        t = torch.tensor(self.schedule(role)["timesteps"][j], dtype=torch.float32, device=device).expand(b)
        return (1000 - t) / 1000

    @staticmethod
    def _caps(ctx, b: int, device):
        c = ctx["cap"].to(device, DTYPE)
        return [c] * b

    def forward(self, model, x, ctx, j: int, role: str):
        b = x.shape[0]
        xin = list(x.to(DTYPE).unsqueeze(2).unbind(0))
        out = model(xin, self._t(j, role, b, x.device), self._caps(ctx, b, x.device), return_dict=False)[0]
        return -torch.stack([o.float() for o in out], 0).squeeze(2)

    @staticmethod
    def cfg(v_c, v_u, g: float):
        return v_c + g * (v_c - v_u)            # ZImagePipeline: pos + g (pos - neg), in fp32

    def euler(self, x, v, j: int, role: str):
        sg = self.schedule(role)["sigmas"]
        return x.float() + (sg[j + 1] - sg[j]) * v.float()

    def forward_to_blocks(self, model, x, ctx, j: int, role: str, blocks, checkpoint: bool = False) -> dict:
        """Image rows of the requested main layers, run only up to max(blocks). Mirrors
        ZImageTransformer2DModel.forward (diffusers 0.39, basic mode: no SigLIP, no omni, no controlnet)."""
        from torch.utils.checkpoint import checkpoint as ckpt
        blocks = sorted(set(int(b) for b in blocks))
        b = x.shape[0]
        dev = x.device
        xin = list(x.to(DTYPE).unsqueeze(2).unbind(0))
        caps = self._caps(ctx, b, dev)
        t = self._t(j, role, b, dev)
        adaln = model.t_embedder(t * model.t_scale).type_as(xin[0])
        xs, cs, _size, x_pos, c_pos, x_pad, c_pad = model.patchify_and_embed(xin, caps, 2, 1)
        x_seqlens = [len(v) for v in xs]
        h = model.all_x_embedder["2-1"](torch.cat(xs, dim=0))
        h, x_freqs, x_mask, _, x_noise = model._prepare_sequence(list(h.split(x_seqlens, dim=0)), x_pos, x_pad,
                                                                  model.x_pad_token, None, dev)
        use_ck = checkpoint and torch.is_grad_enabled()
        for layer in model.noise_refiner:
            h = ckpt(layer, h, x_mask, x_freqs, adaln, x_noise, None, None, use_reentrant=False) if use_ck else \
                layer(h, x_mask, x_freqs, adaln, x_noise, None, None)
        c_seqlens = [len(v) for v in cs]
        c = model.cap_embedder(torch.cat(cs, dim=0))
        c, c_freqs, c_mask, _, _ = model._prepare_sequence(list(c.split(c_seqlens, dim=0)), c_pos, c_pad,
                                                           model.cap_pad_token, None, dev)
        for layer in model.context_refiner:
            c = ckpt(layer, c, c_mask, c_freqs, use_reentrant=False) if use_ck else layer(c, c_mask, c_freqs)
        u, u_freqs, u_mask, u_noise = model._build_unified_sequence(h, x_freqs, x_seqlens, None, c, c_freqs, c_seqlens,
                                                                     None, None, None, None, None, False, dev)
        out = {}
        for i, layer in enumerate(model.layers):
            if i > blocks[-1]:
                break
            u = ckpt(layer, u, u_mask, u_freqs, adaln, u_noise, None, None, use_reentrant=False) if use_ck else \
                layer(u, u_mask, u_freqs, adaln, u_noise, None, None)
            if i in blocks:
                out[i] = u[:, :self.n_img]
        return out

    # ------------------------------------------------------------ VAE --
    def load_vae(self, device):
        from diffusers import AutoencoderKL
        return AutoencoderKL.from_pretrained(self.snapshot("student"), subfolder="vae", torch_dtype=DTYPE).to(device).eval()

    def to_pipeline_latents(self, vae, x):
        return x                                  # ZImagePipeline(output_type="latent") returns the raw fp32 latents

    vae_latents = from_pipeline_latents = to_pipeline_latents

    @torch.no_grad()
    def decode(self, vae, x):
        from PIL import Image
        out = []
        for k in range(x.shape[0]):
            lat = x[k:k + 1].to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor
            img = vae.decode(lat, return_dict=False)[0]
            arr = (img[0].float() / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            out.append(Image.fromarray((arr * 255).round().astype("uint8")))
        return out

    # ------------------------------------------------------------ LoRA --
    def lora_targets(self, model, last_block: int) -> list[str]:
        from imgport.core import linear_targets
        return linear_targets(model, [f"layers.{b}." for b in range(last_block + 1)])

    # ------------------------------------------------------------ parity --
    def _pipe_kwargs(self, role, ctx, uctx, latents, device):
        b = latents.shape[0]
        kw = dict(prompt_embeds=[ctx["cap"].to(device, DTYPE)] * b, latents=latents.to(device, torch.float32),
                  height=self.res, width=self.res, num_inference_steps=self.steps[role],
                  guidance_scale=self.guidance[role], cfg_normalization=False)
        if self.guidance[role] > 0:
            kw["negative_prompt_embeds"] = [uctx["cap"].to(device, DTYPE)] * b
        return kw

    def _pipe(self, role, device):
        from diffusers import ZImagePipeline
        p = ZImagePipeline.from_pretrained(self.snapshot(role), text_encoder=None, tokenizer=None,
                                           torch_dtype=DTYPE).to(device)
        p.set_progress_bar_config(disable=True)
        return p

    @torch.no_grad()
    def pipeline_trace(self, role: str, ctx, uctx, latents, device, k: int):
        """(first conditional DiT output as -noise, fp32 latents after steps 1..k) of ZImagePipeline (CFG batches
        [pos; neg], so the conditional rows are the first B)."""
        from imgport.core import trace_pipeline
        pipe = self._pipe(role, device)
        b = latents.shape[0]
        v_of = lambda o: -torch.stack([t.float() for t in o[0][:b]], 0).squeeze(2)
        out = trace_pipeline(pipe, pipe.transformer, k, v_of, lambda x, i: x,
                             **self._pipe_kwargs(role, ctx, uctx, latents, device))
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def pipeline_reference(self, role: str, ctx, uctx, latents, device):
        pipe = self._pipe(role, device)
        out = pipe(output_type="latent", **self._pipe_kwargs(role, ctx, uctx, latents, device)).images
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        return out
