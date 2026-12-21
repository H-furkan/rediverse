"""FLUX.2 [klein] family: Flux2KleinPipeline (diffusers 0.39), Flux2Transformer2DModel.

Teacher  black-forest-labs/FLUX.2-klein-base-4B  50 FlowMatchEuler steps, CFG 4.0 (model card), negative prompt ""
Student  black-forest-labs/FLUX.2-klein-4B       4 steps, guidance 1 (= no CFG; step-wise distilled), model card
Both share the Qwen3 text encoder (taps 9/18/27, 512 padded tokens, no text mask in the DiT), the VAE and the
scheduler config; mu = compute_empirical_mu(image_seq_len, num_steps) differs between 50 and 4 steps.

Blocks   5 double-stream blocks (image / text streams separate; output (text, image)) then 20 single-stream blocks
         (joint [text; image] rows; image rows last). Global block b < 5 is transformer_blocks[b], b >= 5 is
         single_transformer_blocks[b - 5]. Probed tensor: image rows [4096, 3072] at 1024^2.
Latents  packed [4096, 128] (32 VAE channels x 2 x 2 patch, 64 x 64 grid), as the pipeline feeds the transformer.

flux2klein9b  FLUX.2-klein-9B (4 steps, no CFG) vs FLUX.2-klein-base-9B (50 steps, CFG 4): 8 double + 24 single blocks,
              d 4096, Qwen3-8B text encoder (identical blobs in both repos; only the distilled repo's copy is downloaded,
              and load_text / load_vae / the scheduler config read the student snapshot as for 4B).
"""
from __future__ import annotations

import gc
import os

import numpy as np
import torch

DTYPE = torch.float32 if os.environ.get("IMGPORT_FP32") == "1" else torch.bfloat16   # fp32: parity check only

VARIANTS = {
    # name: teacher (repo, rev), student (repo, rev), steps, guidance, anchor, tau
    "flux2klein4b": dict(
        teacher=("black-forest-labs/FLUX.2-klein-base-4B", "a3b4f4849157f664bdbc776fd7453c2783562f4d"),
        student=("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294"),
        steps=dict(teacher=50, student=4), guidance=dict(teacher=4.0, student=0.0),
        anchor=23, tau=10, n_double=5, n_single=20, d_model=3072),
        # l = 23 (single block 18): probe N=200, 20 prompts: PR s/t 0.48, TV 1.51, Conc 3.41, the largest Conc step
        # (2.11 at 22 -> 3.41 at 23) where TV first reaches the teacher's; tau 10: student sigma1 0.9674, teacher
        # forward 10 lands 0.9680
    "flux2klein9b": dict(                                                   # gated (FLUX non-commercial licence)
        teacher=("black-forest-labs/FLUX.2-klein-base-9B", "8e4154e4c94c6eb08644d0761d404e1c28d325c2"),
        student=("black-forest-labs/FLUX.2-klein-9B", "1498bcb8aaebb230bae82c34b02ecc4087beebac"),
        steps=dict(teacher=50, student=4), guidance=dict(teacher=4.0, student=0.0),    # model cards
        anchor=28, tau=10, n_double=8, n_single=24, d_model=4096),       # Qwen3-8B text encoder (taps 9/18/27)
        # l = 28 (single block 20) from the step-1 probe (the released adapter: train/b28_mse); tau 10: same 4-step
        # student grid as klein-4B
}


def _snapshot(repo: str, rev: str) -> str:
    """Local snapshot of a pinned revision (core.HF_CACHES)."""
    from imgport.core import snapshot_dir
    return snapshot_dir(repo, rev)


class Flux2Klein:
    res = 1024
    grid = 64
    n_img = 64 * 64
    in_channels = 128
    latent_shape = (4096, 128)
    dtype = DTYPE                   # latents
    act_dtype = DTYPE               # DiT activations, probe staging, bank targets
    max_seq_len = 512
    te_layers = (9, 18, 27)

    def __init__(self, name: str):
        v = VARIANTS[name]
        self.name, self.v = name, v
        self.text_key = v.get("text_key", name + "-te")
        self.n_double, self.n_single = v["n_double"], v["n_single"]
        self.n_blocks = self.n_double + self.n_single
        self.d_model = v["d_model"]
        self.steps, self.guidance = dict(v["steps"]), dict(v["guidance"])
        self.anchor_block = int(os.environ.get("IMGPORT_ANCHOR", v["anchor"] if v["anchor"] is not None else -1))
        self.tau = int(os.environ.get("IMGPORT_TAU", v["tau"] if v["tau"] is not None else -1))
        self.repos = dict(teacher=v["teacher"], student=v["student"])
        self._sched = {}
        self._ids = {}

    # ------------------------------------------------------------ loading --
    def snapshot(self, role: str) -> str:
        return _snapshot(*self.repos[role])

    def load_text(self, device):
        from diffusers import Flux2KleinPipeline
        return Flux2KleinPipeline.from_pretrained(self.snapshot("student"), transformer=None, vae=None,
                                                  torch_dtype=DTYPE).to(device)

    @torch.no_grad()
    def encode(self, pipe, prompts):
        out = []
        for p in prompts:
            pe, _ids = pipe.encode_prompt(prompt=p, device=pipe._execution_device,
                                          max_sequence_length=self.max_seq_len, text_encoder_out_layers=self.te_layers)
            out.append(dict(pe=pe.to(DTYPE).cpu()))
        return out

    def load_transformer(self, role: str, device):
        from diffusers import Flux2Transformer2DModel
        m = Flux2Transformer2DModel.from_pretrained(self.snapshot(role), subfolder="transformer", torch_dtype=DTYPE)
        assert len(m.transformer_blocks) == self.n_double and len(m.single_transformer_blocks) == self.n_single
        m.requires_grad_(False).eval()
        return m.to(device)

    def block_modules(self, model):
        return list(model.transformer_blocks) + list(model.single_transformer_blocks)

    def block_name(self, b: int) -> str:
        return f"transformer_blocks.{b}" if b < self.n_double else f"single_transformer_blocks.{b - self.n_double}"

    def extract(self, out):
        """Image rows of a block output: double blocks return (text, image); single blocks [text; image]."""
        if isinstance(out, tuple):
            return out[1]
        return out[:, -self.n_img:]

    def inject(self, out, delta):
        if isinstance(out, tuple):
            return (out[0], out[1] + delta.to(out[1].dtype))
        o = out.clone()
        o[:, -self.n_img:] += delta.to(o.dtype)
        return o

    # ------------------------------------------------------------ geometry --
    def ids(self, device, text_len: int):
        key = (str(device), text_len)
        if key not in self._ids:
            from diffusers import Flux2KleinPipeline as P
            img = P._prepare_latent_ids(torch.zeros(1, self.in_channels, self.grid, self.grid))[0].to(device)
            txt = P._prepare_text_ids(torch.zeros(1, text_len, 1))[0].to(device)
            self._ids[key] = (img, txt)
        return self._ids[key]

    # ------------------------------------------------------------ schedules --
    def schedule(self, role: str) -> dict:
        if role not in self._sched:
            from diffusers import FlowMatchEulerDiscreteScheduler
            from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
            sch = FlowMatchEulerDiscreteScheduler.from_pretrained(self.snapshot("student"), subfolder="scheduler")
            n = self.steps[role]
            mu = compute_empirical_mu(image_seq_len=self.n_img, num_steps=n)
            sch.set_timesteps(sigmas=np.linspace(1.0, 1 / n, n), mu=mu)
            self._sched[role] = dict(mu=mu, timesteps=[float(t) for t in sch.timesteps],
                                     sigmas=[float(s) for s in sch.sigmas])
        return self._sched[role]

    def _t(self, j: int, role: str, b: int, device):
        """The pipeline's timestep argument: t (bf16, broadcast) / 1000, in bf16 as Flux2KleinPipeline computes it."""
        t = torch.tensor(self.schedule(role)["timesteps"][j], device=device)
        return t.expand(b).to(DTYPE) / 1000

    def _x_in(self, x, j: int, role: str):
        """The DiT input of step j (the latents in the DiT dtype)."""
        return x.to(DTYPE)

    def forward(self, model, x, ctx, j: int, role: str):
        x = self._x_in(x, j, role)
        b = x.shape[0]
        pe = ctx["pe"].to(x.device, DTYPE)
        if pe.shape[0] == 1 and b > 1:
            pe = pe.expand(b, -1, -1)
        img_ids, txt_ids = self.ids(x.device, pe.shape[1])
        return model(hidden_states=x.to(DTYPE), timestep=self._t(j, role, b, x.device), guidance=None,
                     encoder_hidden_states=pe, txt_ids=txt_ids, img_ids=img_ids, return_dict=False)[0]

    @staticmethod
    def cfg(v_c, v_u, g: float):
        return v_u + g * (v_c - v_u)

    def euler(self, x, v, j: int, role: str):
        """FlowMatchEulerDiscreteScheduler.step: fp32 sample + (dt * bf16 output), cast back to the output dtype."""
        sg = self.schedule(role)["sigmas"]
        return (x.float() + (sg[j + 1] - sg[j]) * v).to(v.dtype)

    def forward_to_blocks(self, model, x, ctx, j: int, role: str, blocks, checkpoint: bool = False) -> dict:
        """Image rows of the requested blocks, the transformer run only up to max(blocks).
        Mirrors Flux2Transformer2DModel.forward (diffusers 0.39, no KV cache, no reference images)."""
        from torch.utils.checkpoint import checkpoint as ckpt
        blocks = sorted(set(int(b) for b in blocks))
        b = x.shape[0]
        pe = ctx["pe"].to(x.device, DTYPE)
        if pe.shape[0] == 1 and b > 1:
            pe = pe.expand(b, -1, -1)
        img_ids, txt_ids = self.ids(x.device, pe.shape[1])
        hs = self._x_in(x, j, role)
        t = self._t(j, role, b, x.device).to(hs.dtype) * 1000
        temb = model.time_guidance_embed(t, None)
        mod_img = model.double_stream_modulation_img(temb)
        mod_txt = model.double_stream_modulation_txt(temb)
        mod_single = model.single_stream_modulation(temb)
        hs = model.x_embedder(hs)
        ehs = model.context_embedder(pe)
        ir, tr = model.pos_embed(img_ids), model.pos_embed(txt_ids)
        rot = (torch.cat([tr[0], ir[0]], dim=0), torch.cat([tr[1], ir[1]], dim=0))
        out = {}
        use_ck = checkpoint and torch.is_grad_enabled()
        for i, blk in enumerate(model.transformer_blocks):
            if i > blocks[-1]:
                return out
            if use_ck:
                ehs, hs = ckpt(blk, hs, ehs, mod_img, mod_txt, rot, None, use_reentrant=False)
            else:
                ehs, hs = blk(hidden_states=hs, encoder_hidden_states=ehs, temb_mod_img=mod_img,
                              temb_mod_txt=mod_txt, image_rotary_emb=rot, joint_attention_kwargs=None)
            if i in blocks:
                out[i] = hs
        h = torch.cat([ehs, hs], dim=1)
        for k, blk in enumerate(model.single_transformer_blocks):
            i = self.n_double + k
            if i > blocks[-1]:
                break
            if use_ck:
                h = ckpt(blk, h, None, mod_single, rot, None, use_reentrant=False)
            else:
                h = blk(hidden_states=h, encoder_hidden_states=None, temb_mod=mod_single, image_rotary_emb=rot,
                        joint_attention_kwargs=None)
            if i in blocks:
                out[i] = h[:, -self.n_img:]
        return out

    # ------------------------------------------------------------ VAE --
    def load_vae(self, device):
        from diffusers import AutoencoderKLFlux2
        return AutoencoderKLFlux2.from_pretrained(self.snapshot("student"), subfolder="vae",
                                                  torch_dtype=DTYPE).to(device).eval()

    def vae_latents(self, vae, x):
        """Packed latents [B, 4096, 128] -> de-normalised, unpatchified VAE latents [B, 32, 128, 128] (pipeline)."""
        from diffusers import Flux2KleinPipeline as P
        b = x.shape[0]
        lat = x.permute(0, 2, 1).reshape(b, self.in_channels, self.grid, self.grid)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat.device, lat.dtype)
        return P._unpatchify_latents(lat * std + mean)

    to_pipeline_latents = vae_latents          # name used by imgport.generate.check

    def from_pipeline_latents(self, vae, lat):
        """Inverse of vae_latents: pipeline latents [B, 32, 128, 128] -> packed [B, 4096, 128]."""
        from diffusers import Flux2KleinPipeline as P
        lat = P._patchify_latents(lat.to(DTYPE))
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat.device, lat.dtype)
        lat = (lat - mean) / std
        return lat.reshape(lat.shape[0], self.in_channels, self.n_img).permute(0, 2, 1)

    @torch.no_grad()
    def decode(self, vae, x):
        from PIL import Image
        lat = self.vae_latents(vae, x)
        out = []
        for k in range(lat.shape[0]):
            img = vae.decode(lat[k:k + 1].to(vae.dtype), return_dict=False)[0]
            arr = (img[0].float() / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            out.append(Image.fromarray((arr * 255).round().astype("uint8")))
        return out

    # ------------------------------------------------------------ LoRA --
    def lora_targets(self, model, last_block: int) -> list[str]:
        from imgport.core import linear_targets
        return linear_targets(model, [self.block_name(b) + "." for b in range(last_block + 1)])

    # ------------------------------------------------------------ check --
    # ------------------------------------------------------------ parity --
    def _pipe_kwargs(self, role, ctx, uctx, latents, device):
        """Flux2KleinPipeline inputs from OUR text contexts (no text encoder in the pipeline) and packed latents."""
        b = latents.shape[0]
        lat = self._x_in(latents.to(device), 0, role).permute(0, 2, 1).reshape(b, self.in_channels, self.grid, self.grid)
        g = self.guidance[role]
        kw = dict(prompt_embeds=ctx["pe"].to(device, DTYPE).expand(b, -1, -1), latents=lat, height=self.res,
                  width=self.res, num_inference_steps=self.steps[role], guidance_scale=g if g > 0 else 1.0)
        if g > 0:
            kw["negative_prompt_embeds"] = uctx["pe"].to(device, DTYPE).expand(b, -1, -1)
        return kw

    def _pipe(self, role, device):
        """The reference pipeline (no text encoder: the contexts are ours)."""
        from diffusers import Flux2KleinPipeline
        p = Flux2KleinPipeline.from_pretrained(self.snapshot(role), text_encoder=None, tokenizer=None,
                                               torch_dtype=DTYPE).to(device)
        p.set_progress_bar_config(disable=True)
        return p

    @torch.no_grad()
    def pipeline_trace(self, role: str, ctx, uctx, latents, device, k: int):
        """(first conditional transformer output, packed latents after steps 1..k) of Flux2KleinPipeline."""
        from imgport.core import trace_pipeline
        pipe = self._pipe(role, device)
        out = trace_pipeline(pipe, pipe.transformer, k, lambda o: o[0][:, :self.n_img].float(), lambda x, i: x,
                             **self._pipe_kwargs(role, ctx, uctx, latents, device))
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def pipeline_reference(self, role: str, ctx, uctx, latents, device):
        """Final latents of Flux2KleinPipeline (de-normalised, unpatchified [B, 32, 128, 128])."""
        pipe = self._pipe(role, device)
        out = pipe(output_type="latent", **self._pipe_kwargs(role, ctx, uctx, latents, device)).images
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        return out
