#!/usr/bin/env python
"""FLUX.2-klein-4B ReDiverse: diverse samples from FLUX.2 [klein] 4B (diffusers).

  # the released setting: steering (needs black-forest-labs/FLUX.2-klein-base-4B for the prompt's directions: its
  # transformer is downloaded once, and estimating one prompt's directions takes about 47 s and 10 GiB of
  # GPU memory on one RTX PRO 6000 Blackwell)
  python generate_flux2_klein_4b.py --prompt "a photo of a dog" --seeds 0-7 --out out --compare

Writes out/rediverse/<seed>.png and, with --compare, seed-matched out/student/<seed>.png from FLUX.2-klein-4B alone,
plus out/rediverse/settings.json.

What it does (ReDiverse-TF, arXiv:2611.18550; no trained weights):
  for each prompt, the top-8 principal directions of FLUX.2-klein-base-4B's block-23 image activations
  (single_transformer_blocks.18) over 25 noises (conditional, at its 10th of 50 steps); every sample adds
  sum_k alpha_k s_k u_k to the block-23 image activations in the first sampling step, alpha_k ~ U[-band, band] (band 2).
The other three steps run FLUX.2-klein-4B unchanged. The loop below is Flux2KleinPipeline's (1024x1024, 4 steps, no
guidance, the same timestep and Euler arithmetic), written out so that the first step can be changed.

Seeds: sample <seed> starts from torch.randn((4096, 128)) on a CPU generator seeded prompt_index * 1000 + seed, gets
alpha from seed 7_000_000 + prompt_index * 1009 + seed, and the 25 direction noises use seeds prompt_index * 1000 +
100..124 (--prompt-index defaults to 0). In bf16 the result depends on which seeds share a batch (--batch, default 4:
seeds are taken in the given order, four at a time).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

STUDENT = ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294")
TEACHER = ("black-forest-labs/FLUX.2-klein-base-4B", "a3b4f4849157f664bdbc776fd7453c2783562f4d")
N_DOUBLE = 5                                  # transformer_blocks 0..4, then single_transformer_blocks
BLOCK, TAU = 23, 10                           # collapsed block (single_transformer_blocks.18), teacher forward
STEPS, TEACHER_STEPS = 4, 50
RES, GRID, N_IMG, IN_CH, D_MODEL = 1024, 64, 4096, 128, 3072
N_ROLL, ROLL_BATCH, K = 25, 5, 8
MAX_SEQ, TE_LAYERS = 512, (9, 18, 27)
DT = torch.bfloat16


def parse_seeds(s: str) -> list[int]:
    out = []
    for tok in s.split(","):
        if "-" in tok:
            a, b = tok.split("-")
            out += list(range(int(a), int(b) + 1))
        elif tok:
            out.append(int(tok))
    return out


def snapshot(repo: str, rev: str, patterns=None) -> str:
    """Local folder of a pinned revision (downloaded if needed; also works offline from the local cache)."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, revision=rev, allow_patterns=patterns)
    except Exception:
        from huggingface_hub import constants
        d = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots", rev)
        if os.path.isdir(d):
            return d
        raise


def noise(index: int, seed: int) -> torch.Tensor:
    """[4096, 128] standard normal on a CPU generator (the packed latent layout the transformer reads)."""
    return torch.randn((N_IMG, IN_CH), generator=torch.Generator("cpu").manual_seed(index * 1000 + seed))


def tf_alpha(index: int, seed: int, band: float) -> torch.Tensor:
    g = torch.Generator("cpu").manual_seed(7_000_000 + index * 1009 + seed)
    return torch.empty(K).uniform_(-float(band), float(band), generator=g)


def schedule(snap: str, n: int) -> tuple[list[float], list[float]]:
    """(timesteps, sigmas) of an n-step run at 1024^2, as Flux2KleinPipeline sets them."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(snap, subfolder="scheduler")
    sch.set_timesteps(sigmas=np.linspace(1.0, 1 / n, n), mu=compute_empirical_mu(image_seq_len=N_IMG, num_steps=n))
    return [float(t) for t in sch.timesteps], [float(s) for s in sch.sigmas]


@torch.no_grad()
def encode_prompt(snap: str, prompt: str, device) -> torch.Tensor:
    """[1, 512, d] bf16 prompt embedding (Qwen3 taps 9/18/27), as Flux2KleinPipeline.encode_prompt computes it."""
    from diffusers import Flux2KleinPipeline
    pipe = Flux2KleinPipeline.from_pretrained(snap, transformer=None, vae=None, torch_dtype=DT).to(device)
    pe, _ = pipe.encode_prompt(prompt=prompt, device=pipe._execution_device, max_sequence_length=MAX_SEQ,
                               text_encoder_out_layers=TE_LAYERS)
    pe = pe.to(DT)
    del pipe
    torch.cuda.empty_cache()
    return pe


def load_transformer(snap: str, device):
    from diffusers import Flux2Transformer2DModel
    m = Flux2Transformer2DModel.from_pretrained(snap, subfolder="transformer", torch_dtype=DT)
    m.requires_grad_(False).eval()
    return m.to(device)


def block(model, b: int):
    return model.transformer_blocks[b] if b < N_DOUBLE else model.single_transformer_blocks[b - N_DOUBLE]


def image_rows(out):
    """Image rows of a block output: double blocks return (text, image), single blocks [text; image]."""
    return out[1] if isinstance(out, tuple) else out[:, -N_IMG:]


def add_to_image_rows(out, delta):
    if isinstance(out, tuple):
        return out[0], out[1] + delta.to(out[1].dtype)
    o = out.clone()
    o[:, -N_IMG:] += delta.to(o.dtype)
    return o


class Runner:
    """One transformer on the 1024^2 grid with the pipeline's timestep / Euler arithmetic."""

    def __init__(self, model, pe, timesteps, sigmas, device):
        from diffusers import Flux2KleinPipeline as P
        self.model, self.pe, self.ts, self.sg, self.device = model, pe, timesteps, sigmas, device
        self.img_ids = P._prepare_latent_ids(torch.zeros(1, IN_CH, GRID, GRID))[0].to(device)
        self.txt_ids = P._prepare_text_ids(torch.zeros(1, pe.shape[1], 1))[0].to(device)

    def forward(self, x, j: int):
        b = x.shape[0]
        t = torch.tensor(self.ts[j], device=x.device).expand(b).to(DT) / 1000
        pe = self.pe.expand(b, -1, -1) if self.pe.shape[0] == 1 and b > 1 else self.pe
        return self.model(hidden_states=x.to(DT), timestep=t, guidance=None, encoder_hidden_states=pe,
                          txt_ids=self.txt_ids, img_ids=self.img_ids, return_dict=False)[0]

    def euler(self, x, v, j: int):
        return (x.float() + (self.sg[j + 1] - self.sg[j]) * v).to(v.dtype)


def directions_from_samples(X: torch.Tensor, n_dir: int):
    """X [N, D] bf16 -> (U bf16 [n_dir, D], s [n_dir]): u_k = X_c^T v_k / ||.||, s_k = std(sqrt(lambda_k) v_k), from
    the eigenvectors v_k of the centred Gram matrix X_c X_c^T (paper Sec. 4.2)."""
    N = X.shape[0]
    mean = X.float().mean(0, keepdim=True)
    Xc = torch.cat([(X[i:i + 1].float() - mean) for i in range(N)], 0)
    evals, evecs = torch.linalg.eigh((Xc @ Xc.T).double())
    order = torch.arange(N - 1, -1, -1)
    evals, evecs = evals[order], evecs[:, order]
    U, S = [], []
    for k in range(n_dir):
        lam, v = float(evals[k]), evecs[:, k].float()
        u = v @ Xc
        U.append((u / u.norm()).to(torch.bfloat16))
        S.append(float((max(lam, 0.0) ** 0.5 * v).std(unbiased=False)))
    return torch.stack(U), torch.tensor(S)


@torch.no_grad()
def estimate_directions(pe, index: int, student_snap: str, device) -> dict:
    """Top-K principal directions of the teacher's block-BLOCK image rows at its forward TAU: 25 conditional rollouts
    (no guidance) of TAU - 1 Euler steps on the teacher's 50-step schedule, batches of 5."""
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    teacher = load_transformer(snapshot(*TEACHER, patterns=["transformer/*"]), device)
    run = Runner(teacher, pe, *schedule(student_snap, TEACHER_STEPS), device)
    grab = {}

    class _Stop(Exception):
        pass

    def hook(_m, _i, out):
        grab["h"] = image_rows(out).detach().clone()
        raise _Stop
    X = torch.empty(N_ROLL, N_IMG * D_MODEL, dtype=torch.bfloat16)
    for j0 in range(0, N_ROLL, ROLL_BATCH):
        js = list(range(j0, min(N_ROLL, j0 + ROLL_BATCH)))
        x = torch.stack([noise(index, 100 + j) for j in js]).to(device, DT)
        for j in range(TAU - 1):
            x = run.euler(x, run.forward(x, j), j)
        h = block(teacher, BLOCK).register_forward_hook(hook)
        try:
            run.forward(x, TAU - 1)
        except _Stop:
            pass
        finally:
            h.remove()
        X[j0:j0 + len(js)] = grab["h"].reshape(len(js), -1).to(torch.bfloat16).cpu()
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
    del teacher, run
    torch.cuda.empty_cache()
    U, s = directions_from_samples(X, K)
    return dict(U=U, s=s, block=BLOCK, tau=TAU, res=RES, prompt_index=index, teacher=list(TEACHER),
                seconds=round(time.time() - t0, 1), peak_gib=round(peak, 1))


@torch.no_grad()
def decode(vae, x) -> list:
    """Packed latents [B, 4096, 128] -> PIL images (BatchNorm de-normalisation, unpatchify, VAE), per sample."""
    from diffusers import Flux2KleinPipeline as P
    from PIL import Image
    b = x.shape[0]
    lat = x.permute(0, 2, 1).reshape(b, IN_CH, GRID, GRID)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat.device, lat.dtype)
    lat = P._unpatchify_latents(lat * std + mean)
    out = []
    for k in range(b):
        img = vae.decode(lat[k:k + 1].to(vae.dtype), return_dict=False)[0]
        arr = (img[0].float() / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        out.append(Image.fromarray((arr * 255).round().astype("uint8")))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--out", default="out")
    ap.add_argument("--band", type=float, default=2.0, help="steering strength: alpha ~ U[-band, band] (released: 2)")
    ap.add_argument("--directions", default=None, help="a directions .pt written by this script (skips the teacher)")
    ap.add_argument("--compare", action="store_true", help="also render FLUX.2-klein-4B alone from the same noises")
    ap.add_argument("--batch", type=int, default=4, help="seeds per forward (bf16 results depend on the batching)")
    ap.add_argument("--prompt-index", type=int, default=0, help="seed offset index (index * 1000 + seed)")
    ap.add_argument("--cache", default=".rediverse_cache")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = a.device
    seeds = parse_seeds(a.seeds)
    use_ft, use_tf = False, a.band > 0
    snap = snapshot(*STUDENT, patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*",
                                        "transformer/*", "vae/*"])
    pe = encode_prompt(snap, a.prompt, dev)

    dirs = None
    if use_tf:
        key = hashlib.sha1(f"{a.prompt}\n{a.prompt_index}".encode()).hexdigest()[:16]
        f = a.directions or os.path.join(a.cache, f"flux2-klein-4b_directions_{key}.pt")
        if os.path.exists(f):
            dirs = torch.load(f, map_location="cpu")
            assert dirs.get("prompt", a.prompt) == a.prompt, f"{f} holds the directions of another prompt"
            assert dirs["U"].shape[0] >= K and dirs["U"].reshape(dirs["U"].shape[0], -1).shape[1] == N_IMG * D_MODEL, \
                f"{f}: directions of shape {tuple(dirs['U'].shape)} do not fit this model"
            print(f"[rediverse] directions from {f}", flush=True)
        else:
            print(f"[rediverse] estimating the prompt's directions with {TEACHER[0]} (25 rollouts) ...", flush=True)
            dirs = estimate_directions(pe, a.prompt_index, snap, dev)
            dirs["prompt"] = a.prompt
            os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
            torch.save(dirs, f)
            print(f"[rediverse] directions: {dirs['seconds']} s, peak GPU memory {dirs['peak_gib']} GiB -> {f}",
                  flush=True)

    from diffusers import AutoencoderKLFlux2
    model = load_transformer(snap, dev)
    vae = AutoencoderKLFlux2.from_pretrained(snap, subfolder="vae", torch_dtype=DT).to(dev).eval()
    run = Runner(model, pe, *schedule(snap, STEPS), dev)
    batches = [seeds[i:i + a.batch] for i in range(0, len(seeds), a.batch)]

    @torch.no_grad()
    def sample(ss, ft: bool, tf: dict | None):
        x = torch.stack([noise(a.prompt_index, s) for s in ss]).to(dev, DT)
        if tf is not None:
            tf["alpha"] = torch.stack([tf_alpha(a.prompt_index, s, a.band) for s in ss]).to(dev)
        for j in range(STEPS):
            if tf is not None:
                tf["step"] = j
            if ft:
                (model.enable_adapters if j == 0 else model.disable_adapters)()
            x = run.euler(x, run.forward(x, j), j)
        if tf is not None:
            tf["step"] = -1
        return decode(vae, x)

    if a.compare:                                  # the student alone, before any adapter or hook exists
        os.makedirs(os.path.join(a.out, "student"), exist_ok=True)
        for ss in batches:
            for s, im in zip(ss, sample(ss, False, None)):
                im.save(os.path.join(a.out, "student", f"{s}.png"))

    tf = None
    if use_tf:
        tf = dict(U=dirs["U"][:K].to(dev), s=dirs["s"][:K].float().to(dev), alpha=None, step=-1)

        def tf_hook(_m, _i, out):
            if tf["step"] != 0:
                return None
            rows = image_rows(out)
            delta = ((tf["alpha"] * tf["s"]).to(tf["U"].dtype) @ tf["U"].reshape(K, -1)).reshape(rows.shape)
            return add_to_image_rows(out, delta)
        block(model, BLOCK).register_forward_hook(tf_hook)

    os.makedirs(os.path.join(a.out, "rediverse"), exist_ok=True)
    alphas = {}
    for ss in batches:
        for s, im in zip(ss, sample(ss, use_ft, tf)):
            im.save(os.path.join(a.out, "rediverse", f"{s}.png"))
        if tf is not None:
            alphas.update({s: [round(float(v), 5) for v in tf_alpha(a.prompt_index, s, a.band)] for s in ss})
    with open(os.path.join(a.out, "rediverse", "settings.json"), "w") as fh:
        json.dump(dict(prompt=a.prompt, seeds=seeds, batch=a.batch, prompt_index=a.prompt_index, ft=False, tf=use_tf,
                       band=a.band if use_tf else None,
                       block=BLOCK, tau=TAU, student=list(STUDENT), teacher=list(TEACHER) if use_tf else None,
                       alphas=alphas,
                       directions_seconds=dirs.get("seconds") if dirs else None,
                       directions_peak_gib=dirs.get("peak_gib") if dirs else None), fh, indent=1)
    print(f"[rediverse] wrote {len(seeds)} images to {a.out}/rediverse" + (f" and {a.out}/student" if a.compare else ""))


if __name__ == "__main__":
    main()
