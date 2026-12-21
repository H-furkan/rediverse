#!/usr/bin/env python
"""Krea Realtime 14B ReDiverse: diverse videos from Krea Realtime 14B (autoregressive Wan2.1-14B distillation).

  # the project-page setting (FT x 0.5 + TF band 4), page clips of VBench prompt 30
  python -m wan2x.hub.generate_krea --vbench-id 30 --clips 0-3 --out out_krea --compare
  # any prompt (prompt index 0 seeds noise, TF coefficients and teacher directions)
  python -m wan2x.hub.generate_krea --prompt "a red fox in the snow" --clips 0-3
  # adapter only (no teacher needed)
  python -m wan2x.hub.generate_krea --prompt "a red fox in the snow" --no-tf

Writes <out>/rediverse/i<I>_k<k>.mp4 (+ latents .pt) and, with --compare, the seed-matched student alone in
<out>/student/. 81 frames at 832x480 (7 blocks of 3 latent frames), 16 fps.

What it does (ReDiverse, arXiv:2611.18550), only in block 1 of the rollout (latent frames 0..2), denoising step 1:
  ReDiverse-FT  a rank-32 LoRA (float32, unmerged) on transformer blocks 0..37 (self-attention q / k / v as three
                pairs on the fused to_qkv slices, o, cross-attention q / k / v / o, ffn.0 / ffn.2), trained to match
                block 37 of the bidirectional teacher Wan2.1-T2V-14B at its forward 7; applied at gate 0.5 (the
                shipped lora_B is the trained one).
  ReDiverse-TF  the prompt's top-8 principal directions of the teacher's block-37 chunk-1 activations (25 conditional
                rollouts to forward 7 with the 14B teacher, ~17 min on one GPU, cached); each clip adds
                sum_k alpha_k s_k u_k to block 37, alpha_k ~ U[-4, 4].
The student runs through the official Modular Diffusers pipeline of krea/krea-realtime-video (trust_remote_code, 6
steps); the text condition is the teacher's UMT5 context and the latents are decoded with the diffusers Wan VAE.
"""
from wan2x import ar_hub

ADAPTER_REPO = "ReDiverse/Krea-Realtime-14B-ReDiverse"
ADAPTER_FILE = "krea-realtime-14b-rediverse.safetensors"
ADAPTER_REVISION = "e54fe3feb22c9c388a585a181f784f391616340f"  # the release commit of ADAPTER_REPO, pinned at upload
SPEC = dict(name="krea", title="Krea Realtime 14B ReDiverse", recipe="ar_rd_krea", student="krea-realtime-14b",
            family="wan2.1-14b", renderer="krea", block=37, tau=7,
            adapter_repo=ADAPTER_REPO, adapter_file=ADAPTER_FILE, adapter_revision=ADAPTER_REVISION,
            page_ft_scale=0.5, page_tf_band=4.0)


def main(argv=None):
    ar_hub.main(SPEC, __doc__, argv)


if __name__ == "__main__":
    main()
