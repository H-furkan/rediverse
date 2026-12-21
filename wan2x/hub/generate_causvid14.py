#!/usr/bin/env python
"""CausVid-14B ReDiverse: diverse videos from lightx2v/Wan2.1-T2V-14B-CausVid (autoregressive Wan2.1-14B).

The CausVid inference code (CC BY-NC-SA 4.0) is not part of this repository; clone it yourself at the pinned commit:

  git clone https://github.com/tianweiy/CausVid && git -C CausVid checkout adb6a5ecd07666b4d0290042915c8406e6d5ce22
  export CAUSVID_CODE=$PWD/CausVid
  # the project-page setting (FT + TF band 4), page clips of VBench prompt 30
  python -m wan2x.hub.generate_causvid14 --vbench-id 30 --clips 0-3 --out out_causvid14 --compare
  # any prompt (prompt index 0 seeds noise, TF coefficients and teacher directions)
  python -m wan2x.hub.generate_causvid14 --prompt "a red fox in the snow" --clips 0-3
  # adapter only (no teacher needed)
  python -m wan2x.hub.generate_causvid14 --prompt "a red fox in the snow" --no-tf

Writes <out>/rediverse/i<I>_k<k>.mp4 (+ latents .pt) and, with --compare, the seed-matched student alone in
<out>/student/. 81 frames at 832x480, 16 fps.

What it does (ReDiverse, arXiv:2611.18550), only in chunk 1 (latent frames 0..2), denoising step 1:
  ReDiverse-FT  a rank-32 LoRA (float32, unmerged) on blocks 0..35 of the CausVid-14B generator (causal_model.pt),
                trained to match block 35 of the bidirectional teacher Wan2.1-T2V-14B at its forward 9.
  ReDiverse-TF  the prompt's top-8 principal directions of the teacher's block-35 chunk-1 activations (25 conditional
                rollouts to forward 9 with the 14B teacher, ~21 min on one GPU, cached); each clip adds
                sum_k alpha_k s_k u_k to block 35, alpha_k ~ U[-4, 4].
The student runs through the CausVid repository's autoregressive sampler with a 14B CausalWanModel and LightX2V's
9-step list [999, 934, 862, 756, 603, 410, 250, 140, 74] (shift 8), a reconstruction of LightX2V's CausVid inference;
the text condition is the teacher's UMT5 context and the latents are decoded with the diffusers Wan VAE.
"""
from wan2x import ar_hub

ADAPTER_REPO = "ReDiverse/CausVid-14B-ReDiverse"
ADAPTER_FILE = "causvid-14b-rediverse.safetensors"
ADAPTER_REVISION = "ed422c658603976b8558275544fc58d7ae99fe4f"  # the release commit of ADAPTER_REPO, pinned at upload
SPEC = dict(name="causvid14", title="CausVid-14B ReDiverse", recipe="ar_rd_cv14", student="causvid14",
            family="wan2.1-14b", renderer="official", block=35, tau=9,
            adapter_repo=ADAPTER_REPO, adapter_file=ADAPTER_FILE, adapter_revision=ADAPTER_REVISION,
            page_ft_scale=1.0, page_tf_band=4.0,
            code_env="CAUSVID_CODE", code_url="https://github.com/tianweiy/CausVid",
            code_commit="adb6a5ecd07666b4d0290042915c8406e6d5ce22")


def main(argv=None):
    ar_hub.main(SPEC, __doc__, argv)


if __name__ == "__main__":
    main()
