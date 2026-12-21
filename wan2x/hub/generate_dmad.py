#!/usr/bin/env python
"""DMAD-Wan2.1-1.3B ReDiverse: diverse videos from the 4-step DMAD distillation of Wan2.1-T2V-1.3B.

  # the project-page setting (FT x 0.5 + TF band 2), page clips of VBench prompt 30
  python -m wan2x.hub.generate_dmad --vbench-id 30 --clips 0-3 --out out_dmad --compare
  # any prompt (prompt index 0 seeds noise, TF coefficients and teacher directions)
  python -m wan2x.hub.generate_dmad --prompt "a red fox in the snow" --clips 0-3
  # adapter only (no teacher needed)
  python -m wan2x.hub.generate_dmad --prompt "a red fox in the snow" --no-tf

Writes <out>/rediverse/i<I>_k<k>.mp4 (+ latents .pt) and, with --compare, the seed-matched student alone in
<out>/student/. 81 frames at 832x480, 16 fps.

What it does (ReDiverse, arXiv:2611.18550), only in the student's first denoising step (t = 996):
  ReDiverse-FT  a rank-32 LoRA (float32, unmerged) on blocks 0..27 of the DMAD generator (wan2.1/dmad_wan2pt1_1pt3B.pth),
                trained to match block 27 of the teacher Wan2.1-T2V-1.3B at its forward 9 (UniPC 50, shift 3, CFG 5);
                the shipped file holds lora_B x 0.5 (the page strength), so the default --ft-scale is 1.
  ReDiverse-TF  the prompt's top-8 principal directions of the teacher's block-27 activations (25 conditional
                rollouts to forward 9, ~4.5 min on one GPU, cached); each clip adds sum_k alpha_k s_k u_k to block 27,
                alpha_k ~ U[-2, 2].
The student runs with its official sampling contract (DMAD sample.sh: RF t = 320/321, 0.93378, 0.76, 0.11 with the
re-noise rule, float64 latents, bf16 network, no CFG); the text condition is the teacher's UMT5 context and the
latents are decoded with the float32 diffusers Wan VAE. The DMAD weights are loaded from ZhengmingYu/DMAD
(wan2.1/, Apache-2.0) and converted to the diffusers WanTransformer3DModel layout.
"""
from wan2x import bidir_hub

ADAPTER_REPO = "ReDiverse/DMAD-Wan2.1-1.3B-ReDiverse"
ADAPTER_FILE = "dmad-wan2.1-1.3b-rediverse.safetensors"
ADAPTER_REVISION = "a5a7cd04e3397bb3f5df5b998517ee15b0ec623e"  # the release commit of ADAPTER_REPO, pinned at upload
STUDENT_REPO = "ZhengmingYu/DMAD"
STUDENT_REVISION = "b08c2bf3be8e67039c363781e6eaacc9713340cd"      # file wan2.1/dmad_wan2pt1_1pt3B.pth
TEACHER_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
TEACHER_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
SPEC = dict(name="dmad", title="DMAD-Wan2.1-1.3B ReDiverse", student="dmad-1.3b",
            student_repo=STUDENT_REPO, student_rev=STUDENT_REVISION, teacher_repo=TEACHER_REPO, teacher_rev=TEACHER_REVISION,
            block=27, site_step=0, tau=9,
            adapter_repo=ADAPTER_REPO, adapter_file=ADAPTER_FILE, adapter_revision=ADAPTER_REVISION,
            release_name="DMAD-Wan2.1-1.3B-ReDiverse",
            page_ft_scale=0.5,       # page strength: trained lora_B x 0.5
            shipped_ft_scale=1.0,    # = 0.5 / the shipped file's rediverse_baked_lora_B_scale 0.5 (asserted)
            page_tf_band=2.0)


def main(argv=None):
    bidir_hub.main(SPEC, __doc__, argv)


if __name__ == "__main__":
    main()
