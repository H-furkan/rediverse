#!/usr/bin/env python
"""Self-Forcing-1.3B ReDiverse: diverse videos from the autoregressive Wan2.1 Self-Forcing-1.3B student.

  git clone https://github.com/guandeh17/Self-Forcing && git -C Self-Forcing checkout 33593df3e81fa3ec10239271dd2c100facac6de1
  export SELF_FORCING_CODE=$PWD/Self-Forcing
  # the project-page setting (FT + TF band 2), page clips of VBench prompt 30
  python -m wan2x.hub.generate_sforce --vbench-id 30 --clips 0-3 --out out_sforce --compare
  # any prompt (prompt index 0 seeds noise, TF coefficients and teacher directions)
  python -m wan2x.hub.generate_sforce --prompt "a red fox in the snow" --clips 0-3
  # adapter only (no teacher needed)
  python -m wan2x.hub.generate_sforce --prompt "a red fox in the snow" --no-tf

Writes <out>/rediverse/i<I>_k<k>.mp4 (+ latents .pt) and, with --compare, the seed-matched student alone in
<out>/student/. 81 frames at 832x480, 16 fps.

What it does (ReDiverse, arXiv:2611.18550), only in chunk 1 (latent frames 0..2), denoising step 1:
  ReDiverse-FT  a rank-32 LoRA (float32, unmerged) on blocks 0..27 of the Self-Forcing generator (self_forcing_dmd.pt,
                EMA weights), trained to match block 27 of the bidirectional teacher Wan2.1-T2V-1.3B at its forward 8.
  ReDiverse-TF  the prompt's top-8 principal directions of the teacher's block-27 chunk-1 activations (25 conditional
                rollouts to forward 8, ~4 min on one GPU, cached); each clip adds sum_k alpha_k s_k u_k to block 27,
                alpha_k ~ U[-2, 2].
The student runs through its official pipeline (CausalInferencePipeline, configs/self_forcing_dmd.yaml, 4 steps per
chunk); the text condition is the teacher's UMT5 context and the latents are decoded with the diffusers Wan VAE.
"""
from wan2x import ar_hub

ADAPTER_REPO = "ReDiverse/Self-Forcing-1.3B-ReDiverse"
ADAPTER_FILE = "self-forcing-1.3b-rediverse.safetensors"
ADAPTER_REVISION = "01f269d88ff17206ed5748f70db42a177008a765"  # the release commit of ADAPTER_REPO, pinned at upload
SPEC = dict(name="sforce", title="Self-Forcing-1.3B ReDiverse", recipe="ar_rd", student="self-forcing",
            family="wan2.1-1.3b", renderer="official", block=27, tau=8,
            adapter_repo=ADAPTER_REPO, adapter_file=ADAPTER_FILE, adapter_revision=ADAPTER_REVISION,
            page_ft_scale=1.0, page_tf_band=2.0,
            code_env="SELF_FORCING_CODE", code_url="https://github.com/guandeh17/Self-Forcing",
            code_commit="33593df3e81fa3ec10239271dd2c100facac6de1")


def main(argv=None):
    ar_hub.main(SPEC, __doc__, argv)


if __name__ == "__main__":
    main()
