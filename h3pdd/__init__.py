"""ReDiverse on MiniMax-H3 PDD: the 8-step PDD student of MiniMax-H3 by Alibaba PAI (see h3pdd/README.md).

  h3pdd.check                parity of the student path with diffusers' own MiniMax-H3 blocks (tiny model on CPU; real weights)
  h3pdd.probe                per-block variance probe of teacher and student at the student's first step; ratio table
  h3pdd.build_targets        ReDiverse-FT target bank (teacher block-45 video rows at forward 6)
  h3pdd.train                ReDiverse-FT training
  h3pdd.estimate_directions  ReDiverse-TF teacher directions per VBench prompt (optional steering)
  h3pdd.generate             clips of the student and its ReDiverse arms on VBench prompts
  h3pdd.hub.generate_h3pdd   the released model on any prompt (adapter from the Hugging Face Hub)

Shared: h3pdd.config (ids, revisions, recipe, paths), h3pdd.model (loading, sampler), h3pdd.arms (first forward,
ReDiverse-FT LoRA, ReDiverse-TF hook). Text contexts, noise, schedulers, teacher rollouts and decoding come from h3/.
"""
