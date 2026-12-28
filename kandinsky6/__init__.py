"""ReDiverse on Kandinsky 6.0: the Pro teacher and the 8-step FastGen-PDD student (see kandinsky6/README.md).

  bash kandinsky6/setup_fastgen.sh   FastGen at the pinned commit + the student's configuration file (needed by everything)
  kandinsky6.check                   CPU check of the whole package on a tiny random model (no model download)
  kandinsky6.encode_prompts          Qwen2.5-VL + CLIP contexts (VBench prompts, negative prompt, probe prompts, captions)
  kandinsky6.probe / pick_block      per-block variance probe of teacher and student at the student's first step; ratio table
  kandinsky6.build_targets           ReDiverse-FT target bank (teacher block-l rows at forward tau)
  kandinsky6.train                   ReDiverse-FT LoRA training (torchrun data parallel)
  kandinsky6.estimate_directions     ReDiverse-TF teacher directions per prompt (not part of the released setting)
  kandinsky6.generate                clips of every arm on VBench prompts (teacher, student, ReDiverse arms)
  kandinsky6.hub.generate_kandinsky6_pdd   the released model on any prompt (adapter from the Hugging Face Hub)

Shared: kandinsky6.config (ids, revisions, recipe, paths), kandinsky6.model (loading, samplers, block reads, decoding),
kandinsky6.lora (ReDiverse-FT adapter, ReDiverse-TF offset, first-step gate).
"""
