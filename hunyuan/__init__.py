"""ReDiverse on HunyuanVideo-1.5: the 480p T2V teacher and the lightx2v 4-step T2V student (see hunyuan/README.md).

  hunyuan.encode_prompts       Qwen2.5-VL + ByT5 contexts (VBench prompts, negative "", probe prompts, training captions)
  hunyuan.check                GPU parity of our forward and samplers vs HunyuanVideo15Pipeline (fp32, TF32 off)
  hunyuan.probe / pick_block   per-block variance probe of teacher and student at the student's first step; ratio table
  hunyuan.build_targets        ReDiverse-FT target bank (teacher block-l rows at forward tau)
  hunyuan.train                ReDiverse-FT LoRA training (torchrun data parallel)
  hunyuan.scale_adapter        lora_B-scaled copy of an adapter (the released FT x 0.5)
  hunyuan.estimate_directions  ReDiverse-TF teacher directions per prompt
  hunyuan.generate             clips of every arm on VBench prompts (teacher, student, ReDiverse arms)
  hunyuan.hub.generate_hunyuanvideo15   the released model on any prompt (adapter from the Hugging Face Hub)

Shared: hunyuan.config (ids, revisions, recipe, paths), hunyuan.model (loading, forward, samplers, decode),
hunyuan.lora (ReDiverse-FT LoRA, ReDiverse-TF hook), hunyuan.convert (native -> diffusers keys of the student).
"""
