"""ReDiverse on FastFrames-L (apple/FastFrames-L): see fastframes/README.md.

  fastframes.config               model ids, pinned revisions (weights and Apple's code), geometry, the recipe
  fastframes.model                Apple's code import, loading, contexts, rollouts, the LoRA and the TF hook
  fastframes.encode_prompts       umT5 contexts of the prompt sets
  fastframes.check                GPU parity / timing / identity checks of the wrappers
  fastframes.probe                block statistics at the first forward of a latent frame (rediverse.probe driver)
  fastframes.pick_block           ratio table and the proposal for the collapsed block l
  fastframes.build_targets        ReDiverse-FT target bank (causal teacher, CFG 5, forward tau = 12)
  fastframes.train                ReDiverse-FT LoRA on blocks 0..l
  fastframes.estimate_directions  ReDiverse-TF teacher directions (25 conditional rollouts, top-8 PCA)
  fastframes.generate             dev-set renders of the arms (teacher, student, FT, TF, FT + TF)
  fastframes.hub.generate_fastframes  the released setting on any prompt (Hugging Face release)
"""
