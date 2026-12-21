"""ReDiverse on MOSS-Image (the lodestones 8-step DMD LoRA on MOSS-Image-SFT; pair mosssft8).

imgw reuses the stage code of imgx/ and imgport/ (imgx.generate / imgx.probe, imgport.build_targets / train /
estimate_directions, imported read-only) by binding its own registry, core and code hash, and adds the family module
imgw.moss (the MOSS-Image release pipeline code, loaded from the model repository as trust_remote_code would).

  python -m imgw.generate --pair mosssft8 --arm rediverse_ft --adapter <ft.safetensors> --batch 1 \
      --prompt-ids 0,11,17,27,28,34 --num-samples 8
"""
