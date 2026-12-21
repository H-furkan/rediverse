"""ReDiverse on further Wan students (bidirectional DMAD-1.3B, FastWan2.2-TI2V-5B; autoregressive Self-Forcing-1.3B,
Krea Realtime 14B, CausVid-14B). See wan2x/README.md.

  wan2x.config      families (teacher + geometry), students (sampling contracts), dev set, ReDiverse constants
  wan2x.model       loading (rcm-format conversion), contexts, schedules, samplers, noise rule, decode
  wan2x.probe       block statistics at the first step (rediverse.probe driver); wan2x.pick proposes l
  wan2x.bank        ReDiverse-FT target bank (step-1 recipe); wan2x.train trains the LoRA on it
  wan2x.directions  ReDiverse-TF teacher directions (step-1 recipe)
  wan2x.generate    dev-set renders (teacher, student, and the FT / TF arms at student step 1)
  wan2x.fastwan_s2  the FastWan2.2-TI2V-5B recipe at its second step (bank / dirs / train / render)
  wan2x.release     the released adapter files (read, attach unmerged in float32)
  wan2x.bidir_hub   driver of the bidirectional hub script (wan2x/hub/generate_dmad.py; the FastWan branch serves
                    the research port, whose adapter is not released)
  wan2x.ar_*        the autoregressive students (wan2x/hub/generate_{sforce,krea,causvid14}.py)
  wan2x.check       CPU smoke test; wan2x.parity: GPU parity vs the official network / pipeline (wan2x.official)

Separate from wan/ (the paper's Wan2.1-14B lightx2v port), which is untouched.
"""
