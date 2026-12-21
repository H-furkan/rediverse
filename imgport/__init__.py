"""ReDiverse on further distilled image students (FLUX.2 [klein] 4B and 9B, Z-Image-Turbo).

One set of stage scripts (probe, build_targets, train, estimate_directions, generate) shared by every pair; the
model-specific code (loading, text contexts, schedules, block hooks, decoding) lives in one module per family and
is selected with --pair (see imgport.pairs). The recipe is the Krea 2 port's (krea2/), unchanged.
"""
