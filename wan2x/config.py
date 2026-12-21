"""Further Wan students on their own teachers: model ids, pinned revisions, geometry, sampling contracts.

This package is separate from wan/ (the paper's Wan2.1-14B / lightx2v port), whose defaults stay byte-identical.
It reuses only wan.model's pure helpers (embed, call, _prologue, forward_to_block, assert_truncation_matches),
which read nothing from wan.config except the 512 x 4096 UMT5 context size shared by every Wan model here.

Families (teacher + geometry), each with its own data/ and outputs/ directory:
  wan2.1-1.3b  Wan-AI/Wan2.1-T2V-1.3B-Diffusers, 81 frames 832x480 @16 fps, UniPC 50 at the repo flow shift 3,
               CFG 5 against the card's English negative prompt (= the paper's Wan protocol and the Diffusers card)
  wan2.1-14b   Wan-AI/Wan2.1-T2V-14B-Diffusers (text encoder / tokenizer / VAE from the LFS-identical 1.3B repo),
               same geometry and protocol
  wan2.2-5b    Wan-AI/Wan2.2-TI2V-5B-Diffusers (T2V mode), 121 frames 1280x704 @24 fps, UniPC 50 at the repo flow
               shift 5, CFG 5 against the card's Chinese negative prompt

Students (sampling contract from the official code, commit recorded):
  dmad-1.3b    ZhengmingYu/DMAD wan2.1/dmad_wan2pt1_1pt3B.pth (rcm-format full generator, EMA)
               DMAD train/wan experiments/dmad/sample.sh: RF t = [320/321, 0.93378, 0.76, 0.11, 0], re-noise rule
  dmad-14b     ZhengmingYu/DMAD wan2.1/dmad_wan2pt1_14B.pth, RF t = [320/321, 0.84, 0.11, 0.065, 0]
  rcm-1.3b     worstcoder/rcm-Wan rCM_Wan2.1_T2V_1.3B_480p.pt (unofficial repro, rcm format; no seed-diversity gap
               against its teacher, so no ReDiverse adapter)
               NVlabs/rcm rcm/inference/wan2pt1_t2v_rcm_infer.py: TrigFlow [atan(80), 1.5, 1.4, 1.0, 0] -> RF
  lightx2v-14b the paper's Wan2.1-14B student (native safetensors), 4-step flow Euler at shift 5
  fastwan-5b   FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers (diffusers transformer, dense DMD, data-free)
               FastVideo WanDMDPipeline / DmdDenoisingStage: timesteps [1000, 757, 522], sigma from the shift-8
               training-noise table, x0 = x - sigma v, re-noise in bf16

rcm re-noise rule (the rcm-format students): x = t0 * eps; per step v = net(x.bf16, bf16(t * 1000));
x <- (1 - t') (x - t v) + t' n_k, latents float64, no CFG.

Released ReDiverse students of this package: dmad-1.3b (wan2x.generate / wan2x.directions; ReDiverse at step 1,
l = L_CHOSEN) and fastwan-5b (wan2x.fastwan_s2; ReDiverse at step 2, l = 22). The autoregressive students
(Self-Forcing, Krea Realtime, CausVid-14B) live in wan2x.ar_*; see wan2x/README.md.
"""
from __future__ import annotations

import math
import os

from rediverse import data as _data

# The official rcm network (used only by the parity / CPU checks, wan2x.official): a checkout of
# https://github.com/NVlabs/rcm at RCM_CODE_COMMIT, given by the RCM_CODE environment variable.
RCM_CODE = os.environ.get("RCM_CODE")
RCM_CODE_COMMIT = "ed3cb14dd936f92cdc9f9381af7369991509b41f"
DMAD_CODE_COMMIT = "e8d7a5dcf2637b1b6b0102085fc0f89e41181e18"                  # Yzmblog/DMAD (train/wan = rcm fork)
FASTVIDEO_CODE_COMMIT = "a7eb3401de33d61530c09bcdb6ced12de322b719"

TEXT_LEN, TEXT_DIM = 512, 4096

NEG_EN = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
          "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
          "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still "
          "picture, messy background, three legs, many people in the background, walking backwards")
NEG_CN = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
          "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
          "三条腿，背景人很多，倒着走")

FAMILIES = {
    "wan2.1-1.3b": dict(
        teacher_repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        teacher_rev="0fad780a534b6463e45facd96134c9f345acfa5b",
        n_blocks=30, dim=1536, z=16, vae_t=4, vae_s=8,
        frames=81, height=480, width=832, fps=16,
        teacher_steps=50, teacher_shift=3.0, teacher_guidance=5.0, neg=NEG_EN,
        native_shape_note="native Wan README recommends shift 8 / CFG 6 for 1.3B; the Diffusers card uses 3 / 5",
    ),
    "wan2.1-14b": dict(
        teacher_repo="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        teacher_rev="38ec498cb3208fb688890f8cc7e94ede2cbd7f68",   # = wan/config.py TEACHER_REVISION
        # text_encoder / tokenizer / vae are LFS-identical to the 1.3B-Diffusers repo's: loaded from there
        aux_repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", aux_rev="0fad780a534b6463e45facd96134c9f345acfa5b",
        n_blocks=40, dim=5120, z=16, vae_t=4, vae_s=8,
        frames=81, height=480, width=832, fps=16,
        teacher_steps=50, teacher_shift=3.0, teacher_guidance=5.0, neg=NEG_EN,
        native_shape_note="the paper's Wan2.1-14B teacher protocol (wan/config.py): repo shift 3, CFG 5, 81 frames",
    ),
    "wan2.2-5b": dict(
        teacher_repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        teacher_rev="b8fff7315c768468a5333511427288870b2e9635",
        n_blocks=30, dim=3072, z=48, vae_t=4, vae_s=16,
        frames=121, height=704, width=1280, fps=24,
        teacher_steps=50, teacher_shift=5.0, teacher_guidance=5.0, neg=NEG_CN,
        native_shape_note="pipeline expand_timesteps=True (per-token timesteps in T2V mode)",
    ),
}


def _trig_to_rf(ts):
    return [math.sin(t) / (math.cos(t) + math.sin(t)) for t in ts]


STUDENTS = {
    "dmad-1.3b": dict(
        family="wan2.1-1.3b", repo="ZhengmingYu/DMAD", rev="b08c2bf3be8e67039c363781e6eaacc9713340cd",
        file="wan2.1/dmad_wan2pt1_1pt3B.pth", fmt="rcm", sampler="rcm",
        rf_t=[320.0 / 321.0, 0.93378, 0.76, 0.11, 0.0],
        timestep_mul="float64",          # (t * 1000).to(bf16) with t float64 (DMAD sample_videos.py)
        licence="Apache-2.0 (card: wan2.1/ is derived from Wan2.1 under LICENSE_Wan2.1; repo tag is the H3 CL)",
    ),
    "rcm-1.3b": dict(
        family="wan2.1-1.3b", repo="worstcoder/rcm-Wan", rev="142d77a331f1516fea772607c1bf25a2785a2505",
        file="rCM_Wan2.1_T2V_1.3B_480p.pt", fmt="rcm", sampler="rcm",
        rf_t=_trig_to_rf([math.atan(80.0), 1.5, 1.4, 1.0]) + [0.0],
        timestep_mul="float32",          # (t.float() * 1000).to(bf16) (rcm wan2pt1_t2v_rcm_infer.py)
        licence="Apache-2.0 (unofficial Tsinghua reproduction of NVlabs rCM)",
    ),
    "dmad-14b": dict(
        family="wan2.1-14b", repo="ZhengmingYu/DMAD", rev="b08c2bf3be8e67039c363781e6eaacc9713340cd",
        file="wan2.1/dmad_wan2pt1_14B.pth", fmt="rcm", sampler="rcm",
        rf_t=[320.0 / 321.0, 0.84, 0.11, 0.065, 0.0],       # sample.sh 14B: --sigma_max 320 --mid_t 0.84 0.11 0.065
        timestep_mul="float64",
        licence="Apache-2.0 (card: wan2.1/ under LICENSE_Wan2.1)",
    ),
    "lightx2v-14b": dict(
        family="wan2.1-14b", repo="lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v",
        rev="14734f864b35505d8abf94dcca65b96642fa618f",                  # = wan/config.py STUDENT_REVISION
        file="distill_models/distill_model.safetensors", fmt="native_st", n_tensors=1095, sampler="euler",
        euler_shift=5.0, euler_steps=4,
        licence="Apache-2.0 (the paper's Wan2.1 student; reference sampler = released wan.model.sample_student)",
    ),
    "fastwan-5b": dict(
        family="wan2.2-5b", repo="FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
        rev="3e187042a324f6f5fb68fd22110a78725253de8f", fmt="diffusers", sampler="fastvideo_dmd",
        dmd_t=[1000, 757, 522], dmd_shift=8.0,
        licence="Apache-2.0",
    ),
}

# Dev set: the FastFrames Wan dev prompts (VBench-300 indices of prompts/vbench_300.txt) x 8 clips
DEV_PROMPTS = (10, 30, 60, 120, 160, 180)
DEV_CLIPS = 8
CLAIM_EXPIRY_S = 7200


def family(name: str) -> dict:
    f = dict(FAMILIES[name])
    f["name"] = name
    f["latent_shape"] = (f["z"], (f["frames"] - 1) // f["vae_t"] + 1, f["height"] // f["vae_s"], f["width"] // f["vae_s"])
    _, t, h, w = f["latent_shape"]
    f["tokens"] = t * (h // 2) * (w // 2)
    return f


def student(name: str) -> dict:
    s = dict(STUDENTS[name])
    s["name"] = name
    return s


def arm_family(arm: str, fam: str = None) -> str:
    """Family of an arm: a student name, or 'teacher' with an explicit family."""
    if arm == "teacher":
        assert fam, "the teacher arm needs --family"
        return fam
    return STUDENTS[arm]["family"]


def data_dir(fam: str, *parts: str) -> str:
    return os.path.join(_data.data_root(), fam, *parts)


def output_dir(fam: str, *parts: str) -> str:
    return os.path.join(_data.output_root(), fam, *parts)


def ctx_path(fam: str, idx: int) -> str:
    return data_dir(fam, "ctx", "vbench", f"v{idx:03d}.pt")


def neg_ctx_path(fam: str) -> str:
    return data_dir(fam, "ctx", "neg.pt")


def dev_dir(fam: str) -> str:
    return output_dir(fam, "dev")


# ------------------------------------------------------------------ ReDiverse --
# l of the step-1 recipe (bank / directions / train / generate), chosen from the probe (wan2x.pick). A student without
# an entry has no bank / train. (FastWan's step-2 site is set in wan2x.fastwan_s2, not here.)
L_CHOSEN = {"dmad-1.3b": 27}           # Conc ratio 1.46 -> 2.01, PR ratio 0.87 -> 0.73, sustained at blocks 28-29
# l of further students, chosen after their probe: <REDIVERSE_DATA>/l_chosen.json ({student: block}). Entries above
# are never overridden.
_L_FILE = os.path.join(_data.data_root(), "l_chosen.json")
if os.path.exists(_L_FILE):
    import json as _json
    for _k, _v in _json.load(open(_L_FILE)).items():
        L_CHOSEN.setdefault(_k, int(_v))
# FT bank size per student (captions x noises); default the paper's 100 x 16. DMAD-14B: a 50 x 8 pilot (81 frames,
# 344 MB per entry, 138 GB).
BANK_SIZE = {"dmad-14b": (50, 8)}


def bank_size(st_name: str):
    return BANK_SIZE.get(st_name, (_data.N_CAPTIONS, _data.NOISES_PER_CAPTION))
TEACHER_TARGET_GUIDANCE = 5.0          # bank rollout CFG; must equal the family's teacher_guidance (asserted in bank)
N_DIRECTION_SAMPLES = 25               # TF: conditional-only teacher rollouts per prompt (checklist step 9)
N_DIR = 8
TF_BANDS = (2.0, 4.0)
CHUNK = 4                              # noises of one caption per training forward/backward
SAVE_EVERY = 25                        # adapter + resume.pt every 25 steps (preemptible jobs)
LOG_EVERY = 5
TRAIN_SEED = 0


def lora_targets(block: int) -> list[str]:
    """blocks 0..block: attn1/attn2 x to_q/to_k/to_v/to_out.0, then ffn.net.0.proj / ffn.net.2 (the wan/ layout)."""
    out = [f"blocks.{i}.{a}.{p}" for i in range(block + 1) for a in ("attn1", "attn2")
           for p in ("to_q", "to_k", "to_v", "to_out.0")]
    return out + [f"blocks.{i}.{m}" for i in range(block + 1) for m in ("ffn.net.0.proj", "ffn.net.2")]


def bank_dir(st_name: str) -> str:
    return data_dir(STUDENTS[st_name]["family"], "targets", f"{st_name}_b{L_CHOSEN[st_name]}")


def direction_dir(st_name: str) -> str:
    return data_dir(STUDENTS[st_name]["family"], "directions", f"{st_name}_b{L_CHOSEN[st_name]}")


def train_dir(st_name: str) -> str:
    return output_dir(STUDENTS[st_name]["family"], "train", f"{st_name}_b{L_CHOSEN[st_name]}")


def train_ctx_path(fam: str, ci: int) -> str:
    return data_dir(fam, "ctx", "train", f"p{10000 + ci}.pt")
