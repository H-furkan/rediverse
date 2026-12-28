# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Added by ReDiverse on top of NVlabs/FastGen (commit 21ac80c); not part of upstream FastGen. Derived from FastGen's own
# configurations Kandinsky6/config_dmd2_t2va.py, Kandinsky6/config_sft_t2va.py and WanT2V/config_pdd*.py.

"""Kandinsky 6 Pro T2VA PDD: the 8-step student of kandinskylab/Kandinsky-6.0-FastGen-PDD.

Added to FastGen by ReDiverse (kandinsky6/setup_fastgen.sh); no upstream file is modified. The student's model card loads
``fastgen.configs.experiments.Kandinsky6.config_pdd_t2va.create_config``, a module that FastGen does not contain at commit
21ac80c7. This file rebuilds it from the settings on the card (native 64-step, shift-5 base grid with 64 video and audio
heads, 8 student steps of 8 intervals, no CFG at sampling; Euler teacher targets with CFG 5, 2 supervised heads per sample,
synced backward simulation; AdamW 1e-5, betas (0.9, 0.99), no weight decay, no EMA; batch 128, 200 steps; bf16 execution
with fp32 optimizer state), from FastGen's Kandinsky 6 Pro recipes (config_dmd2_t2va, config_sft_t2va) and from its PDD
recipes (WanT2V/config_pdd*).

Not stated on the card: ``precision_decoding`` (left None, so the fused-head accumulation and the block advance run in the
method precision bf16) and the network's noise schedule (the Kandinsky6 defaults: unwarped RF, max_t 1). ReDiverse reads the
sampling fields only (net, pdd_steps, student_grid_cfg, block_size_max, the precisions, student_sample_type); the training
fields document the card.
"""

import copy

import fastgen.configs.methods.config_pdd as config_pdd_default
from fastgen.configs.data import PromptLoaderConfig
from fastgen.configs.net import Kandinsky6Config
from fastgen.networks.Kandinsky6.network import Kandinsky6
from fastgen.networks.Kandinsky6.network_pdd import Kandinsky6PDD

NFE = 8
GRID_SIZE = 64


def create_config():
    config = config_pdd_default.create_config()
    config.trainer.fsdp = True
    config.model.meta_init = True
    config.model.precision = "bfloat16"
    config.model.precision_opt = "float32"
    config.model.extra_fsdp_modules += ["teacher", "text_encoder", "vae"]
    config.trainer.tf32_matmul = True
    config.trainer.cudnn.deterministic = True
    config.trainer.cudnn.benchmark = False

    config.model.teacher = copy.deepcopy(Kandinsky6Config)
    config.model.net = copy.deepcopy(Kandinsky6Config)
    config.model.net._target_ = Kandinsky6PDD
    config.model.net.pdd_steps = GRID_SIZE
    config.model.input_shape = {"video": [16, 31, 60, 108], "audio": None}
    config.model.guidance_cfg = Kandinsky6.default_guidance_cfg()

    config.model.student_sample_type = "ode"
    config.model.student_grid_cfg.steps = NFE
    config.model.student_grid_cfg.grid_type = "native"
    config.model.student_grid_cfg.grid_kwargs = {"base_steps": GRID_SIZE, "shift": 5.0}

    config.model.loss_config.type_rk = "euler"
    config.model.loss_config.num_supervised_heads = 2
    config.model.loss_config.block_size_min = GRID_SIZE // NFE
    config.model.loss_config.block_size_max = GRID_SIZE // NFE
    config.model.backward_simulation = "synced"
    config.model.use_ema = False
    config.trainer.callbacks.pop("ema", None)
    config.trainer.callbacks.pop("ema_9999", None)

    config.model.net_optimizer.lr = 1e-5
    config.model.net_optimizer.betas = (0.9, 0.99)
    config.model.net_optimizer.weight_decay = 0.0

    config.dataloader_train = copy.deepcopy(PromptLoaderConfig)
    config.dataloader_train.batch_size = 1
    config.dataloader_train.presets_map = {"neg_condition_raw": "neg_prompt_kandinsky6"}
    config.trainer.batch_size_global = 128
    config.trainer.max_iter = 200
    config.log_config.group = "kandinsky6_t2va_pdd"
    return config
