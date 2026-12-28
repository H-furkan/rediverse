"""CPU check of the package on a tiny random Kandinsky 6 (3 fused blocks, 12 video tokens). It needs the environment and
kandinsky6/setup_fastgen.sh, but downloads no model.

  python -m kandinsky6.check [--dir DIR]            # a few minutes on 8 CPU cores

A tiny teacher and a tiny student with 64 heads are written to disk in the layout of the released repositories. The modules then
run through their own main() functions, and every output is compared with a computation written out here:
  load        the student's parameters equal its files
  student     the sampler equals a loop over the 8 fused PDD steps; the first-step read equals the rows inside that sampler
  bank        the targets equal the rows of the unmodified teacher sampler (CFG 5) at the conditional call of forward 6
  directions  they equal the directions of rows read from the unmodified sampler without CFG
  train       2 steps equal a plain autograd loop without checkpointing and without the chunked LoRA; stopping and resuming changes
              no bit; two ranks equal one
  arms        the latents of every arm equal the written-out loop with the adapter on and the offset added in step 1 only; the
              released script (kandinsky6.hub.generate_kandinsky6_pdd) gives the same latents
The probe and the block table are run without a comparison. Text encoders and decoders are not part of this check.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

from kandinsky6 import build_targets, estimate_directions, generate, pick_block, probe, train
from kandinsky6 import config as C
from kandinsky6 import lora as L
from kandinsky6 import model as M
from rediverse import data as D
from rediverse import directions as R
from rediverse import seeds

# FastGen's own tiny Kandinsky 6 test configuration (tests/test_network.py), with 3 visual blocks
TINY = dict(in_visual_dim=4, out_visual_dim=4, in_audio_dim=6, out_audio_dim=6, in_text_dim=8, in_text_dim2=6, time_dim=16,
            model_dim=32, ff_dim=64, model_dim_a=16, time_dim_a=16, ff_dim_a=32, num_text_blocks=1, num_visual_blocks=3,
            axes_dims=(4, 4, 8), axes_dims_a=(4, 4, 8), visual_cond=True, text_token_padding=True, ca_rope=True,
            cross_gates=True, fix_modulation=True, visual_token_type_num_embeddings=2, audio_freqs_scaling=0.144,
            scale_factor=(1.0, 2.0, 2.0))
BLOCK, CAPTIONS, NOISES, PROMPTS = 1, 4, 8, (10, 30)


def patch(root: str):
    """Point the package at the tiny world under `root`; small thresholds, so that chunking and offloading are exercised."""
    os.environ["REDIVERSE_DATA"], os.environ["REDIVERSE_OUT"] = os.path.join(root, "data"), os.path.join(root, "outputs")
    C.teacher_dir, C.student_dir = (lambda: os.path.join(root, "teacher")), (lambda: os.path.join(root, "student"))
    C.N_BLOCKS, C.LATENT_SHAPE, C.AUDIO_CHANNELS, C.AUDIO_LENGTH, C.TOKENS, C.MODEL_DIM = 3, (1, 4, 3, 4, 4), 6, 5, 12, 32
    probe.FRAMES, probe.STRIDE = (0, 1, 2), 1
    L.LORA_CHUNK, L.OFFLOAD_MIN = 5, 0
    D.captions = lambda path=None: [f"tiny caption {ci}" for ci in range(D.N_CAPTIONS)]      # no download of the real ones


def build(root: str):
    """The tiny teacher, the student (two shards and an index) and the text contexts."""
    C.use_fastgen()
    from diffusers.models.transformers.transformer_kandinsky6 import Kandinsky6Transformer3DModel
    from fastgen.configs.instantiate import instantiate
    from safetensors.torch import save_file
    torch.manual_seed(613)
    Kandinsky6Transformer3DModel(**TINY).save_pretrained(os.path.join(C.teacher_dir(), "transformer"))
    with open(os.path.join(C.teacher_dir(), "model_index.json"), "w") as f:
        f.write("{}")
    cfg = M.fastgen_config()
    ncfg = copy.deepcopy(cfg.model.net)
    ncfg.model_id_or_local_path, ncfg.revision, ncfg.gradient_checkpointing = C.teacher_dir(), None, False
    net, g = instantiate(ncfg, student_grid_cfg=cfg.model.student_grid_cfg), torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in net.transformer.parameters():
            p.add_(0.05 * p.float().std().nan_to_num(0.0) * torch.randn(p.shape, generator=g).to(p.dtype))
    sd = {k: v.contiguous().clone() for k, v in net.transformer.state_dict().items()}
    tdir, keys, index = os.path.join(C.student_dir(), "transformer"), sorted(sd), {}
    os.makedirs(tdir)
    for j, part in enumerate((keys[:len(keys) // 2], keys[len(keys) // 2:])):
        name = f"diffusion_pytorch_model-0000{j + 1}-of-00002.safetensors"
        save_file({k: sd[k] for k in part}, os.path.join(tdir, name))
        index.update({k: name for k in part})
    with open(os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json"), "w") as f:
        json.dump(dict(metadata={}, weight_map=index), f)
    captions, texts, gprompts = D.captions(), D.read_prompts(D.VBENCH_300), D.read_prompts(D.GENEVAL_553)
    gen = torch.Generator().manual_seed(614)
    for kind, idx, text in [("neg", None, "tiny negative"), ("probe", 0, gprompts[0])] + \
            [("train", i, captions[i]) for i in range(CAPTIONS)] + [("vbench", i, texts[i]) for i in PROMPTS]:
        M.save_atomic(dict(tokens=torch.randn(1, 3, 8, generator=gen).to(M.DTYPE), pooled=torch.randn(1, 6, generator=gen).to(M.DTYPE),
                           mask=torch.tensor([[True, kind != "neg", False]]), text=text, idx=idx, max_seq=C.MAX_TEXT_TOKENS,
                           teacher_rev=C.TEACHER_REVISION), C.ctx_path(kind, idx))
    return sd


def diff(a, b) -> float:
    return float((a.float() - b.float()).abs().max())


class Rows:
    """Block rows seen in the `call`-th call of an unmodified sampler run."""

    def __init__(self, net, block: int, call: int):
        self.n, self.rows = 0, None
        tr = net.transformer
        self.h = [tr.register_forward_pre_hook(lambda m, a: setattr(self, "n", self.n + 1)),
                  tr.visual_transformer_blocks[block].register_forward_hook(
                      lambda m, a, o: setattr(self, "rows", o[0].detach().clone()) if self.n == call else None)]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for h in self.h:
            h.remove()


@torch.no_grad()
def written_out(net, ctx, x, lora=None, offset=None):
    """The 8 student steps as a plain loop; `lora` on and `offset` added after block BLOCK in step 1 only."""
    idx, grid = net.noise_scheduler.student_grid_indices(C.STUDENT_STEPS).tolist(), net.pdd_base_grid()
    for q in range(C.STUDENT_STEPS):
        if lora is not None:
            lora.enabled = q == 0
        h = None if offset is None or q else net.transformer.visual_transformer_blocks[BLOCK].register_forward_hook(
            lambda m, a, o: (o[0] + offset.view(o[0].shape),) + tuple(o[1:]))
        v = net(x, step_index=idx[q], condition=M.condition(ctx, "cpu"), fused=True, next_step_index=idx[q + 1],
                precision_decoding=M.DTYPE)
        if h is not None:
            h.remove()
        x = net.pdd_advance_blocks(x, v, idx[q], idx[q + 1], grid, fused=True, precision_decoding=M.DTYPE)
    return x


def train_args(tag: str, *extra) -> list[str]:
    return ["--block", str(BLOCK), "--steps", "2", "--captions", str(CAPTIONS), "--noises", str(NOISES), "--save-every", "2",
            "--resume-every", "1", "--tag", tag, "--device", "cpu", *extra]


def adapter(tag: str) -> dict:
    from safetensors.torch import load_file
    return load_file(os.path.join(C.train_dir(BLOCK, tag=tag), "adapters", "rediverse_ft_0000002.safetensors"))


def plain_training(net, smp) -> dict:
    """The first two training steps without checkpointing, offloading or the chunked LoRA function: ordinary autograd."""
    from safetensors.torch import load_file
    lora = L.LoRA(net.transformer, BLOCK, seed=C.TRAIN_SEED)
    lora.remove()                                                  # only its initial values
    names, A, B = lora.names, [p.detach().clone().requires_grad_() for p in lora.A], [p.detach().clone().requires_grad_() for p in lora.B]
    mods = dict(net.transformer.named_modules())

    def hook(a, b):
        def fn(module, args, out):
            with torch.autocast("cpu", enabled=False):
                return out + F.linear(F.linear(args[0].float(), a), b).to(out.dtype)
        return fn
    handles = [mods[n].register_forward_hook(hook(a, b)) for n, a, b in zip(names, A, B)]
    first, steps = M.StudentFirstStep(net, smp), D.StepSampler(seed=C.TRAIN_SEED, n_caps=CAPTIONS, n_noises=NOISES)
    opt = torch.optim.AdamW(A + B, lr=1e-4, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    for _ in range(2):
        opt.zero_grad()
        for ci, nis in steps.step():
            for ni in nis:
                h = first(M.load_ctx("train", ci), M.train_video(ci, ni), M.train_audio(ci), [BLOCK], grad=True)[BLOCK][0]
                t = load_file(os.path.join(C.target_dir(BLOCK), build_targets.entry(ci, ni)))["target"]
                (F.mse_loss(h.float(), t.float()) / D.SAMPLES_PER_STEP).backward()
        torch.nn.utils.clip_grad_norm_(A + B, 10.0)
        opt.step()
    for h in handles:
        h.remove()
    return {f"{n}.lora_{x}.weight": p.detach() for n, a, b in zip(names, A, B) for x, p in (("A", a), ("B", b))}


def run(root: str) -> list:
    from kandinsky6.hub import generate_kandinsky6_pdd as hub
    from safetensors.torch import load_file
    failed = []

    def report(name: str, value: float, limit: float = 0.0):
        ok = value <= limit
        failed.extend([] if ok else [name])
        print(f"[check] {'PASS' if ok else 'FAIL'}  {name}: largest difference {value:.3g} (limit {limit:g})", flush=True)

    files, cfg = build(root), M.fastgen_config()
    net, smp = M.load_student("cpu", cfg)[0], M.sampler(cfg)
    net.requires_grad_(False)
    report("student parameters = its files", max(diff(v, files[k]) for k, v in net.transformer.state_dict().items()))
    ctx, x = M.load_ctx("vbench", 10), dict(video=M.video_noise(10, 0), audio=M.audio_noise(10))
    with Rows(net, BLOCK, 1) as seen:
        out = M.sample_student(net, smp, ctx, x["video"], x["audio"])
    plain = written_out(net, ctx, dict(x))
    report("student sampler = written-out loop", max(diff(out[k], plain[k]) for k in out))
    report("first-step read = rows inside the student sampler",
           diff(M.StudentFirstStep(net, smp)(ctx, x["video"], x["audio"], [BLOCK])[BLOCK], seen.rows))

    # bank and directions against the unmodified teacher sampler
    build_targets.main(["--block", str(BLOCK), "--captions", str(CAPTIONS), "--noises", str(NOISES), "--device", "cpu"])
    teacher, neg, worst = M.load_teacher("cpu", cfg), M.load_ctx("neg"), 0.0
    for ci, ni in ((0, 0), (3, 7)):
        with Rows(teacher, BLOCK, 2 * C.TAU - 1) as seen:          # with CFG two calls per step, the conditional one first
            M.sample_teacher(teacher, smp, M.load_ctx("train", ci), neg, M.train_video(ci, ni), M.train_audio(ci))
        worst = max(worst, diff(load_file(os.path.join(C.target_dir(BLOCK), build_targets.entry(ci, ni)))["target"], seen.rows[0]))
    report("bank targets = rows inside the teacher sampler", worst)
    estimate_directions.main(["--blocks", str(BLOCK), "--prompt-ids", ",".join(map(str, PROMPTS)), "--n", "4", "--device", "cpu"])
    X, no_cfg = [], M.sampler(cfg)
    no_cfg.config.guidance_cfg.cfg.scale = 1.0                     # one conditional call per step
    for j in seeds.direction_sample_indices(4):
        z = dict(video=seeds.cpu_randn(seeds.wan_direction_seed(10, j), C.LATENT_SHAPE).to(M.DTYPE), audio=x["audio"])
        with Rows(teacher, BLOCK, C.TAU) as seen, torch.no_grad():
            no_cfg.sample(teacher, z, condition=M.condition(ctx, "cpu"), neg_condition=M.condition(neg, "cpu"),
                          sample_steps=C.TEACHER_STEPS, shift=C.SHIFT)
        X.append(seen.rows[0].reshape(-1))
    U, s, _ = R.directions_from_samples(torch.stack(X), n_dir=3)
    d = R.load_direction_file(R.direction_file(C.direction_dir(BLOCK), 10, "v"))
    report("directions = those of rows inside the teacher sampler", max(diff(U, d["U"]), diff(s, d["s"])))

    # training
    train.main(train_args(""))
    for _ in range(2):
        train.main(train_args("_resumed", "--stop-after", "1"))
    one, ref = adapter(""), plain_training(net, smp)
    report("training, stopped and resumed = uninterrupted", max(diff(one[k], v) for k, v in adapter("_resumed").items()))
    report("training = plain autograd loop", max(diff(one[k], v) for k, v in ref.items()), 1e-6)
    for ranks in (1, 2):                                           # the same number of CPU threads per rank in both runs
        p = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(ranks), "-m",
                            "kandinsky6.check", "--dir", root, "--child", f"_ranks{ranks}"],
                           env=dict(os.environ, OMP_NUM_THREADS="4"), capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    ref = adapter("_ranks1")
    report("training on two ranks = one", max(diff(ref[k], v) for k, v in adapter("_ranks2").items()), 1e-6)

    # arms: two steps of training barely move the output, so lora_B is scaled up to make a wrong gate visible
    big = L.LoRA(net.transformer, BLOCK)
    big.load_state({k: v * 200 if "lora_B" in k else v for k, v in one.items()})
    path = os.path.join(root, "adapter.safetensors")
    big.save(path, dict(tau=C.TAU, step=2))
    common = ["--block", str(BLOCK), "--prompt-ids", ",".join(map(str, PROMPTS)), "--clips", "2", "--latents-only", "--device", "cpu"]
    latents = lambda arm, i, k: torch.load(C.output_dir("dev", arm, "latents", f"v{i:03d}_k{k}.pt"))
    for arm in ("student", *C.ARMS):
        generate.main(["--arm", arm, "--adapter", path, *common])
        (strength, band), worst, moved = C.ARMS.get(arm, (None, 0.0)), 0.0, 0.0
        for i in PROMPTS:
            U, s = R.load_directions(R.direction_file(C.direction_dir(BLOCK), i, "v"))
            for k in range(2):
                offset = (seeds.tf_alphas(i, k, a=band)[:len(s)] * s).to(M.DTYPE) @ U if band else None
                big.enabled, big.strength = False, strength or 0.0
                want = written_out(net, M.load_ctx("vbench", i), dict(video=M.video_noise(i, k), audio=M.audio_noise(i)),
                                   big if strength else None, offset)
                got = latents(arm, i, k)
                worst = max(worst, *(diff(got[q], want[q]) for q in want))
                moved = max(moved, diff(got["video"], latents("student", i, k)["video"]))
        report(f"arm {arm} = written-out loop", worst)
        assert (moved > 0) == (arm != "student"), f"{arm} does not differ from the student"
    generate.main(["--arm", "teacher", "--block", str(BLOCK), "--prompt-ids", "10", "--clips", "1", "--latents-only", "--device", "cpu"])
    big.remove()

    # the released script on the same prompt, with the tiny model's block
    hub.BLOCK = C.ANCHOR_BLOCK = BLOCK
    hub.main(["--vbench-id", "10", "--clips", "0,1", "--compare", "--adapter", path, "--context", C.ctx_path("vbench", 10), "--latents-only",
              "--out", os.path.join(root, "hub"), "--device", "cpu"])
    worst = max(diff(torch.load(os.path.join(root, "hub", name, f"i010_k{k}.pt"))["video"], latents(arm, 10, k)["video"])
                for name, arm in (("rediverse", "ft"), ("student", "student")) for k in range(2))
    report("released script = generate", worst)

    for arm in ("teacher", "student"):
        probe.main(["--arm", arm, "--prompt-ids", "0", "--n", "4", "--device", "cpu"])
    pick_block.main([])
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=None, help="new directory for the tiny model and all outputs (default: a temporary one)")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)        # one rank of the two-rank training run
    a = ap.parse_args(argv)
    if a.child:
        patch(a.dir)
        return train.main(train_args(a.child))
    root, t0 = os.path.abspath(a.dir or tempfile.mkdtemp(prefix="kandinsky6_check_")), time.time()
    patch(root)
    failed = run(root)
    print(f"[check] {'FAIL: ' + ', '.join(failed) if failed else 'PASS'} ({time.time() - t0:.0f} s, {root})", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
