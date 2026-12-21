"""Released ReDiverse adapters of the bidirectional wan2x students (DMAD-1.3B, FastWan2.2-TI2V-5B) and the site gate.

Release file: one safetensors file, float32, keys "<module>.lora_A.weight" [r, in] and "<module>.lora_B.weight"
[out, r] for every module of config.lora_targets(l); these are the peft parameter names of the training checkpoint
with ".default" removed ("blocks.0.attn1.to_q.lora_A.default.weight" -> "blocks.0.attn1.to_q.lora_A.weight"), the
tensors bit-equal to it. String metadata: rediverse_baked_lora_B_scale (the file's lora_B = trained lora_B x this
factor), training_meta (JSON of the training config: student, site, tau, ...), step. The training checkpoints of
wan2x.train / wan2x.fastwan_s2 ({"lora": {peft name: float32}, "step", "meta"}) are read as well.

attach() is the loader of the project-page renders (wan2x.generate.attach_ft, wan2x.fastwan_s2): a peft
LoraConfig(r = 32, alpha = 32, target_modules = lora_targets(l)) added with diffusers' add_adapter to the bf16 student,
LoRA parameters cast to float32 (peft casts the layer input to the LoRA dtype, so B(A(x)) runs in float32, unmerged),
every key loaded (set equality asserted), lora_B non-zero.

Site: ReDiverse acts in ONE student step (step index `step`, 0-based) only. FT = the attached LoRA enabled in that
step's call and disabled in every other call; TF = sum_k alpha_k s_k u_k added to blocks[l]'s output in that call.

  # a training checkpoint with lora_B x 0.5 (the DMAD page strength; wan2x.generate takes no scale)
  python -m wan2x.release scale --src rediverse_ft_0000200.pth --out rediverse_ft_0000200_Bx0.5.pth --scale 0.5
  # a training checkpoint -> the release layout
  python -m wan2x.release export --src rediverse_ft_0000200_Bx0.5.pth --out dmad-wan2.1-1.3b-rediverse.safetensors \
      --name DMAD-Wan2.1-1.3B-ReDiverse
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import torch

from rediverse import directions as D
from wan2x import config as C

LORA_SUFFIXES = ("lora_A", "lora_B")


def peft_name(key: str) -> str:
    """Release key -> peft parameter name ("....lora_A.weight" -> "....lora_A.default.weight")."""
    for ab in LORA_SUFFIXES:
        if key.endswith(f".{ab}.weight"):
            return key[: -len(".weight")] + ".default.weight"
    raise KeyError(f"not a LoRA key: {key}")


def release_name(name: str) -> str:
    """peft parameter name -> release key."""
    for ab in LORA_SUFFIXES:
        if name.endswith(f".{ab}.default.weight"):
            return name[: -len(".default.weight")] + ".weight"
    raise KeyError(f"not a peft LoRA parameter: {name}")


def read(path: str):
    """(state dict under peft names, float32 on CPU; header metadata (str -> str); training meta (dict);
    baked lora_B scale). A .safetensors release file or a .pth training checkpoint."""
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            header = dict(f.metadata() or {})
            sd = {peft_name(k): f.get_tensor(k) for k in f.keys()}
        tm = json.loads(header.get("training_meta") or "{}")
        baked = float(header.get("rediverse_baked_lora_B_scale", 1.0))
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        sd, tm = dict(ck["lora"]), dict(ck.get("meta") or {})
        header = {"step": str(ck.get("step"))}
        baked = float(tm.get("lora_B_scale", 1.0))
    bad = sorted(k for k, v in sd.items() if v.dtype != torch.float32)
    assert not bad, f"{path}: non-float32 LoRA tensors {bad[:3]}"
    return sd, header, tm, baked


def check_training_meta(tm: dict, path: str, student: str, block: int, k: int, step: int):
    """The adapter must belong to this student, site (block, student step) and teacher forward k."""
    if not tm:
        raise SystemExit(f"{path} has no training metadata (training_meta / meta): cannot check its site")
    want = dict(student=student, site=f"blocks.{block}", k=k, student_step=step + 1)
    got = dict(student=tm.get("student"), site=tm.get("site"), k=(tm.get("tau") or {}).get("k"),
               student_step=tm.get("student_step", 1))
    bad = {key: (got[key], v) for key, v in want.items() if got[key] != v}
    if bad:
        raise SystemExit(f"{path} is not the adapter of this site: {bad} (file value, expected)")


def attach(model, sd: dict, block: int, scale: float = 1.0):
    """Attach the LoRA `sd` (peft names, float32) to `model` unmerged in float32, lora_B multiplied by `scale`.
    Returns {"tensors", "nonzero_lora_B"}. Adapters are left enabled (diffusers' default after add_adapter)."""
    from peft import LoraConfig
    from rediverse import data
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=data.LORA_RANK, lora_alpha=data.LORA_ALPHA, target_modules=C.lora_targets(block)))
    for n, p_ in model.named_parameters():          # float32 LoRA, as trained
        if "lora_" in n:
            p_.data = p_.data.float()
    if scale != 1.0:
        sd = {k: (v * scale if "lora_B" in k else v) for k, v in sd.items()}
    own = {n for n, _ in model.named_parameters() if "lora_" in n}
    assert set(sd) == own, (f"adapter keys differ: file-only {sorted(set(sd) - own)[:3]}, "
                            f"model-only {sorted(own - set(sd))[:3]} ({len(sd)} vs {len(own)})")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and not [k for k in missing if "lora_" in k], (unexpected[:3], missing[:3])
    nz = sum(1 for k, v in sd.items() if "lora_B" in k and float(v.abs().sum()) > 0)
    assert nz > 0, "every lora_B is zero: untrained adapter"
    model.eval().requires_grad_(False)
    return dict(tensors=len(sd), nonzero_lora_B=nz)


class Site:
    """The ReDiverse gate at student step `step` (0-based) and block `block`. Pass step_hook to the wan2x.model
    samplers; set alpha / U / s for TF (alpha None: no TF); enabled = False renders the student alone with the same
    model. finish() after every sample. `log` records (step, adapter active, TF added) of the last sample."""

    def __init__(self, model, block: int, step: int, ft: bool):
        self.model, self.block, self.step, self.ft = model, block, step, ft
        self.enabled, self.cur = True, -1
        self.U = self.s = self.alpha = None
        self.log = []
        self._hook = model.blocks[block].register_forward_hook(self._tf)
        if ft:
            model.disable_adapters()

    def _tf(self, _m, _i, out):
        if not (self.enabled and self.alpha is not None and self.cur == self.step):
            return None
        if self.log:
            self.log[-1]["tf"] = True
        return out + D.tf_offset(self.alpha, self.s, self.U).reshape(out.shape).to(out.dtype)

    def step_hook(self, kk: int):
        self.cur = kk
        on = self.ft and self.enabled and kk == self.step
        if self.ft:
            (self.model.enable_adapters if on else self.model.disable_adapters)()
        self.log.append(dict(step=kk, ft=bool(on), tf=False))

    def start(self):
        self.log = []

    def finish(self):
        self.cur = -1
        if self.ft:
            self.model.disable_adapters()


# ------------------------------------------------------------------------------------------------ file tools --
def scale_checkpoint(src: str, out: str, scale: float):
    """Copy of a training checkpoint with every lora_B multiplied by `scale` (float32); meta gains lora_B_scale and
    scaled_from."""
    ck = torch.load(src, map_location="cpu", weights_only=True)
    n = 0
    for k in ck["lora"]:
        if "lora_B" in k:
            ck["lora"][k] = ck["lora"][k] * scale
            n += 1
    ck["meta"] = dict(ck.get("meta") or {}, lora_B_scale=scale, scaled_from=os.path.basename(src))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(ck, out + ".tmp")
    os.replace(out + ".tmp", out)
    return n


def sanitize(x):
    """Training metadata without local absolute paths: in a string holding one, every token starting with "/" is
    reduced to its basename."""
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    if isinstance(x, str) and any(t.startswith("/") and t.count("/") >= 2 for t in x.split(" ")):
        return " ".join(os.path.basename(t.rstrip("/")) if t.startswith("/") else t for t in x.split(" "))
    return x


def export(src: str, out: str, name: str, paper: str = "arXiv:2611.18550"):
    """A training checkpoint (.pth) -> the release safetensors layout (tensors bit-equal, keys without ".default";
    training_meta = the checkpoint's meta with local paths reduced to basenames)."""
    from safetensors.torch import save_file
    sd, header, tm, baked = read(src)
    h = hashlib.sha256()
    with open(src, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    tensors = {release_name(k): v.contiguous() for k, v in sorted(sd.items())}
    meta = dict(format="pt", rediverse_release=name, rediverse_paper=paper, rediverse_source_sha256=h.hexdigest(),
                rediverse_baked_lora_B_scale=repr(float(baked)), step=str(header.get("step")),
                training_meta=json.dumps(sanitize(tm), sort_keys=True, default=str))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save_file(tensors, out + ".tmp", metadata=meta)
    os.replace(out + ".tmp", out)
    return len(tensors)


def main():
    ap = argparse.ArgumentParser(description="ReDiverse adapter files of the bidirectional wan2x students")
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("scale", help="training checkpoint with lora_B x --scale")
    p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    p.add_argument("--scale", type=float, required=True)
    p = sub.add_parser("export", help="training checkpoint -> release safetensors")
    p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    p.add_argument("--name", required=True, help="release name, e.g. DMAD-Wan2.1-1.3B-ReDiverse")
    a = ap.parse_args()
    if a.what == "scale":
        print(f"[scale] {scale_checkpoint(a.src, a.out, a.scale)} lora_B x {a.scale} -> {a.out}")
    else:
        print(f"[export] {export(a.src, a.out, a.name)} tensors -> {a.out}")


if __name__ == "__main__":
    main()
