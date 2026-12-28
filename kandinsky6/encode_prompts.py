"""Text contexts of Kandinsky 6.0, shared by teacher and student (Qwen2.5-VL in bf16 + CLIP in float32, batch 1).

  python -m kandinsky6.encode_prompts --set neg,dev,probe,train[,vbench]

  neg     the teacher's default negative prompt                 -> data/kandinsky6-pdd/ctx/neg.pt
  dev     the six VBench development prompts (config.DEV_PROMPTS) -> ctx/vbench/v{idx:03d}.pt
  vbench  all 300 VBench prompts, or --prompt-ids               -> ctx/vbench/v{idx:03d}.pt
  probe   the 20 GenEval prompts of prompts/probe_video20.txt   -> ctx/probe/v{idx:03d}.pt
  train   training captions 0..49 (config.BANK_CAPTIONS)        -> ctx/train/v{ci:03d}.pt
Existing files are kept. 7.4 MB per context; 16.5 GB of GPU memory.
"""
from __future__ import annotations

import argparse
import os

from kandinsky6 import config as C
from kandinsky6 import model as M
from rediverse import data as D

PROBE_PROMPTS = os.path.join(D.PROMPTS_DIR, "probe_video20.txt")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="neg,dev", help="comma list of neg, dev, vbench, probe, train")
    ap.add_argument("--prompt-ids", default=None, help="VBench prompt indices for the set vbench (default: all 300)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    sets = a.set.split(",")
    assert not set(sets) - {"neg", "dev", "vbench", "probe", "train"}, a.set
    todo = {}
    if "neg" in sets:
        todo["neg", None] = M.negative_prompt()
    if "dev" in sets or "vbench" in sets:
        texts = D.read_prompts(D.VBENCH_300)
        ids = list(C.DEV_PROMPTS) if "dev" in sets else []
        if "vbench" in sets:
            ids += D.parse_ids(a.prompt_ids) if a.prompt_ids else range(len(texts))
        todo.update({("vbench", i): texts[i] for i in ids})
    if "probe" in sets:
        texts = D.read_prompts(D.GENEVAL_553)
        todo.update({("probe", i): texts[i] for i in D.parse_ids(PROBE_PROMPTS)})
    if "train" in sets:
        todo.update({("train", ci): text for ci, text in enumerate(D.captions()[:C.BANK_CAPTIONS])})
    todo = {k: t for k, t in todo.items() if not os.path.exists(C.ctx_path(*k))}
    print(f"[encode] {len(todo)} contexts to write on {M.check_gpu(a.device)}", flush=True)
    if not todo:
        return
    M.plain_backend()
    enc = M.load_text_encoder(a.device)
    for (kind, idx), text in todo.items():
        d = M.encode_text(enc, text, idx)
        M.save_atomic(d, C.ctx_path(kind, idx))
        print(f"[encode] {kind} {'' if idx is None else idx}: {int(d['mask'].sum())} tokens", flush=True)


if __name__ == "__main__":
    main()
