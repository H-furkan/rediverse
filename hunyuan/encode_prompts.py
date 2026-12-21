"""Text contexts with the pipeline's own encode_prompt (Qwen2.5-VL-7B hidden_states[-3], crop 108, + ByT5 glyph).

  python -m hunyuan.encode_prompts --set dev,neg,probe,train      # --set vbench: all 300 VBench prompts
Writes data/hunyuan15/ctx/{vbench/v###.pt, neg.pt, probe/g###.pt, train/p1####.pt}; existing files are kept.
The training captions come from prompts/train_captions.txt (python prompts/download_train_captions.py).
"""
from __future__ import annotations

import argparse
import os

import torch

from hunyuan import config as C
from hunyuan import model as M
from rediverse import data as D


def jobs(sets):
    vb = D.read_prompts(D.VBENCH_300)
    out = []
    for s in sets:
        if s == "dev":
            out += [(C.ctx_path("vbench", i), vb[i]) for i in C.DEV_PROMPTS]
        elif s == "vbench":
            out += [(C.ctx_path("vbench", i), t) for i, t in enumerate(vb)]
        elif s == "neg":
            out.append((C.ctx_path("neg"), C.NEG_PROMPT))
        elif s == "probe":
            ge = D.read_prompts(D.GENEVAL_553)
            ids = D.parse_ids(os.path.join(D.PROMPTS_DIR, "probe_video20.txt"))
            out += [(C.ctx_path("probe", i), ge[i]) for i in ids]
        elif s == "train":
            out += [(C.ctx_path("train", ci), t) for ci, t in enumerate(D.captions())]
        else:
            raise ValueError(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="dev,neg,probe,train")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    todo = [(p, t) for p, t in jobs(a.set.split(",")) if not os.path.exists(p)]
    print(f"[encode] {len(todo)} contexts to write", flush=True)
    if not todo:
        return
    pipe = M.text_pipeline(a.device)
    for p, t in todo:
        d = M.embed(pipe, t, a.device)
        d["code"] = M.code_hash()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(d, p + ".tmp"); os.replace(p + ".tmp", p)
        print(f"[encode] {os.path.relpath(p, C.data_dir())}: {d['n_tokens']} tokens, glyph {d['n_glyph']} {t[:50]!r}",
              flush=True)


if __name__ == "__main__":
    main()
