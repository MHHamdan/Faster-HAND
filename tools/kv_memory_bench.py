#!/usr/bin/env python3
"""Visual K/V cache of the shared-projection model: one cache per layer vs one cache for all layers.

With the shared visual key/value projection (E4) every decoder layer projects the same visual
memory with the same weights, so its cached keys and values are the same tensors in every layer.
`GlobalAttDecoder` now points every layer at one cache holder, so they are computed and stored
once per document. This script decodes the same documents both ways in one process and records

  - the bytes held by the visual K/V caches after the document is decoded,
  - peak GPU memory of the whole read (encoder included) and of the decoding phase alone,
  - latency,
  - whether the decoded strings are identical (they must be).

"Per-layer" restores the former behaviour by giving each layer a private holder again.

  CUDA_VISIBLE_DEVICES=1 python3 tools/kv_memory_bench.py \
      --export-dir outputs/export_e4 --formatted formatted \
      --out experiments/benchmark_suite/profiling/kv_memory_bench.json
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.multipage_eval import InstrumentedRecognizer, load_split  # noqa: E402

LEVELS = ("page", "double_page", "triple_page")


class Bench(InstrumentedRecognizer):
    """Records peak memory of the decoding phase alone and the visual-cache bytes."""

    def _decode_greedy(self, pf, fsize, reduced, budget):
        torch.cuda.synchronize()
        self.encode_peak = torch.cuda.max_memory_allocated()   # encoder phase, before the reset
        torch.cuda.reset_peak_memory_stats()
        self.decode_base = torch.cuda.memory_allocated()
        out = super()._decode_greedy(pf, fsize, reduced, budget)
        torch.cuda.synchronize()
        self.decode_peak = torch.cuda.max_memory_allocated()
        self.cache_bytes = visual_cache_bytes(self.decoder)
        return out


def layers(dec):
    return [l.att for l in dec.att_decoder.decoder_layers]


def visual_cache_bytes(dec):
    seen, total = set(), 0
    for att in layers(dec):
        for t in att._mem_store.get("kv", ()):
            if t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()
    return total


def set_mode(dec, mode):
    atts = layers(dec)
    if mode == "per_layer":
        for att in atts:
            att._mem_store = {}
    else:
        shared = {}
        for att in atts:
            att._mem_store = shared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--formatted", required=True, help="directory holding READ_2016_<level>_sem_dan")
    ap.add_argument("--levels", nargs="+", default=list(LEVELS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(0)
    r = Bench.from_pretrained(os.path.abspath(a.export_dir), device="cuda", kv_cache=True)
    r.max_lines, r.max_per_line = 1000, 150
    assert len({id(att.in_proj_k) for att in layers(r.decoder)}) == 1, "not a shared-K/V model"
    n_params = sum(p.numel() for p in r.encoder.parameters()) + sum(p.numel() for p in r.decoder.parameters())
    res = {"export_dir": a.export_dir, "parameters": n_params, "split": a.split, "amp": True,
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "levels": {}}
    budgets = {"page": 3000, "double_page": 6000, "triple_page": 9000}
    for lv in a.levels:
        data = os.path.join(os.path.abspath(a.formatted), "READ_2016_%s_sem_dan" % lv)
        names, _ = load_split(data, a.split)
        names = names[:a.limit] if a.limit else names
        rows = {m: [] for m in ("per_layer", "shared")}
        raws = {m: {} for m in rows}
        for i, name in enumerate(names[:a.warmup] + names):
            img = os.path.join(data, a.split, name)
            # alternate the order of the two modes so drift in a shared GPU affects both alike
            for mode in (("per_layer", "shared") if i % 2 == 0 else ("shared", "per_layer")):
                set_mode(r.decoder, mode)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                out = r.read(img, max_tokens=budgets[lv], amp=True)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                read_peak = max(r.encode_peak, torch.cuda.max_memory_allocated())
                r.decoder.reset_mem_kv_cache()
                if i < a.warmup:
                    continue
                rows[mode].append({"name": name, "latency_s": dt, "read_peak_MiB": read_peak / 2 ** 20,
                                   "decode_peak_MiB": r.decode_peak / 2 ** 20,
                                   "decode_over_base_MiB": (r.decode_peak - r.decode_base) / 2 ** 20,
                                   "visual_cache_MiB": r.cache_bytes / 2 ** 20,
                                   "T_enc": r.last_fsize[0] * r.last_fsize[1], "tokens": out.n_tokens})
                raws[mode][name] = out.raw
        same = sum(raws["per_layer"][n] == raws["shared"][n] for n in raws["shared"])
        agg = {}
        for mode, rs in rows.items():
            agg[mode] = {k: float(np.mean([x[k] for x in rs])) for k in
                         ("latency_s", "read_peak_MiB", "decode_peak_MiB", "decode_over_base_MiB",
                          "visual_cache_MiB", "T_enc", "tokens")}
            agg[mode]["read_peak_MiB_max"] = float(max(x["read_peak_MiB"] for x in rs))
        agg["identical"] = "%d of %d" % (same, len(raws["shared"]))
        agg["latency_ratio_per_layer_over_shared"] = agg["per_layer"]["latency_s"] / agg["shared"]["latency_s"]
        res["levels"][lv] = {"aggregate": agg, "per_sample": rows}
        print(lv, json.dumps(agg, indent=1), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
