#!/usr/bin/env python3
"""Package an exported model directory as a release zip with a fixed layout and fixed timestamps.

    python release/tools/package_model.py --export weights/hand-read2016-mixed-page-s1 \
        --name hand-read2016-mixed-page-s1 --card release/model_cards/hand-read2016-mixed-page-s1.md \
        --out dist/

The archive holds `<name>/{README.md, charset.json, config.json, model.safetensors,
preprocessor_config.json[, spec_heads_m5.json, spec_heads_m5.safetensors]}`, the layout that
release/hand_release/hub.py extracts and checks. Member order and timestamps are fixed, so the
same inputs always give the same bytes and the same SHA-256; the digest is printed for hub.py.
"""
import argparse
import hashlib
import os
import zipfile

REQUIRED = ("charset.json", "config.json", "model.safetensors", "preprocessor_config.json")
OPTIONAL = ("spec_heads_m5.json", "spec_heads_m5.safetensors")
STAMP = (2026, 12, 30, 0, 0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="directory written by export_release_checkpoint.py")
    ap.add_argument("--name", required=True)
    ap.add_argument("--card", required=True, help="Markdown file stored as <name>/README.md")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    missing = [f for f in REQUIRED if not os.path.isfile(os.path.join(a.export, f))]
    if missing:
        raise SystemExit("export directory lacks %s" % ", ".join(missing))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, a.name + ".zip")
    files = [("README.md", a.card)] + [(f, os.path.join(a.export, f)) for f in REQUIRED + OPTIONAL
                                       if os.path.isfile(os.path.join(a.export, f))]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, src in sorted(files):
            info = zipfile.ZipInfo("%s/%s" % (a.name, arc), date_time=STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(src, "rb") as f:
                z.writestr(info, f.read())
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print("%s  %s  (%d bytes)" % (h, os.path.basename(path), os.path.getsize(path)))


if __name__ == "__main__":
    main()
