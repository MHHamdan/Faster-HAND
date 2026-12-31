"""Download the released HAND weights from the GitHub release and verify them.

    from hand_release.hub import download
    path = download("hand-read2016-page")          # -> weights/hand-read2016-page/

    python -m hand_release.hub --list
    python -m hand_release.hub hand-read2016-page [--dest weights]

Each package is a zip with the exported model (model.safetensors, config.json, charset.json,
preprocessor_config.json), the speculative draft heads where they exist, and a README with the
reported results and the CC BY 4.0 attribution. The SHA-256 of every zip is pinned below; a
download that does not match is deleted and refused.

If the repository is private, the download authenticates with GITHUB_TOKEN or GH_TOKEN, or with
the token of a logged-in GitHub CLI (`gh auth login`).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

REPO = "MHHamdan/Faster-HAND"
TAG = "v1.1.0"          # default release; a model may name its own "tag"


def _release(name):
    return "https://github.com/%s/releases/download/%s/" % (REPO, MODELS[name].get("tag", TAG))

MODELS = {
    "hand-read2016-page": {
        "sha256": "877246ec2503da82636a820d99091c9a99c234d5396b8cb8e9bc9ab8fc4f645c",
        "pages": 1, "heads": True,
        "about": "single-page model reported in the paper (READ 2016 test CER 3.55 %)",
    },
    "hand-read2016-page-compact": {
        "sha256": "c53984243256c9e90aee7aea887fd8706034a39cf31ddc81631251f58d6d7791",
        "pages": 1, "heads": True,
        "about": "compact single-page model, shared visual key/value projection (CER 4.00 %)",
    },
    "hand-read2016-double-page": {
        "sha256": "42928757e0d561343db7a7ef7452886ef002310770ea8ffa7164361728fbe9ea",
        "pages": 2, "heads": True,
        "about": "double-page adapted model (READ 2016 double-page test CER 3.60 %)",
    },
    "hand-read2016-triple-page": {
        "sha256": "1c09c18ecd3aac0a99011dee05b593832b9e4a1ec818efc2779e3c742262d58d",
        "pages": 3, "heads": False,
        "about": "triple-page adapted model (READ 2016 triple-page test CER 3.48 %)",
    },
    # One model for one, two or three pages (three training seeds). "pages" is the largest
    # page count it reads; "variable_pages" marks that it reads every count up to it.
    "hand-read2016-mixed-page-s0": {
        "sha256": "274fdde88197cd96c8b0ae0c99832f24e93a33f00a6eb35f149b05ac60e9dbcc",
        "pages": 3, "variable_pages": True, "heads": False, "tag": "v1.2.0",
        "about": "mixed-page model, seed 0: reads 1-3 pages (test CER 3.55 / 3.58 / 3.79 %)",
    },
    "hand-read2016-mixed-page-s1": {
        "sha256": "e8b78f461ae01ee564a2dc05c27164fa78763d6684f52d2871f98a0c56822714",
        "pages": 3, "variable_pages": True, "heads": False, "tag": "v1.2.0",
        "about": "mixed-page model, seed 1 (lowest validation CER): reads 1-3 pages (test CER 3.23 / 3.62 / 3.59 %)",
    },
    "hand-read2016-mixed-page-s2": {
        "sha256": "25dfda6ad8500752f53ffbf8a302fb8261e4e7619752490973b7dd625fa347f3",
        "pages": 3, "variable_pages": True, "heads": False, "tag": "v1.2.0",
        "about": "mixed-page model, seed 2: reads 1-3 pages (test CER 3.54 / 3.70 / 3.62 %)",
    },
}

DEFAULT_DEST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            "weights")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _token():
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok
    try:
        out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _fetch(name, out_path):
    """Public download first; if GitHub answers 404 (private repository), use the API with a token."""
    url = _release(name) + name + ".zip"
    try:
        with urllib.request.urlopen(url) as r, open(out_path, "wb") as f:
            shutil.copyfileobj(r, f)
        return
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    tok = _token()
    if not tok:
        raise RuntimeError("%s is not publicly downloadable. If the repository is private, set "
                           "GITHUB_TOKEN or log in with `gh auth login` and retry." % url)
    hdr = {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"}
    tag = MODELS[name].get("tag", TAG)
    api = "https://api.github.com/repos/%s/releases/tags/%s" % (REPO, tag)
    with urllib.request.urlopen(urllib.request.Request(api, headers=hdr)) as r:
        assets = {a["name"]: a["url"] for a in json.load(r)["assets"]}
    if name + ".zip" not in assets:
        raise RuntimeError("release %s has no asset %s.zip" % (tag, name))
    req = urllib.request.Request(assets[name + ".zip"],
                                 headers=dict(hdr, Accept="application/octet-stream"))
    with urllib.request.urlopen(req) as r, open(out_path, "wb") as f:
        shutil.copyfileobj(r, f)


def download(name, dest=DEFAULT_DEST, force=False):
    """Return the directory holding the extracted model, downloading it if needed."""
    if name not in MODELS:
        raise KeyError("unknown model %r; choose one of %s" % (name, ", ".join(MODELS)))
    target = os.path.join(dest, name)
    if os.path.isfile(os.path.join(target, "model.safetensors")) and not force:
        return target
    os.makedirs(dest, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=dest)
    os.close(fd)
    try:
        print("downloading %s%s.zip" % (_release(name), name), file=sys.stderr)
        _fetch(name, tmp)
        got = _sha256(tmp)
        if got != MODELS[name]["sha256"]:
            raise RuntimeError("checksum mismatch for %s: expected %s, got %s"
                               % (name, MODELS[name]["sha256"], got))
        with zipfile.ZipFile(tmp) as z:
            for member in z.namelist():
                if not member.startswith(name + "/") or ".." in member:
                    raise RuntimeError("unexpected path in archive: %s" % member)
            z.extractall(dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="model to download")
    ap.add_argument("--dest", default=DEFAULT_DEST)
    ap.add_argument("--force", action="store_true", help="download again even if present")
    ap.add_argument("--list", action="store_true", help="list the released models")
    a = ap.parse_args()
    if a.list or not a.name:
        for k, v in MODELS.items():
            print("%-28s %s" % (k, v["about"]))
        return
    print(download(a.name, a.dest, a.force))


if __name__ == "__main__":
    main()
