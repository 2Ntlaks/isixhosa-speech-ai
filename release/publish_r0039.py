"""Ship R-0039 as the new whisper-small-isixhosa (model + browser demo upgrade). Uses HF_TOKEN / `hf auth login`.

  python release/publish_r0039.py --dry-run   # list what would change, upload nothing
  python release/publish_r0039.py             # ensure R-0027 tag exists, upload R-0039, tag R-0039

One commit replaces the repo files with R-0039's: transformers weights at the top (data/models/R-0039, minus
training_args.bin and COMPLETE), tokenizer.json (from data/onnx/R-0039), ct2-int8/ (data/models/R-0039-int8,
minus COMPLETE), onnx/ (encoder_model_quantized.onnx + decoder_model_merged_quantized.onnx from data/onnx/R-0039),
and the card release/model-card-small.md. Previous models stay reachable via revision="R-0027" and revision="R-0007".
"""
import argparse
import os

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
R0027_SHA = "24d2a1e1edacb383e32b775f7dfc020a85816158"
SPACE_URL = "https://ntlakanipho-thetha.static.hf.space/index.html"

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

api = HfApi()
user = api.whoami()["name"]
repo = f"{user}/whisper-small-isixhosa"

files = {}  # repo path -> local path
top = os.path.join(DATA, "models", "R-0039")
for f in sorted(os.listdir(top)):
    if f not in ("training_args.bin", "COMPLETE"):
        files[f] = os.path.join(top, f)
files["tokenizer.json"] = os.path.join(DATA, "onnx", "R-0039", "tokenizer.json")
ct2 = os.path.join(DATA, "models", "R-0039-int8")
for f in sorted(os.listdir(ct2)):
    if f != "COMPLETE":
        files[f"ct2-int8/{f}"] = os.path.join(ct2, f)
for f in ("encoder_model_quantized.onnx", "decoder_model_merged_quantized.onnx"):
    files[f"onnx/{f}"] = os.path.join(DATA, "onnx", "R-0039", f)
card = open(os.path.join(ROOT, "release", "model-card-small.md"), encoding="utf-8").read()
card = card.replace("{HF_USER}", user).replace("{SPACE_URL}", SPACE_URL)

head = api.model_info(repo).sha
existing = set(api.list_repo_files(repo))
tags = {t.name for t in api.list_repo_refs(repo).tags}
stale = sorted(existing - set(files) - {"README.md", ".gitattributes"})
print(
    f"repo {repo} at {head}: {len(files)} files to upload "
    f"({sum(os.path.getsize(p) for p in files.values()) / 1e6:.0f} MB) + README.md"
)
print("files on the Hub not replaced (left as they are):", stale or "none")
print("tags now:", sorted(tags))
for path, local in files.items():
    assert os.path.isfile(local), local
assert head == R0027_SHA or "R-0027" in tags, f"main is {head}, not R-0027 ({R0027_SHA}): stop and look"
assert not stale, f"unexpected files on Hub not in R-0039 upload set: {stale}"
if a.dry_run:
    print("dry run: nothing uploaded")
    raise SystemExit
if "R-0027" not in tags:
    api.create_tag(
        repo,
        tag="R-0027",
        revision=R0027_SHA,
        tag_message="whisper-small + Swivuriso 245 h (R-0027), before R-0039 fixed recipe",
    )
    print("tagged the previous version R-0027")
ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=l) for p, l in files.items()]
ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8")))
info = api.create_commit(
    repo,
    operations=ops,
    commit_message="R-0039: retrained on 309.7 h with the fixed recipe (9000 steps, SpecAugment)",
)
api.create_tag(
    repo,
    tag="R-0039",
    revision=info.oid,
    tag_message="whisper-small, R-0035 data & fixed recipe (R-0039, verified in R-0040)",
)
print("uploaded and tagged R-0039:", info.commit_url)
