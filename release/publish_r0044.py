"""Publish R-0044 ("Thetha Nguni v2") to Hugging Face as Ntlakanipho/thetha-nguni-medium.

  python release/publish_r0044.py --dry-run   # verify local files, upload nothing
  python release/publish_r0044.py             # create repo if needed, upload weights + ct2-int8 + README.md, tag R-0044

Uses the cached `hf auth login` token. Uploads:
- Full transformers weights from data/models/R-0044/ (minus training_args.bin & COMPLETE) + tokenizer.json
- Ready-to-run 8-bit CTranslate2 copy in ct2-int8/ from data/models/R-0044-int8/
- Model card from release/model-card-nguni.md as README.md
"""
import argparse
import os

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

ap = argparse.ArgumentParser()
ap.add_argument("--repo-name", default="thetha-nguni-medium")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

api = HfApi()
user = api.whoami()["name"]
repo = f"{user}/{a.repo_name}"

files = {}  # repo path -> local path
top = os.path.join(DATA, "models", "R-0044")
for f in sorted(os.listdir(top)):
    if f not in ("training_args.bin", "COMPLETE"):
        files[f] = os.path.join(top, f)

ct2 = os.path.join(DATA, "models", "R-0044-int8")
files["tokenizer.json"] = os.path.join(ct2, "tokenizer.json")
for f in sorted(os.listdir(ct2)):
    if f != "COMPLETE":
        files[f"ct2-int8/{f}"] = os.path.join(ct2, f)

card_path = os.path.join(ROOT, "release", "model-card-nguni.md")
card = open(card_path, encoding="utf-8").read()

for path, local in files.items():
    assert os.path.isfile(local), f"missing: {local}"

total_mb = sum(os.path.getsize(p) for p in files.values()) / 1e6
print(f"target repo: {repo} | {len(files)} files ({total_mb:.1f} MB) + README.md")
if a.dry_run:
    for p in sorted(files):
        print(f"  {p} ({os.path.getsize(files[p]) / 1e6:.2f} MB)")
    print("dry run: nothing uploaded")
    raise SystemExit

api.create_repo(repo_id=repo, repo_type="model", exist_ok=True, private=False)
ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=l) for p, l in files.items()]
ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8")))
info = api.create_commit(
    repo_id=repo,
    repo_type="model",
    operations=ops,
    commit_message="R-0044: Thetha Nguni v2 (589.4 h unified isiXhosa + isiZulu + SA English)",
)
tags = {t.name for t in api.list_repo_refs(repo, repo_type="model").tags}
if "R-0044" not in tags:
    api.create_tag(
        repo_id=repo,
        repo_type="model",
        tag="R-0044",
        revision=info.oid,
        tag_message="Thetha Nguni v2 (R-0044): clean sweep across isiXhosa, isiZulu & SA English",
    )
print(f"PUBLISHED https://huggingface.co/{repo} @ {info.oid} (tag R-0044)")
