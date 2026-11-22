"""Read public QRKD sources as data and verify selected MerLin files against Git blobs."""
import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import urllib.error
import urllib.request
from pathlib import Path


PIN = "f61fb9a3839f219aaee3ec7b63dad9176b5fcfd0"
REPO = "merlinquantum/reproduced_papers"
TREE = "9b095bbf47000c0761951829c2a2c0cab0b6cdbd"
API = f"https://api.github.com/repos/{REPO}"
RAW = f"https://raw.githubusercontent.com/{REPO}/{PIN}/papers/QRKD"
PAPERS = {
    "arxiv_v1.html": "https://arxiv.org/html/2508.13054v1",
    "openreview_revision.pdf": "https://openreview.net/pdf/bc5f6bd8a38eff58202267a3b25945d11244ef43.pdf",
    "openreview_forum.json": "https://api2.openreview.net/notes?id=SZZPszqRiU",
    "pmlr.html": "https://proceedings.mlr.press/v322/liu26b.html",
    "pmlr.pdf": "https://raw.githubusercontent.com/mlresearch/v322/main/assets/liu26b/liu26b.pdf",
}


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def collect(out):
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"task": "SRC-001", "question": "A01", "evidence": "static observation",
                "started_utc": utc(), "commit": git("rev-parse", "HEAD"),
                "dirty": git("status", "--porcelain"), "platform": platform.platform(),
                "python": platform.python_version(), "merlin_commit": PIN, "entries": []}

    def retrieve(name, url, blob=None):
        row = {"path": name, "url": url, "retrieved_utc": utc()}
        manifest["entries"].append(row)
        request = urllib.request.Request(url, headers={"User-Agent": "QRKD-source-audit/1"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read()
                row.update(status=response.status, final_url=response.geturl(),
                           content_type=response.headers.get_content_type())
        except urllib.error.HTTPError as err:
            row.update(status=err.code, final_url=err.geturl(), error=str(err))
            return None
        except (OSError, TimeoutError) as err:
            row["error"] = str(err)
            return None
        if name.endswith(".pdf") and not data.startswith(b"%PDF-"):
            name += ".response"
            row.update(path=name, error="Response lacks a PDF signature")
        if blob:
            observed = hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
            if blob != observed:
                raise ValueError(f"{name} blob {observed} != {blob}")
            row["git_blob_oid"] = observed
        file = out / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        row.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        return data

    commit = json.loads(retrieve("commit.json", f"{API}/commits/{PIN}"))
    if commit["sha"] != PIN:
        raise ValueError("Unexpected commit")
    root = json.loads(retrieve("root-tree.json", f"{API}/git/trees/{commit['commit']['tree']['sha']}?recursive=1"))
    if root["truncated"] or (TREE, "papers/QRKD") not in [(e["sha"], e["path"]) for e in root["tree"]]:
        raise ValueError("QRKD tree not verified in pinned commit")
    tree = json.loads(retrieve("qrkd-tree.json", f"{API}/git/trees/{TREE}?recursive=1"))
    if tree["truncated"] or tree["sha"] != TREE:
        raise ValueError("Incomplete QRKD tree")
    for item in tree["tree"]:
        path = item["path"]
        if item["type"] != "blob" or not path.endswith((".md", ".json", ".txt", ".py", ".sh", ".ipynb")):
            continue
        if Path(path).is_absolute() or ".." in Path(path).parts or ":" in path:
            raise ValueError("Unexpected upstream path")
        retrieve("merlin/" + path, RAW + "/" + path, item["sha"])
    for name, url in PAPERS.items():
        retrieve(name, url)
    manifest["ended_utc"] = utc()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(len(manifest["entries"]), "source records:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_artifact_dir", type=Path)
    collect(parser.parse_args().new_artifact_dir)
