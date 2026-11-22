"""Acquire the revision-pinned public GPT-2 safetensors checkpoint."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


MODEL_ID = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
BASE = f"https://huggingface.co/{MODEL_ID}"
RESOLVE = f"{BASE}/resolve/{REVISION}"
POINTER = f"{BASE}/raw/{REVISION}/model.safetensors"
EXPECTED_WEIGHT_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
EXPECTED_WEIGHT_BYTES = 548_105_171
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def write_json(path, record):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def identity(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def fetch(url, path, byte_cap, *, download=False):
    started = time.monotonic()
    request = Request(
        url + ("?download=true" if download else ""),
        headers={"User-Agent": "QRKD-public-model-audit/1.0"},
    )
    record = {"origin": url, "download_parameter": download, "utc_started": utc_now()}
    try:
        with urlopen(request, timeout=55) as response:
            record.update(
                status=response.status,
                final_host=urlsplit(response.geturl()).hostname,
                content_type=response.headers.get("Content-Type"),
            )
            if response.status != 200:
                raise ValueError("Expected a complete HTTP 200 response")
            declared_size = response.headers.get("Content-Length")
            if declared_size and int(declared_size) > byte_cap:
                raise ValueError("Declared Content-Length exceeds expected file cap")
            remaining = byte_cap
            with path.open("xb") as stream:
                while chunk := response.read(1024 * 1024):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Response exceeds expected file cap")
                    stream.write(chunk)
        record.update(complete=True, **identity(path))
    except HTTPError as error:
        record.update(status=error.code, failure=f"HTTP {error.code}", final_host=urlsplit(error.geturl()).hostname)
    except URLError as error:
        record.update(failure=type(error.reason).__name__)
    except (OSError, ValueError) as error:
        record.update(failure=type(error).__name__, detail=str(error))
    if not record.get("complete") and path.exists():
        record["partial"] = identity(path)
    record["elapsed_seconds"] = time.monotonic() - started
    return record


def validate_pointer(path):
    text = path.read_text(encoding="ascii")
    pointer = re.fullmatch(
        r"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n?", text,
    )
    if pointer is None or pointer[1] != EXPECTED_WEIGHT_SHA256 or int(pointer[2]) != EXPECTED_WEIGHT_BYTES:
        raise ValueError("Public LFS pointer does not match the recorded checkpoint identity")


def copy_tokenizer(dataset_artifact, model):
    manifest = json.loads((dataset_artifact / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = manifest["tokenizer"]
    if tokenizer["id"] != MODEL_ID or tokenizer["revision"] != REVISION:
        raise ValueError("The tokenizer packet uses another model or revision")
    folder = dataset_artifact / "prepared" / tokenizer["directory"]
    copied = {}
    for name in TOKENIZER_FILES:
        target = model / name
        shutil.copyfile(folder / name, target)
        copied[name] = {"origin": f"{RESOLVE}/{name}", **identity(target)}
        if {key: copied[name][key] for key in ("bytes", "sha256")} != tokenizer["tokenizer_files"][name]:
            raise ValueError(f"Tokenizer hash mismatch: {name}")
    return copied


def acquire(output, dataset_artifact):
    info = {
        "model_id": MODEL_ID, "revision": REVISION, "started_at": utc_now(),
        "task_id": "SPEC-002", "question_id": "A04", "phase": "public_checkpoint_acquisition",
        "origin_license": "MIT as labeled at the pinned distribution",
        "run_id": output.name, "pid": os.getpid(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty_status": subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() or None,
        "dataset_artifact": {"run_id": dataset_artifact.name,
                             "manifest": identity(dataset_artifact / "manifest.json")},
        "pointer_url": POINTER,
        "expected_lfs": {"bytes": EXPECTED_WEIGHT_BYTES, "sha256": EXPECTED_WEIGHT_SHA256},
        "transfers": {},
    }
    model = output / "model"
    model.mkdir()
    transfers = info["transfers"]
    try:
        transfers["pointer"] = fetch(POINTER, output / "model.safetensors.lfs", 4096)
        if not transfers["pointer"].get("complete"):
            raise ValueError("Cannot obtain official LFS pointer")
        validate_pointer(output / "model.safetensors.lfs")
        for filename in ("config.json", "generation_config.json"):
            transfers[filename] = fetch(f"{RESOLVE}/{filename}", model / filename, 16_384)
            if not transfers[filename].get("complete"):
                raise ValueError(f"Unable to download {filename}")
            json.loads((model / filename).read_bytes())
        transfers["tokenizer_local_verified_copy"] = copy_tokenizer(dataset_artifact, model)
        destination = model / "model.safetensors"
        for attempt, download in enumerate((False, True), start=1):
            partial = output / f"weights-attempt-{attempt}.partial"
            result = fetch(f"{RESOLVE}/model.safetensors", partial, EXPECTED_WEIGHT_BYTES, download=download)
            transfers[f"weights_attempt_{attempt}"] = result
            actual = {key: result.get(key) for key in ("bytes", "sha256")}
            result["verified"] = actual == info["expected_lfs"]
            print(f"Attempt {attempt} weight download status {result.get('status')}, verified {result['verified']}",
                  flush=True)
            if result["verified"]:
                partial.rename(destination)
                break
        if not destination.is_file():
            raise ValueError("Checkpoint bytes did not verify in the two allowed attempts")
        info["files"] = {path.name: identity(path) for path in sorted(model.iterdir())}
        info["status"] = "verified"
    except (ValueError, OSError) as error:
        info.update(status="failed", failure=f"{type(error).__name__}: {error}")
        print(info["failure"], flush=True)
    finally:
        info["finished_at"] = utc_now()
        write_json(output / "acquisition.json", info)
    return 0 if info["status"] == "verified" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--language-artifact", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    raise SystemExit(acquire(output, args.language_artifact.resolve()))
