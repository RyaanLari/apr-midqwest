"""Project only the pinned public validation parquet to canonical whole articles."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

SOURCE = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
FULL = "754209fae56bde49e91cfd741861530c721589e29d9d515be806863f6de69a9c"
URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
       "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet")
# Identical to audited SPEC-002-W2 source regex and blank-neighbor conditions.
TITLE = re.compile(r"^[ \t]*=[ \t]+[^=\r\n].*?[ \t]+=[ \t]*$")


def project(source, output):
    if sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Use the SHA-verified official WikiText-2 validation parquet.")
    from pyarrow.parquet import ParquetFile
    transport = ParquetFile(source).read(columns=["text"], use_threads=False).column(0).to_pylist()
    starts = [i for i, text in enumerate(transport)
              if TITLE.fullmatch(text.rstrip("\r\n")) and (i == 0 or not transport[i-1].strip())
              and i+1 < len(transport) and not transport[i+1].strip()]
    if len(starts) != 60 or any(text.strip() for text in transport[:starts[0]]):
        raise ValueError("Wrong canonical article count or nonempty unassigned transport preamble.")
    data = []
    for start, end in zip(starts, starts[1:]+[len(transport)]):
        joined = "".join(row if row.endswith("\n") else row+"\n" for row in transport[start:end])
        normalized = " ".join(unicodedata.normalize("NFC", joined).casefold().split())
        content = sha256(normalized.encode()).hexdigest()
        data.append({"document_id":f"wikitext2:dev:row{start+1}", "source_group":content,
                     "split":"validation", "text":joined})
    raw = "".join(json.dumps(row, ensure_ascii=False, separators=(",",":"))+"\n" for row in data).encode("utf8")
    if sha256(raw).hexdigest() != FULL:
        raise ValueError("Canonical whole-validation output bytes differ.")
    with output.open("xb") as handle:
        handle.write(raw)
    print(json.dumps({"source":URL,"transport_sha256":SOURCE,"output_sha256":FULL,"articles":60}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-parquet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    project(args.validation_parquet, args.output)
