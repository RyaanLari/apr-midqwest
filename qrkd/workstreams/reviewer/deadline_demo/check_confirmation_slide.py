"""Verify the revised presentation against the signed full eleven-pair evidence."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile
from xml.etree import ElementTree as ET
from PIL import Image

here=Path(__file__).resolve().parent
source=here.parents[2]
original="05aa388b72cb600ac4ea96415d300bd709396e6d"
signed="a1fcbded91573805b291fc44ea1449108f4e83a0"
file_prefix="reports/demo/"

def blob(ref,name):
    return subprocess.check_output(["git","show",ref+":"+name])

def sha(b):
    return hashlib.sha256(b).hexdigest()

def slide_text(z,k):
    root=ET.fromstring(z.read(f"ppt/slides/slide{k}.xml"))
    return " ".join(t.text or "" for t in root.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t"))

def verify(revision):
    assert revision!=original
    truth=json.loads(blob(signed,"workstreams/reviewer/language_small_effect/CONFIRMATION_REVIEW.json"))
    data={k:blob(revision,file_prefix+k) for k in ("QRKD_DEMO.pptx","QRKD_DEMO.pdf","SPEAKER_NOTES.md")}
    old=zipfile.ZipFile(io.BytesIO(blob(original,file_prefix+"QRKD_DEMO.pptx")))
    new=zipfile.ZipFile(io.BytesIO(data["QRKD_DEMO.pptx"]))
    assert len([n for n in new.namelist() if re.fullmatch(r"ppt/slides/slide\d+.xml",n)])==3
    tx=slide_text(new,1)
    assert all(str(s) in tx for s in [1109163036,1459189960,727107642,316038080,2099614974,1804123049,1033900495,952968632])
    assert "pending" not in tx.lower() and "11" in tx
    # Require the reported mean and interval to round the registered result; all positive/negative signs matter.
    normal=tx.replace("−","-").replace("–","-").replace("‐","-")
    numbers=[v for v in re.findall(r"[+-]?0?\.\d+",normal)]
    checked=[]
    for true in [truth["primary"]["paired_mean"],*truth["primary"]["ci95"]]:
        matches=[s for s in numbers if len(s.split(".")[1])>=6 and abs(float(s)-true)<=.501*10**(-len(s.split(".")[1]))]
        assert matches, f"Missing or incorrect signed confirmation number {true}"
        checked.append(matches)
    previous=[" ".join(slide_text(old,i).split()) for i in (2,3)]
    now=[" ".join(slide_text(new,i).split()) for i in (2,3)]
    tmp=source/"artifacts"/"deadline-demo-confirmation"/revision[:12]
    tmp.mkdir(parents=True,exist_ok=True)
    pdf=tmp/"QRKD_DEMO.pdf"; pdf.write_bytes(data["QRKD_DEMO.pdf"])
    pdf_tool=r"C:\Users\Ryaan\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\bin\pdftoppm.exe"
    subprocess.run([pdf_tool,"-r","110","-png",str(pdf),str(tmp/"page")],check=True,capture_output=True)
    renders=[]
    for i in (1,2,3):
        rgb=Image.open(tmp/f"page-{i}.png").convert("RGB")
        assert rgb.size==(1467,825)
        former=source/"artifacts"/"deadline-demo-review"/f"reviewed-{i}.png"
        same=former.exists() and rgb.tobytes()==Image.open(former).convert("RGB").tobytes()
        renders.append({"slide":i,"pixel_rgb_sha256":sha(rgb.tobytes()),"pixel_identical_to_original_render":same})
    notes=data["SPEAKER_NOTES.md"].decode()
    assert "confirmation" in notes.lower()
    return {"decision":"reviewed_complete_confirmation_deck","reviewer_id":"01a20188-c71a-7c51-9938-ddccdca93cd0","original_pilot_deck":original,"updated_deck_source":revision,"independent_scientific_reference":signed,"reviewed_files_sha256":{k:sha(b) for k,b in data.items()},"slide_one_printed_mean_and_ci_matches":checked,"unchanged_slide_2_and_3_text":[a==b for a,b in zip(previous,now)],"updated_slide_text":tx,"fresh_pdf_renders":renders,"scientific_scope":"Eight variance-pilot pairs remain descriptive, and 11 disjoint confirmation pairs support the registered seed interval on the fixed tape and evaluation panel."}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("revision");parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=verify(args.revision)
    args.output.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(result["reviewed_files_sha256"]))
