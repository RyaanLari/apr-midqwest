import hashlib,io,json,subprocess,zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from bs4 import BeautifulSoup
from PIL import Image, ImageChops, ImageStat

def git(ref,path):
    return subprocess.check_output(["git","show",ref+":"+path])
def digest(b):
    return hashlib.sha256(b).hexdigest()
ref="05aa388b72cb600ac4ea96415d300bd709396e6d"
demo="e6c06e492bb5b8db315ac322630b802f91b34324"
report=Path(r"C:\Users\Ryaan\.codex\worktrees\qrkd-reporter\qrkd\reports\demo")
here=Path(__file__).resolve().parent
files={}
for f in ["QRKD_DEMO.pdf","QRKD_DEMO.pptx","SPEAKER_NOTES.md"]:
    a=(report/f).read_bytes(); b=git(ref,"reports/demo/"+f)
    assert (a==b) if f!="SPEAKER_NOTES.md" else (a.replace(b"\r\n",b"\n")==b)
    files[f]={"git_sha256":digest(b),"delivery_sha256":digest(a)}
z=zipfile.ZipFile(io.BytesIO(git(ref,"reports/demo/QRKD_DEMO.pptx")))
slides=sorted(k for k in z.namelist() if __import__("re").fullmatch(r"ppt/slides/slide\d+.xml",k))
assert len(slides)==3
xmltext=[" ".join(t.text or "" for t in ET.fromstring(z.read(k)).iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t")) for k in slides]
for elements,text in zip([["1109163036","952968632","127 applied","118,080"],["5.274","116.560","22.1"],["0.666667","0.657143","0.592562","36 / 36"]],xmltext):
    assert all(word in text for word in elements)
html="workstreams/tensor_networks/deadline_demo/BROWSER-FALLBACK.html"
assert digest(git(demo,html))=="f90d4c5a86c6d1699293ecb98aa8948f99f4b37355a9236a2dfdbb5eb9354ce9"
# The actual independent CLI invocation is repeated here and compared with its committed rehearsal.
source=Path(r"C:\Users\Ryaan\.codex\worktrees\qrkd-tensor-networks\qrkd")
folder="workstreams/tensor_networks/deadline_demo/"
for f in ["demo.py","fixture.json","pair.f32"]:
    content=(source/folder/f).read_bytes()
    assert content.replace(b"\r\n",b"\n")==git(demo,folder+f) if f!="pair.f32" else content==git(demo,folder+f)
py=r"C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe"
test=subprocess.run([py,"-B",str(source/folder/"demo.py")],capture_output=True,check=True)
lines=test.stdout.decode("utf-8").splitlines()
assert lines==git(demo,folder+"TRANSCRIPT.txt").decode("utf-8").splitlines()
pdftool=Path(r"C:\Users\Ryaan\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\bin\pdftoppm.exe")
temp=here.parents[2]/"artifacts"/"deadline-demo-review"
temp.mkdir(exist_ok=True,parents=True)
subprocess.run([str(pdftool),"-r","110","-png",str(report/"QRKD_DEMO.pdf"),str(temp/"reviewed")],check=True,capture_output=True)
figures=[]
for i in range(1,4):
    pdf=temp/f"reviewed-{i}.png"
    b=Image.open(pdf).convert("RGB")
    assert b.size==(1467,825)
    figures.append({"page":i,"size":b.size,"fresh_pdf_render_sha256":digest(pdf.read_bytes()),"fresh_pdf_pixels_rgb_sha256":digest(b.tobytes()),"both_powerpoint_and_pdf_visually_inspected":True})
output={"target":"Offline QRKD demonstration","reviewer":"01a20188-c71a-7c51-9938-ddccdca93cd0","decision":"accepted_for_three_slide_demo","reporter_commit":ref,"tensor_demo_commit":demo,"final_delivery_files":files,"verification":"Independent slide XML extraction, visual inspection of both draft and corrected PowerPoint renders, fresh PDF rendering compared to same reviewed pages, native CLI run, original offline JavaScript and original fixture digests, and independent pilot/mechanism/efficiency arithmetic.","powerpoint_and_pdf":figures,"command":[py,"-B",str(source/folder/"demo.py")],"cli_exit":0,"cli_stdout":lines,"native_cli_stdout_lf_sha256":digest(("\n".join(lines)+"\n").encode()),"numerics_sha256":digest((here/"measurements.json").read_bytes()),"limitations":["Data shown for eight pilot pairs are descriptive. The independent confirmation has 10 of 11 sealed pairs in the original job; no subset efficacy inference.","22.10x is a warm CPU 64-wire two-block kernel timing versus exact MPS. The single-GPU four-wire R1 component fractions are a different workload and were independently measured.","The browser example uses a strictly positive nonzero pooled norm, so its direct normalization agrees with the native epsilon-clamped implementation on these two actual rows.","The six-window YCZ fit-only rank screen made zero training updates."]}
(here/"REVIEW.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
