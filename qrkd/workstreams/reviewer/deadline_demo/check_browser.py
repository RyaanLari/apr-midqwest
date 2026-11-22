"""Open the portable local file in a clean headless browser and verify the default screen."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from bs4 import BeautifulSoup

here=Path(__file__).resolve().parent
repo=here.parents[2]
edge=Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
page=Path(r"C:\Users\Ryaan\Desktop\qrkd\workstreams\tensor_networks\deadline_demo\BROWSER-FALLBACK.html")
file_hash=hashlib.sha256(page.read_bytes()).hexdigest()
assert file_hash=="f90d4c5a86c6d1699293ecb98aa8948f99f4b37355a9236a2dfdbb5eb9354ce9"
parent=repo/"artifacts"/"deadline-demo-review"
parent.mkdir(parents=True,exist_ok=True)
profile=tempfile.mkdtemp(dir=parent,prefix="headless-edge-")
exe=[str(edge),"--headless","--disable-gpu","--no-first-run","--disable-sync","--disable-background-networking","--user-data-dir="+profile,"--dump-dom",page.as_uri()]
proc=subprocess.run(exe,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=48)
doc=BeautifulSoup(proc.stdout,"html.parser")
values={id_:doc.select_one("#"+id_).get_text(strip=True) for id_ in ["dense","exact","error","verdict"]}
assert proc.returncode==0 and doc.select_one("#chain").has_attr("checked")
assert values["dense"]==values["exact"]=="0.327230674785" and 0<float(values["error"])<1e-12 and "agree" in values["verdict"]
numeric=subprocess.check_output(["git","show","cfb9cdd15cc72b779c18bec04d7a27f23b05db9b:workstreams/reviewer/deadline_demo/measurements.json"])
out={"target":"real default screen of self-contained offline demo","reviewer_id":"01a20188-c71a-7c51-9938-ddccdca93cd0","html_sha256":file_hash,"browser":str(edge),"local_file_scheme":"file","forced_gpu":False,"exit_code":proc.returncode,"default_shared_cnot_chain":True,"visible":values,"git_blob_numeric_evidence_sha256":hashlib.sha256(numeric).hexdigest(),"historical_local_CRLF_numeric_evidence_sha256":hashlib.sha256(numeric.replace(b"\n",b"\r\n")).hexdigest()}
(here/"BROWSER_SCREEN.json").write_bytes((json.dumps(out,indent=2,ensure_ascii=True)+"\n").encode())
print(json.dumps(out,ensure_ascii=True))
