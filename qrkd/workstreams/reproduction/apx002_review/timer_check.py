"""Verify corrected APX timer wording against original code and clean canonical report bytes."""
import hashlib,json,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parents[3]
OLD="85186887004b798750954582753504515f6075f9"
NEW="0cb3b985e537d06e51ca041a6d4ec3a8fbb483e8"
REPORT="workstreams/tensor_networks/reports/APX-002_P1.md"
RUN="scripts/run_approximation_trials.py"


def git(*args):
    return subprocess.check_output(["git",*args],cwd=HERE)


def blob(commit,path):
    return git("show",commit+":"+path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(canonical):
    assert git("diff","--name-only",OLD,NEW).decode().splitlines()==[REPORT]
    old,new=blob(OLD,REPORT),blob(NEW,REPORT)
    before=b"Development evaluation, cold setup and checkpoint comparisons were timed separately."
    after=b"Development evaluation and cold setup have separate timers. Checkpoint comparisons occur outside the model-step timer."
    assert old.count(before)==1 and new==old.replace(before,after)
    assert new==blob("main",REPORT)==(canonical/REPORT).read_bytes()
    assert blob(OLD,RUN)==blob(NEW,RUN)
    code=blob(NEW,RUN).decode()
    sequence=["before=vector(model) if milestone else None","ts=time.perf_counter()","tc=time.process_time()",
              "optimizer.zero_grad(set_to_none=True)","base,raw,student,teacher,pairs,terms=workload.batch",
              "value,ks,kt=evaluator.relation","raw_grad=torch.autograd.grad","objective.backward()","gradient=vector(model,True)",
              "optimizer.step()",'row={"step":step,"wall":time.perf_counter()-ts,"cpu":time.process_time()-tc',
              "now=vector(model)","metrics={name:compare(","rec[\"dev\"][str(step)]=timed_eval(workload,model)"]
    lines=code.splitlines()
    boundary={}
    for token in sequence:
        indices=[i+1 for i,s in enumerate(lines) if token in s]
        assert len(indices)==1,(token,indices)
        boundary[token]=indices[0]
    assert list(boundary.values())==sorted(boundary.values())
    assert 'return {**record,"wall":time.perf_counter()-start,"cpu":time.process_time()-cpu}' in code
    assert 'info.update(setup_wall=time.perf_counter()-setup,inputs=work.info)' in code
    return {"previous_commit":OLD,"corrected_commit":NEW,"changed_files":[REPORT],
            "old_report_sha256":sha(old),"corrected_git_and_canonical_report_sha256":sha(new),
            "identical_training_runner_sha256":sha(blob(NEW,RUN)),"step_order_line_numbers":boundary,
            "old_sentence":before.decode(),"new_sentences":after.decode(),"official_access":False}


if __name__=="__main__":
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as f:
        json.dump(check(Path(sys.argv[1])),f,indent=2)
        f.write("\n")
