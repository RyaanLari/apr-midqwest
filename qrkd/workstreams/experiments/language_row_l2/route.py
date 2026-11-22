"""Route just the first-B1 native sparse auxiliary term through the frozen row-L2 objective."""

from types import SimpleNamespace
from unittest.mock import patch


def need(ok, message):
    if not ok:
        raise ValueError(message)


def native_with_row_l2(native, objective):
    def train_update(teacher, student, optimizer, scaler, windows, pad, spec, losses, trial, calibration):
        need((trial.family,trial.slot,trial.temperature,trial.beta,trial.relation_coefficient,trial.scale)
             ==("trig_r1",0,2,.5,.025,1) and spec["n_qubits"]==4 and spec["microbatch_rows"]==1
             and len(windows)==4 and losses["huber_delta"]==1 and not calibration,
             "The row-L2 test would change the native sparse recipe.")
        count=0
        def terms(hs,ht,window,used_trial,used_spec,used_losses,used_calibration):
            nonlocal count
            need(count==0 and window is windows[0] and used_trial is trial and used_spec is spec
                 and used_losses is losses and used_calibration is calibration,
                 "Only one native first-window semantic term may be replaced.")
            count+=1
            return objective.semantic_terms(native,hs,ht,window)
        with patch.object(native,"_semantic_terms",terms):
            out=native.train_update(teacher,student,optimizer,scaler,windows,pad,spec,losses,trial,calibration)
        need(count==1 and out["relation"] is not None, "The expected native sparse semantic route did not run.")
        return out
    return SimpleNamespace(train_update=train_update,evaluate=native.evaluate)
