"""Conservative exact CPU GPT-2 final-hidden cache for the bounded probe."""
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from importlib.metadata import version

import numpy as np
import torch


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_info(tensor):
    t = tensor.detach().cpu().contiguous()
    return {"shape":list(t.shape), "dtype":str(t.dtype), "sha256":sha(memoryview(t.numpy()).cast("B"))}


def software():
    return {"torch":str(torch.__version__), "transformers":version("transformers"), "numpy":np.__version__,
            "python":platform.python_version(), "os":platform.platform(), "cpu":platform.processor(),
            "torch_build":sha(torch.__config__.show().encode()), "execution":"cpu-sdpa-float32-no-autocast",
            "autocast":torch.is_autocast_enabled("cpu"), "matmul":torch.get_float32_matmul_precision(),
            "deterministic":torch.are_deterministic_algorithms_enabled(), "mkldnn":torch.backends.mkldnn.enabled,
            "intra_threads":torch.get_num_threads(), "interop_threads":torch.get_num_interop_threads()}


def parameters(model):
    return list(model.named_parameters()) + list(model.named_buffers())


class Binding:
    def __init__(self, model, checkpoint):
        self.model = model
        if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("Only measured FP32 CPU teacher is supported")
        self.state = sha(encoded([(n,array_info(t)) for n,t in parameters(model)]))
        self.signature = self.stamp()
        self.identity = {"checkpoint":checkpoint, "loaded_state":self.state,
                         "class":type(model).__qualname__, "configuration":sha(model.config.to_json_string().encode()),
                         "attn_implementation":model.config._attn_implementation,"software":software(),
                         "layer":"transformer.ln_f:final_hidden_state","mode":"frozen-eval/use_cache=False"}
        self.check()

    def stamp(self):
        return [(n,v.data_ptr(),v._version,v.dtype,tuple(v.shape)) for n,v in parameters(self.model)]

    def check(self):
        if any(m.training for m in self.model.modules()) or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Teacher must remain frozen and in evaluation mode")
        if self.signature != self.stamp() or self.identity["software"] != software():
            raise ValueError("Teacher state or execution environment changed")
        if (self.identity["configuration"] != sha(self.model.config.to_json_string().encode())
                or self.identity["attn_implementation"] != self.model.config._attn_implementation):
            raise ValueError("Teacher configuration changed")

    def request(self, source, rows, ids, attention, owned, positions, pad):
        self.check()
        return {"teacher":self.identity, "train_source":source, "rows":rows, "ids":array_info(ids),
                "attention":array_info(attention), "owned":array_info(owned), "positions":array_info(positions),
                "physical_shape":list(ids.shape), "pad_id":pad, "right_padded":True,
                "microbatch_rows":len(ids), "position_policy":"arange(physical_width) shared across rows"}


def key(request):
    return sha(encoded(request))


def put(folder, request, hidden):
    """Atomic replacement is safe for an identical key and payload. Never replace a conflicting value."""
    if hidden.requires_grad or tuple(hidden.shape[:2]) != tuple(request["physical_shape"]):
        raise ValueError("Invalid detached hidden dimensions")
    if hidden.dtype != torch.float32 or hidden.ndim != 3 or hidden.shape[-1] != 768:
        raise ValueError("Expected CPU FP32 GPT-2 hidden")
    h = hidden.detach().cpu().contiguous().numpy()
    payload = memoryview(h).cast("B")
    meta = {"format":"gpt2-final-hidden-v1", "key":key(request), "payload_sha256":sha(payload),
            "shape":list(h.shape),"dtype":h.dtype.str,"bytes":len(payload)}
    header = encoded(meta)+b"\n"
    path = Path(folder)/(meta["key"]+".hidden")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-",delete=False) as tmp:
        temporary = Path(tmp.name)
        tmp.write(header)
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        try:
            os.link(temporary,path)
        except FileExistsError:
            existing,_ = get(folder,request)
            if not torch.equal(existing,hidden):
                raise ValueError("Conflicting hidden state for identical key")
    finally:
        temporary.unlink(missing_ok=True)
    return path


def get(folder, request):
    k = key(request)
    path = Path(folder)/(k+".hidden")
    start = time.perf_counter()
    data = path.read_bytes()
    read = time.perf_counter()-start
    end = data.find(b"\n",0,2048)
    if end < 0:
        raise ValueError("Cache header missing")
    meta = json.loads(data[:end])
    payload = memoryview(data)[end+1:]
    expected = (*request["physical_shape"],768)
    if (meta["format"]!="gpt2-final-hidden-v1" or meta["key"] != k or tuple(meta["shape"])!=expected
            or meta["dtype"]!="<f4" or meta["bytes"] != len(payload) or len(payload)!=int(np.prod(expected))*4
            or meta["payload_sha256"]!=sha(payload)):
        raise ValueError("Invalid cache entry")
    return torch.from_numpy(np.frombuffer(payload,dtype="<f4").reshape(expected).copy()),read
