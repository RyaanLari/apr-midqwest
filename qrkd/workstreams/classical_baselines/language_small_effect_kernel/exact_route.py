"""Bind the historical RTX 4070 row-L2 objective without editing its loss route."""
from hashlib import sha256
import importlib.util
from pathlib import Path

OBJECTIVE_SHA="73990f8228c2e46895946956dd579f386c46deef6b40adf33a16fa1bfc4b179f"
ROUTE_SHA="ecd27f7401eb8a12625bdcaadd5946fdfd518bfad40167fa56cac58717ea61eb"
NATIVE_PINS={
    "comparative_language_train.py":"81f0cb1246181a27c1251de68b17c05659e607dc6b8b6f449e9135e6c52d538f",
    "language_training.py":"5a8ce2e647eab6437dc65eee9b256b09c2d36f3976188eaa065e03b0521f7c51",
    "features.py":"b7968a528473ad0cdf099995eb424eb3fd5d347ecce320edda6e7ae4b764fef8",
    "baselines.py":"2e176851df56d0f915371e22fb16cf4e537d2adf70913e694b949a169e8e5006",
}


def native_lf_sha(path):
    return sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def _load(path,expected,module_name):
    source=Path(path).resolve()
    if native_lf_sha(source)!=expected:
        raise ValueError(f"Row-L2 source bytes differ from the historical GPU launch: {source}")
    spec=importlib.util.spec_from_file_location(module_name,source)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load signed row-L2 module: {source}")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audited_native(native):
    source=Path(native.__file__).resolve()
    if source.name!="comparative_language_train.py":
        raise ValueError("Expected the native comparative language actor")
    digest={name:native_lf_sha(source.with_name(name)) for name in NATIVE_PINS}
    if digest!=NATIVE_PINS:
        raise ValueError("Native language update, pooling, masks or baselines differ")
    # Check imported module objects, not merely sibling bytes.
    for mod,name in ((native.features,"features.py"),(native.baselines,"baselines.py")):
        if Path(mod.__file__).resolve()!=source.with_name(name):
            raise ValueError(f"Native imports resolved outside the signed actor: {name}")
    for fn in (native.collate,native._eligible_positions,native._autocast,native.tiled_token_sums):
        if Path(fn.__code__.co_filename).resolve()!=source.with_name("language_training.py"):
            raise ValueError(f"Native precision or ownership import differs: {fn.__name__}")
    return digest


def bind(native,objective_source,route_source):
    """Return (wrapped actor, loaded historical objective, source identity receipt)."""
    native_receipt=audited_native(native)
    objective=_load(objective_source,OBJECTIVE_SHA,"_historic_w2_row_l2_objective")
    route=_load(route_source,ROUTE_SHA,"_historic_w2_row_l2_route")
    actor=route.native_with_row_l2(native,objective)
    if actor.evaluate is not native.evaluate:
        raise ValueError("The historical auxiliary route unexpectedly replaced evaluation")
    return actor,objective,dict(objective_lf_sha256=OBJECTIVE_SHA,route_lf_sha256=ROUTE_SHA,
                                native_lf_sha256=native_receipt)
