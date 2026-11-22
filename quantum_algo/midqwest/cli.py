import argparse
import json
import math
from .benchmark import Config, generate, run
from .circuits import ansatz_spec
from .data import download


def main():
    parser = argparse.ArgumentParser(description="MidQwest: Quixer vs basic encoder on Tiny Shakespeare")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Download the public Tiny Shakespeare corpus")
    fetch.add_argument("--data", default="data/tinyshakespeare.txt")
    bench = commands.add_parser("benchmark", help="Train and compare models; download data first")
    defaults = Config()
    for key in ("data", "out", "device"):
        bench.add_argument(f"--{key}", default=getattr(defaults, key))
    for key in ("steps", "batch_size", "context", "width", "qubits", "layers", "degree",
                "eval_every", "eval_windows", "threads"):
        bench.add_argument("--" + key.replace("_", "-"), type=int, default=getattr(defaults, key))
    bench.add_argument("--lr", type=float, default=defaults.lr)
    bench.add_argument("--models", nargs="+", choices=["quixer", "basic", "transformer"], default=defaults.models)
    bench.add_argument("--seeds", nargs="+", type=int, default=defaults.seeds)
    sample = commands.add_parser("generate", help="Generate characters from a saved best checkpoint")
    sample.add_argument("checkpoint")
    sample.add_argument("--prompt", default="ROMEO:\n")
    sample.add_argument("--length", type=int, default=200)
    sample.add_argument("--temperature", type=float, default=0.8)
    sample.add_argument("--seed", type=int, default=0)
    circuit = commands.add_parser("circuit", help="Inspect the encoder gate sequence and simulation scope")
    circuit.add_argument("--qubits", type=int, default=4)
    circuit.add_argument("--layers", type=int, default=1)
    circuit.add_argument("--context", type=int, default=16)
    circuit.add_argument("--degree", type=int, default=3)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "download":
        print(download(args["data"]).resolve())
    elif command == "benchmark":
        run(Config(**args))
    elif command == "generate":
        print(generate(**args))
    else:
        if args["context"] < 1 or args["degree"] < 1:
            parser.error("context and degree must be positive")
        gates = ansatz_spec(args["qubits"], args["layers"])
        print(json.dumps({"data_qubits": args["qubits"],
              "lcu_address_qubits_if_synthesized": math.ceil(math.log2(args["context"])),
              "token_gates": [{"angle": i, "gate": "CRX" if control is not None else "RY",
                               "target": target, "control": control}
                              for i, (_, target, control) in enumerate(gates)],
              "basic": "Apply token unitaries in chronological order, then feedforward and X/Y/Z readout",
              "quixer": "L1-normalized p(sum_j b_j U_j)|0>, postselect, feedforward, X/Y/Z readout",
              "basic_token_gate_applications": args["context"] * len(gates),
              "quixer_simulator_token_gate_applications": args["degree"] * args["context"] * len(gates),
              "feedforward_gates": 4 * args["qubits"],
              "scope": "Noiseless effective-operator simulation; counts exclude hardware LCU controls, preparation, QSVT synthesis and shots"}, indent=2))


if __name__ == "__main__":
    main()
