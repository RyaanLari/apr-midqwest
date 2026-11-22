"""Experiments-role training child. Retain the vetted G1 entry point and deterministic kernels."""
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.run_language_distillation import main

if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    main()
