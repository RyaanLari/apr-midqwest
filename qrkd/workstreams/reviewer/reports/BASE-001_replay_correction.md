# Correction to the independent BASE-001 replay

The original checker inferred its RKD tuple dtype from NumPy. In the recorded ece313 run, user-site NumPy 2.4.4 produced int64. In both isolated Windows NumPy 1.26.4 environments, `np.array` inferred int32 and `torch.tensor` preserved it. The target rejected the input before computing an RKD value. I reproduced that failure with the original canonical source at `c0e78dc8c5aca89a253fbb5e64cd7b64c9ae3230`. The recorded environment paths and traces identify the two failing runs. [Replay evidence](../base001_replay_correction.json)

Reviewer commit `68b65216d07a1d4745f9fdbcfae5b3662f7f4e17` explicitly requests `torch.long` for the tuple tensor. In both ece313 (PyTorch 2.5.1, NumPy MKL 2023.1) and project .venv (PyTorch 2.7.1+cu118, NumPy OpenBLAS 0.3.23.dev), the corrected runs exited zero. Their maximum six-kernel input derivative discrepancy was 2.22×10⁻¹⁶. The largest feature-coordinate SGD error was 1.39×10⁻¹⁷. These results preserve the original numerical recommendation. [Corrected structured record](../reviews/BASE-001_B1_replay2.json)

Run the following from a checkout containing the correction. The `-s` flag selects the interpreter's own installed packages ahead of any user-site override.

```powershell
C:/Users/Ryaan/.conda/envs/ece313/python.exe -s -B -X utf8 workstreams/reviewer/check_baselines.py
C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/reviewer/check_baselines.py
```
