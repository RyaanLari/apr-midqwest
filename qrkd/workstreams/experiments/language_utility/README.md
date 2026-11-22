# W2-LU1 pilot setup and replay

W2-LU1 is an exploratory, paired WikiText-2 utility study at fresh seed 209837. It uses the pinned public GPT-2 teacher, native six-layer width-384 student and exact trigonometric R1 equivalent of the four-wire one-block fidelity. The three arms differ only in relation weight. Ordinary KD uses λ=0, the accepted recipe uses λ=.025 and the prospective candidate uses λ=4. All use T=2, β=.5, feature scale 1, Huber delta 1, native AdamW, FP16 AMP with full-vocabulary tiled CE and KD, and TF32 disabled. The seeded arm-order stream yields registered R1, ordinary KD, then candidate R1.

The coordinator chose λ=4 from two outcome-blind gradient probes on saved KD training states. At λ=.025 the ratio of weighted relation norm to base-objective norm was 9.16046×10⁻⁵ and 2.16804×10⁻⁴. λ=4 projects a median ratio of 2.467% and a maximum of 3.469%, satisfying the preregistered 1% minimum median and 10% safety ceiling. Only that candidate scale was frozen for execution. This projection checks gradient magnitude, with utility still to be measured.

Each arm consumes the same 127 B4×128 updates and 32,976 training targets from 256 original eligible fit groups. The common tape digest is c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513. Exact per-arm initialization is d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc. The frozen tokenizer, dropout stream, trial order and owned windows are in the compiled plan. The primary endpoint is candidate minus ordinary KD mean development NLL in nats per owned token, with a .02 practical band. Registered R1 gives the paired incremental-weight comparison. Article-level observations support descriptive sensitivity. One training seed cannot estimate between-seed uncertainty. [Compiled plan](compiled-plan.json)

## Data preparation on the authorized remote host

The development panel is all 28 whole articles from the corrected, released official validation split whose source groups are outside the original 32 M1 development articles. The M1 32 and the full 60 all use official validation IDs and groups. The native input_split field described upstream training provenance. Train and the full validation release have zero group overlap. The full 28 use lexicographic document IDs then increasing owned target indices. The denominator is 118,080 and the owner digest is 3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f. Each article's text and token digests are in the compiled plan. The roster is disjoint from M1 development, with some prior feature-bank article overlap. It is a released development set.

Use the seven original extracted input members from cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef and the pinned GPT-2 model. The original archive is unchanged. For the extra validation projection, reuse the verified full-validation JSONL if available, or obtain the pinned public official-validation parquet and run prepare_dev.py using a local interpreter with PyArrow. The projection reads only the validation transport and matches the canonical full release SHA exactly. The source is the Salesforce WikiText-2 raw v1 dataset at revision b08601e04326c79dfdd32d625aee71d232d685c3, derived from English Wikipedia Good and Featured articles. Preserve its upstream contributor and license notices. The prepared JSONL remains a local modeling file. [Pinned official validation parquet](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet) · [Pinned upstream dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)

~~~powershell
& $prepPython -s -B -X utf8 prepare_dev.py --validation-parquet $publicValidationParquet --output $projectedValidation
~~~

The required transport SHA is 204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c. The canonical full projection SHA is 754209fae56bde49e91cfd741861530c721589e29d9d515be806863f6de69a9c. Only this validation projection is new. No stage reads protected sources.

## GPU custody and exact run

Place run.py, budget.py and prepare_dev.py together. Use the prior pinned EFF benchmark.py, with its adjacent fit_hidden.npz, only as a versioned helper for input and device setup. Use the same project Python and clean de70cf1 native checkout. Use an exact new output path ending in W2-LU1-R1.

~~~powershell
& $py -s -B -X utf8 run.py --probe-host --output $remoteOutput
~~~

This read-only command reports machine, GPU and output fingerprints plus observed device names, driver versions, memory and active process counts. Use the reported values to bind the separately approved gate. The coordinator must authorize the named owner, hardware, output, source hashes, new data recipe and allowable wall after earlier GPU usage. gate-template.json cannot launch in its distributed state. The actual gate is a separate file and its raw SHA is required at execution.

~~~powershell
& $py -s -B -X utf8 run.py --mode gpu --base-root $base --input-root $inputRoot --efficiency-runner $pinnedEffRunner --validation-projection $projectedValidation --output $remoteOutput --gate $approvedGate --gate-sha256 $approvedGateSha --owner-id $actualOwnerThread --stop-file $cooperativeStop --segment-minutes 35 --cpu-core 1
~~~

The approved budget is at most 35 minutes utility wall across segments, 381 attempted optimizer updates and 354,240 development targets. It reserves 45 seconds for safe drain. Peer EFF used 42.110 s outer wall before the utility allocation. At observed warm 4070 rates, 381 training steps project roughly 3 minutes before checkpoint and evaluation overhead. A rough complete-panel forecast is 4–9 minutes if warm throughput holds, within the 35-minute cap. GTX historical timing would be slower. A supervising operator enforces the hard external allocation.

A continuing invocation must use the same signed gate, execution directory, physical GPU and owner. Cooperative stops save student, optimizer, scaled AMP and CPU/CUDA RNG state. A whole-article evaluator writes each article independently. If an unclosed segment follows an unexpected crash, its UTC age is charged conservatively. Attempt counters are written before updates or article evaluation, so a failed unsealed operation carries its cost. The runner preserves its receipts and prevents free replay past a charged checkpoint. The output records gate, runtime, shared data and device identity, both leases, charge journal, model and per-article endpoints. It performs no network fetch, upload or remote mutation.

## CPU validation

~~~powershell
& $py -s -B -X utf8 run.py --mode cpu-dry --branch weight --candidate-weight 4 --base-root $base --input-root $inputRoot --efficiency-runner $pinnedEffRunner --validation-projection $projectedValidation --output $newCpuDryOutput --cpu-core 1
~~~

The CPU rehearsal compiles the tape, checks its exact equivalence to the native schedule at the same owned-token floor, retokenizes the approved development owners, and measures a real fit-only derivative at the last student MLP projection. It does zero training updates and no scoring. The runner also supports a distinct future two-arm 127/254 dose design, with λ=.025 and both fixed endpoints. The current gate and plan select only the λ=4 three-arm pilot.
