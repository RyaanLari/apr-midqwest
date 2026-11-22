# SRC-002-P1a · trainer entrypoint follow-up

Static inspection of `lib/train.py` found that the `distill_active` gate omits `qk`. SRC-002-P1 also found an attached scalar with disconnected student inputs on MerLin 0.2.3. Use the same three synthetic seeds and real installed engines to localize these two observations.

Run exactly one batch and one Adam update through the unmodified trainer per case. Give all cases a frozen teacher. Compare CE alone to CE plus `qk=0.1` with KD/distance/angle disabled, and include CE + KD + `qk=0.1` as an active-gate control. Observe calls to teacher and criterion via counters and a passive hook. Identify whether identical initial student parameters yield identical one-step parameters. Separately ask autograd for gradients of one real photonic scalar with respect to the student weights and named criterion parameters. Record connectivity and norms even when the norms are numerically tiny. No data or student-quality endpoints are involved.
