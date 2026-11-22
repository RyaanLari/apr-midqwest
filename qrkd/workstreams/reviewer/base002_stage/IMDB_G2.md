# Independent IMDb G2 scorer addendum

The repaired consumer used all 1,604 training IDs across 256 components and 35 development IDs across 32 components. The training set contains 1,596 distinct input texts. Every physical row was checked by recomputing its normalized content hash and its assigned component. Training and development components were disjoint. The active consumer rejected four wrong-release, stale-source or unauthorized-lane cases.

Using the archived real KD checkpoint, a direct eager GPT-2 forward on the 127 preceding inputs of IMDb development row 10760 (movie tt0026725) gave 8.84656673699 nats per owned token. Absolute difference from the supplied scorer was 6.64e-10. An initial optional claim that rolling targets would move average loss by over 0.1 failed. The rolled labels instead gave 8.75032548072, a change of −0.09624. Selecting the lowest-logit class at every position raised the loss to 12.7743556482 as required by cross-entropy. The independent reviewer’s failed magnitude test and both label controls are retained.

The original signed MNIST/WikiText stage remains attributable to its original commits. Historical digests of the revised text/manifest are in imdb_g2_history.json alongside their source version. This addendum pins the current consumer, revised files and separate G2 evidence. The tested model was trained on WikiText. The IMDb row checks its numerical scorer and corrected source custody. The BASE-002 parent remains running, with all protected scores sealed.

Run workstreams/reviewer/base002_stage/imdb_g2.py in the project Python, passing the canonical repository root and the archived student.latest.pt listed in the G2 scorer's frozen command. Use -s -B -X utf8 for the same processor-only environment.
