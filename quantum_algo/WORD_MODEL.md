# Eight-qubit word model

Current architecture: eight data qubits, no ancillary registers, three preceding word tokens predict the fourth. The vocabulary has 8,192 entries (8,191 whole words plus `<unk>`), with 32-dimensional embeddings.

## Dimensions

- State vector: 256 complex amplitudes. Each word unitary is mathematically 256×256, applied gate by gate without constructing the matrix.
- E: 8192×32 learned embedding table, initial iid N(0,1).
- W_E: **40×32**, no bias. theta=W_E E[word] has 40 real angles in radians.
- W_E uses torch orthogonal initialization with gain sqrt(1/3), generator seed+20000: W_E^T W_E=I/3 initially. Columns are orthogonal, not rows.
- Position magnitude logits: (0,0.1,0.2); three phases initially zero. b_j=softmax(a)_j exp(i phi_j).
- Five real trainable polynomial coefficients: initial (0.025,0.35,0.30,0.025,0.30), corresponding to I,M,M²,M³,M⁴. The preference for linear, quadratic and quartic is only an initialization preference; coefficients train freely.
- Uff: local RY–RZ–RY on every qubit, 24 angles initialized N(0,0.1²) using seed+10000.
- Readout: X,Y,Z per qubit, 24 real expectations. Head 24→32→8192 with ReLU and biases.
- Total trainable parameters: **534,595**.

## Forty-angle word circuit Uj

Chronological order, ring edges q→(q+1) mod8:

1. RY on all eight qubits, angles 0–7.
2. Controlled rotations on the eight ring edges, angles 8–15.
3. RY on all eight qubits, angles 16–23.
4. Controlled rotations on the eight ring edges, angles 24–31.
5. Final RY on all eight qubits, angles 32–39.

The added final RY layer makes all 40 projected angles active. Variants: ry_crx uses CRX in both controlled layers; ry_crz uses CRZ in both; ry_mixed uses CRX first, CRZ second. Every variant has 24 RY and 16 controlled gates. Uff is a separate circuit.

## Polynomial simulation

M=b0 U_word0+b1 U_word1+b2 U_word2. Start t0=|0>^⊗8, recursively compute t_k=M t_(k-1) for k=1…4 using gate applications and weighted vector sums. Form v=sum_(k=0)^4 c_k t_k, normalize, apply Uff and measure. This is exactly the ordinary matrix polynomial evaluated without dense matrices. It is not an explicit unitary hardware implementation of normalized P(M).

## Data and training

WikiText-2 raw official Parquet splits in data/wikitext2. Lowercased Unicode whole words with internal apostrophes; punctuation and numbers discarded. Select 8,191 most frequent training words, tie-break alphabetically, plus `<unk>`. No test/validation vocabulary fitting. Article boundaries respected. Vocabulary, split statistics, SHA-256 hashes and sampled indices are saved with each run.

NumPy data seed1729; window sampling without replacement. Default counts10,000/2,000/5,000; context3. Model seeds42,43,44. AdamW lr=.003, weight decay=.01, default betas/epsilon; global gradient clip1; defaults20 epochs, batch2, two CPU threads. Minimum validation cross-entropy selects each checkpoint. Transformer uses identical windows and training budget: width32, one causal block, two heads. All coefficients, embeddings, projection, position weights and head train together.

## Commands

Install requirements-words.txt. Correctness checks:

```sh
python -m unittest -v test_word_model
```

A future benchmark can be started explicitly with:

```sh
python train_words.py --output results/words_8q --batch 32
```

No benchmark was resumed during the eight-qubit update. Earlier 11-qubit pilots remain historical results and do not measure this architecture.

Predict using `python predict_words.py CHECKPOINT --text 'the little boy'`. Saved checkpoints specify context, qubits, polynomial coefficients and final_ry. The loader detects older 44-angle, 11-qubit checkpoints and omits the added RY layer for compatibility. Older 32-word checkpoints require at least32 words.
