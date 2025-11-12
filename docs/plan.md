# Project Plan — Chain-of-Thought (CoT) Training vs Direct-Answer GPT

## 0) Executive Summary

**Goal.** Implement and rigorously evaluate supervised Chain-of-Thought (CoT) training versus a Direct-Answer (DA) baseline on grade‑school math (GSM8K).

**Core idea.** Train two small GPTs from scratch using identical data, optimizer, and schedules but different targets: (a) DA: train to emit only the final answer; (b) CoT: train to emit rationale + final answer with a special <EOR> delimiter. Compare accuracy, efficiency, and interpretability under tightly controlled budgets.

**Key questions.**

1. Does CoT supervision improve **final‑answer accuracy** on multi‑step problems?
2. What’s the **efficiency trade‑off** (tokens, latency, compute) for any accuracy gains?
3. Are CoT rationales **faithful and stable** or just verbose?
4. Do gains persist **out‑of‑distribution** (SVAMP/ASDiv) and under **self‑consistency**?

---

## 1) Variants and Controls (What you will implement)

**Model family.** Tiny GPT decoder (e.g., n_layer ∈ {6, 8}, n_head ∈ {6, 8}, d_model ∈ {384, 512}, vocab = byte‑level BPE). Keep architecture identical across conditions.

**Training regimes.**

* **DA (Direct‑Answer)** — Train on: `Q → A`. Target is only the final answer string.
* **sCoT (Supervised CoT)** — Train on: `Q → RATIONALE <EOR> ANSWER`. Target includes both rationale and answer. Introduce tokens `<Q>`, `<R>`, `<EOR>`, `<A>`.
* **sCoT‑Weighted (optional)** — Same as sCoT but weight losses: `L = λ_r * CE(rationale_tokens) + λ_a * CE(answer_tokens)` with λ_a ≥ λ_r (e.g., 0.7/0.3). Implemented via an attention mask over labels.
* **Prompt‑only CoT (no CoT training, optional)** — Use the DA model but prompt with a few-shot CoT prompt at inference to isolate the *prompting* effect from *training* effect.
* **Self‑Consistency (SC, optional)** — Inference with n samples; aggregate by majority vote on parsed answers.

**Fairness controls.**

* **Matched Steps** — Same optimizer steps for DA and CoT (CoT sees more tokens/step).
* **Matched Tokens** — Equalize total seen tokens: increase steps for DA or downsample for CoT. Report both views.
* **Matched Decode Budget (inference)** — Cap max_new_tokens to align average decode length.

---

## 2) Datasets

**Primary:** GSM8K (train ≈ 7.5k, test ≈ 1.3k). Use official train/test; carve ~10% of train as **dev** for early stopping and hyperparam tuning.

**Optional Generalization Sets:**

* **SVAMP** (single/multi‑step arithmetic; small).
* **ASDiv** (diverse elementary math word problems).

**Preprocessing & Templates.** Normalize numbers; standardize prompt:

```
<Q> {question}
<R> Let's reason step by step.
```

* **DA target:** `ANSWER: {final}`
* **CoT target:** `{rationale}

  <EOR>

<A> {final}`

**Parsing rules.** During eval always parse final numeric/string answer via a robust regex; allow normalization (strip commas, whitespace, units, case folding). Keep the gold answer canonical to avoid leakage.

---

## 3) Methods (Implementation details)

**Tokenizer.** Byte‑level BPE (or your class tokenizer). Add special tokens `<Q> <R> <A> <EOR>`.

**Model.** Decoder‑only GPT with GELU; weight tying; rotary or standard sinusoidal positions (pick one and hold fixed).

**Training loop.** AdamW, cosine decay, warmup, grad‑clip. Label smoothing = 0.0. Mixed precision if available.

* **CoT loss masking:** build a parallel label mask to apply λ weighting over rationale vs answer tokens.
* **Length control:** truncate rationale to `R_max` tokens to study length–accuracy trade‑off.

**Inference.** Greedy or top‑p sampling. For SC, generate n ∈ {1, 5, 10}; stop generation at `<EOR>` + short tail for `<A> ...`.

**Reproducibility.** Seed all RNGs; log config JSON; save checkpoints and tokenizer; store commit hash.

---

## 4) Metrics (What you will measure)

**Core effectiveness.**

* **Exact‑Match (EM) Accuracy** on final answers (per dataset, with 95% CIs).
* **Perplexity (PPL)** on dev for both regimes (note CoT has longer targets; report token‑normalized PPL).

**Rationale quality / faithfulness.**

* **ROUGE‑L / BLEU** vs. gold rationales (imperfect but useful).
* **Step correctness rate** (regex for arithmetic: correctness of each equation step).
* **Stability under paraphrase** (evaluate same Q with reworded prompt; compare final answers and rationale edit distance).

**Efficiency.**

* **Train tokens processed**; **tokens/sec**; **updates to reach dev plateau**.
* **Inference tokens per example**; **latency per example**; **Accuracy per 1k generated tokens** (efficiency KPI).

**Calibration.**

* **Answer log‑prob** calibration (ECE or reliability curve on final answer tokens).
* **Confidence–accuracy** correlation using entropy of `<A>` span.

**Self‑Consistency curves (optional).** EM vs. n samples; returns vs. budget.

**Significance testing.** McNemar’s test on paired predictions (DA vs sCoT) on the same test set.

---

## 5) Experimental Matrix

**Base settings.** d_model = 384, n_layer = 6, n_head = 6, seq_len = 512, bs = 64 (adjust to VRAM). Same LR schedule & weight decay for all.

| ID | Train Regime       | Budget Control | Inference                   | Notes                            |
| -- | ------------------ | -------------- | --------------------------- | -------------------------------- |
| A  | DA                 | Matched Steps  | Greedy                      | Baseline                         |
| B  | sCoT               | Matched Steps  | Greedy                      | Full rationale + answer          |
| C  | DA                 | Matched Tokens | Greedy                      | Token‑fair view                  |
| D  | sCoT               | Matched Tokens | Greedy                      | Token‑fair view                  |
| E  | sCoT‑Weighted      | Matched Steps  | Greedy                      | λ_a=0.7, λ_r=0.3                 |
| F  | DA                 | —              | CoT Prompt                  | Few‑shot prompt, no CoT training |
| G  | sCoT               | Matched Steps  | Self‑Consistency (n∈{5,10}) | Majority vote on parsed answers  |
| H  | sCoT (R_max small) | Matched Steps  | Greedy                      | Rationale length ablation        |

Report at least A–D; E–H are nice‑to‑have.

---

## 6) Error Analysis Plan

* **Buckets:** arithmetic error, reading‑comprehension error, reasoning drift, premature stop, unit mismatch, parsing error.
* **Artifacts:** 10–20 representative side‑by‑sides with gold rationale; highlight first incorrect step.
* **Answer pathway:** does the final `<A>` contradict an earlier step? Mark as unfaithful.

---

## 7) Deliverables Mapping → Rubric

**Proposal (10%).** Use Sections 0–2 + a trimmed experimental matrix + hypotheses (below).
**Programming (30%).**

* `main.py` — trains & evaluates one regime from config.
* `inference.py` — runs generation + parsing + (optional) self‑consistency.
* `data.py` — dataset + collation + special tokens; `templates.py` for prompt formatting.
* `models/gpt.py` — small GPT; `loss_mask.py` for λ‑weighted loss.
* `README.md` — setup, commands, expected outputs, example logs/plots.
* `installation.txt` — environment (Conda), datasets, HF cache.

**Final Report (40%).** Structure: Intro, Background, Methods, Results, Conclusions, Impact/Future Work. Include:

* EM accuracy table (DA vs sCoT under matched‑steps/tokens).
* PPL, tokens‑per‑answer, latency.
* SC curve (if run).
* Rationale metrics + qualitative examples.
* Significance test & efficiency discussion.

**Presentation (20%).** 8–10 slides (see outline at end).

---

## 8) Concrete Hypotheses

H1. **Accuracy:** sCoT ≥ DA on GSM8K EM under matched‑steps.
H2. **Efficiency:** sCoT requires more tokens per example; **accuracy/1k tokens** may favor DA.
H3. **Robustness:** sCoT improves stability under prompt paraphrase.
H4. **Self‑Consistency:** sCoT benefits more from n‑sample voting than DA.

---

## 9) Implementation Notes / Pseudocode

**Loss masking (sCoT‑Weighted).**

```
# labels: [T], mask: 1 for rationale, 2 for answer
loss_tokens = cross_entropy(logits.view(-1,V), labels.view(-1), reduction='none')
λ_r, λ_a = 0.3, 0.7
weights = where(mask==1, λ_r, where(mask==2, λ_a, 0.0))
loss = (loss_tokens * weights).sum() / (weights>0).sum()
```

**Answer parsing.** Extract the final numeric/string after `<A>` or after "#### ". Normalize and compare to gold.

**Config file (YAML).**

```
mode: {DA|sCoT|sCoT_weighted}
λ_r: 0.3
λ_a: 0.7
train_budget: {matched_steps|matched_tokens}
self_consistency: {n: 1}
model: {d_model:384, n_layer:6, n_head:6, max_seq_len:512}
opt: {lr:3e-4, wd:0.1, warmup_steps:500, total_steps:XX}
```

---

## 10) Plots & Tables to Produce

* **Table 1:** EM (%) DA vs sCoT (matched‑steps & matched‑tokens).
* **Fig 1:** EM vs. decode tokens (efficiency frontier).
* **Fig 2:** Self‑consistency curve (EM vs n).
* **Fig 3:** Rationale length vs EM (ablation).
* **Fig 4:** Calibration reliability plot (answer token).
* **Appendix:** Qualitative side‑by‑sides.

---

## 11) Risks & Mitigations

* **Compute limits.** Use small models; cap seq_len; train on GSM8K subset first, then scale. Checkpoints each N steps.
* **Overlong rationales.** Enforce `R_max`; use temperature ≤ 0.7 at inference to avoid rambling.
* **Parsing fragility.** Strict regex + fallback heuristics; unit normalization.
* **Confounds (tokens).** Report both matched‑steps and matched‑tokens views.

---

## 12) Timeline (suggested)

* **Week 1:** Data loader, tokenizer, special tokens, DA baseline train+eval.
* **Week 2:** sCoT training + loss masking + parser; preliminary results.
* **Week 3:** Fairness reruns (matched tokens), plots, error analysis.
* **Week 4:** (Optional) SC, rationale length ablation; finalize report & slides.

---

## 13) README Checklist

* Install (Conda env yaml), data download, how to run 3 commands: DA, sCoT, evaluate.
* Outputs: where metrics.json, plots, and predictions.tsv go.
* Repro flags: `--seed`, `--deterministic`.

---

## 14) Presentation Outline (10 minutes)

1. **Motivation:** Why CoT? (promise vs cost).
2. **Design:** DA vs sCoT; special tokens; loss weighting; fairness controls.
3. **Experiments:** Matrix; datasets; configs.
4. **Results:** EM, efficiency, SC; 2–3 failure/success exemplars.
5. **Takeaways:** Accuracy gains, efficiency trade‑off, faithfulness.
6. **Future work:** Distill CoT → DA, verifier head, more domains.
