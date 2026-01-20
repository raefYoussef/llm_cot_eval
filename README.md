# LLM Chain-of-Thought Evaluation

This repository evaluates how different reasoning regimes affect performance, cost, and reliability in large language models.

We compare **Direct Answer (DA)**, **Supervised Chain-of-Thought (SCoT)**, and **Prompt-only Chain-of-Thought** under controlled training and decoding budgets, measuring not just accuracy but token efficiency, latency, truncation behavior, and calibration.

The goal is to disentangle the benefits of **training-time CoT supervision** from **prompt-only CoT**, and to quantify the tradeoffs involved.

---

## Key Questions

- How much does supervised Chain-of-Thought improve accuracy over a Direct Answer baseline?
- Can prompt-only CoT recover most of the gains from supervised finetuning?
- What are the tradeoffs between accuracy, token cost, latency, and calibration?
- How does reasoning length affect correctness and truncation?

---

## Experimental Setup

### Task
- **Dataset:** GSM8K (grade-school math word problems)
- **Objective:** Predict the final numeric answer
- **Splits:** Train / Dev / Test

### Models
- Qwen2.5-7B
- Mistral-7B
- LLaMA-3-8B

### Training
- LoRA finetuning (rank = 16)
- Fixed training budget of 2M tokens per regime
- Identical data, model, and compute budgets across comparisons

### Reasoning Regimes
- **DA:** Direct Answer, no intermediate reasoning
- **SCoT:** Supervised Chain-of-Thought
- **SCoTw:** Weighted Supervised Chain-of-Thought
- **Hint:** Prompt-only CoT with a reasoning hint
- **Few-shot:** Prompt-only CoT using exemplars

---

## Evaluation

### Decoding
- Greedy decoding
- Fixed maximum output length (256 tokens)
- Free-form text output
- Final answer extracted using a `Final Answer:` anchor and normalization

### Metrics

**Accuracy**
- Exact Match (EM)

**Efficiency / Cost**
- Average generated tokens
- EM per 1k generated tokens

**Latency / Robustness**
- Average latency per example
- Truncation rate at decode limit

**Calibration**
- Mean token probability over the answer span
- Expected Calibration Error (ECE)
- Absolute gap between confidence and accuracy

---

## Results Summary

### Accuracy
- Supervised CoT improves EM by approximately **+0.45** over Direct Answer across all models.
- Prompt-only CoT is inconsistent and highly model-dependent.
- Unweighted SCoT slightly outperforms weighted SCoT, though the difference is marginal.

### Efficiency
- Direct Answer is the most token-efficient but least accurate.
- Supervised CoT achieves high accuracy at a large token and latency cost.
- Prompt-only CoT often consumes more tokens than SCoT while achieving lower EM.

### Calibration
- Supervised CoT dramatically increases confidence but does not improve calibration.
- Prompt-only CoT tends to be overconfident and poorly calibrated.
- Direct Answer is comparatively cautious, though less accurate.

### Latency and Truncation
- Direct Answer is fast and never truncates.
- Supervised CoT is slower but mostly completes.
- Prompt-only CoT frequently hits the decode cap, leading to low EM.

### Reasoning Length
- Accuracy peaks around **60–100 tokens** across all CoT-style regimes.
- Longer chains do not correlate with better performance.
- Poor length control is a major failure mode for prompt-only CoT.

---

## Takeaways

- Supervised Chain-of-Thought is the only regime that reliably improves accuracy.
- The accuracy gains come with significant cost in tokens and latency.
- Prompt-only CoT can match SCoT at optimal lengths, but behaves poorly without strict stopping control.
- More reasoning is not always better.

---

## Limitations

- Single task and answer format (GSM8K numeric answers)
- Only 7–8B parameter models evaluated
- Fixed greedy decoding and output budget
- Prompt-only CoT was not heavily tuned for stopping behavior

---

## Future Work

- Length-controlled prompting and early stopping for prompt-only CoT
- Evaluation on non-math reasoning tasks
- Larger models (14B, 70B)
- Abstention and uncertainty-aware decoding

---

## References

- Cobbe et al. (2021). Training verifiers to solve math word problems. GSM8K.
- Wei et al. (2022). Chain-of-thought prompting elicits reasoning in large language models.
- Kadavath et al. (2022). Language models mostly know what they know.
- Qwen2.5-7B, Mistral-7B, LLaMA-3-8B model releases.
