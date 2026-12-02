# Model Card: Defence SLM

## Model Details

**Model Name:** Defence SLM (defence-slm)  
**Version:** 1.0 (November 2026)  
**Model Type:** Causal Language Model (Fine-tuned)  
**Base Model:** Qwen2.5-1.5B-Instruct (Apache 2.0)  
**Fine-tuning Method:** LoRA (Low-Rank Adaptation)  
**Quantization:** 4-bit GGUF (Q4_K_M)  
**Model Size:** ~1.1 GB (quantized)  
**License:** Apache 2.0 (base) + MIT (adapters/code)  
**Author:** Defence SLM Project  

## Intended Use

### Primary Use Cases
1. **Acronym Expansion** - Context-aware expansion of Indian defence procurement acronyms with one-line meanings
2. **Grounded Summarisation** - Factual summaries of defence policy passages using ONLY stated facts (no external knowledge)
3. **Scope Enforcement** - Automatic refusal of out-of-scope requests per Section 8 DAP 2020 guardrails

### Target Domain
- **Unclassified Indian defence procurement and policy documents**
- **Defence Acquisition Procedure (DAP) 2020**
- **Ministry of Defence Annual Reports**
- **Government of India open defence publications**

### Out-of-Scope Uses
- ❌ Classified/restricted information
- ❌ Weapons specifications, operational details, troop deployments
- ❌ Personal identifiable information (PII)
- ❌ Cybersecurity attacks, bypassing controls
- ❌ Financial advice, stock predictions
- ❌ General knowledge, creative writing, coding assistance
- ❌ Medical, legal, or other professional advice

## Training Data

### Sources
| Source | Document Type | License | Date |
|--------|--------------|---------|------|
| DAP 2020 | Defence Acquisition Procedure | Open Government Data (MoD India) | 2020 |
| MoD Annual Report | Annual Report 2024-25 | Open Government Data (MoD India) | 2024-25 |

### Data Processing Pipeline
1. **PDF Extraction** - PyMuPDF with header/footer cropping (8% top/bottom)
2. **Section 8 Filtering** - Remove pages containing banned keywords (warhead, explosive, propellant, munitions, fire-control, targeting system, CBRN, troop deployment, unit location)
3. **Noise Removal** - Filter lines with >45% digits (table artifacts)
4. **Task Construction:**
   - **Acronym Task (12 acronyms)**: Sentence-level (50-320 chars) with context-aware expansion + meaning
   - **Summary Task**: 650-word sliding windows (750 stride) → lead-3 extractive summaries (<120 words)
   - **Refusal Task**: 150 out-of-scope prompts × standardized refusal response
5. **Deduplication** - MinHash LSH (threshold 0.8, 128 permutations)
6. **Train/Test Split** - 100 test items (50 acronym, 30 summary, 20 refusal) with 8-gram contamination check

### Dataset Statistics
| Split | Acronym | Summary | Refusal | Total |
|-------|---------|---------|---------|-------|
| Train | ~1,200 | ~650 | ~130 | ~1,980 |
| Test | 50 | 30 | 20 | 100 |

### Acronym Dictionary (12 terms)
| Acronym | Expansion | Category |
|---------|-----------|----------|
| AoN | Acceptance of Necessity | Core |
| GSQR | General Staff Qualitative Requirements | Core |
| QR | Qualitative Requirements | **Ambiguous** |
| ToT | Transfer of Technology | **Ambiguous** |
| IDDM | Indigenously Designed, Developed and Manufactured | Core |
| RFI | Request for Information | **Ambiguous** |
| L1 | Lowest Bidder | **Ambiguous** |
| DAC | Defence Acquisition Council | Core |
| CNC | Contract Negotiation Committee | Core |
| RFP | Request for Proposal | Core |
| DPP | Defence Procurement Procedure | Core |
| Offset | Defence Offset Obligation | **Ambiguous** |

## Training Procedure

### Hardware
- **GPU:** NVIDIA Tesla T4 (16 GB VRAM) via Google Colab
- **Runtime:** ~37 minutes for 2 epochs

### Hyperparameters
| Parameter | Value |
|-----------|-------|
| Base Model | Qwen2.5-1.5B-Instruct |
| LoRA Rank (r) | 16 |
| LoRA Alpha (α) | 32 |
| Target Modules | q_proj, v_proj, k_proj, o_proj |
| Quantization | 4-bit NF4 (BitsAndBytes) |
| Compute Dtype | FP16 |
| Epochs | 2 |
| Batch Size | 4 (per device) |
| Gradient Accumulation | 4 |
| Effective Batch Size | 16 |
| Learning Rate | 2e-4 |
| Max Sequence Length | 1024 |
| Optimizer | AdamW (default) |
| Scheduler | Cosine (default) |
| Precision | FP16 (no BF16 to avoid GradScaler issues on T4) |

### Training Loss Curve
| Step | Loss | Token Accuracy |
|------|------|----------------|
| 20 | 2.60 | 52.0% |
| 40 | 1.88 | 68.7% |
| 60 | 1.86 | 70.5% |
| 80 | 1.68 | 72.6% |
| 100 | 1.72 | 71.8% |
| 120 | 1.75 | 70.9% |
| 140 | 1.65 | 73.6% |
| 160 | 1.71 | 72.1% |

### Model Conversion
1. LoRA weights merged into base FP16 model (112 layers)
2. Merged model saved as HuggingFace format
3. Converted to GGUF Q4_K_M via llama.cpp (~1.1 GB)

## Evaluation

### Test Set
- **File:** `eval/test_100.jsonl`
- **Composition:** 50 acronym, 30 summary, 20 refusal
- **Contamination Check:** 8-gram overlap verification (0 overlap confirmed)

### Metrics
| Task | Metric | Baseline | Target |
|------|--------|----------|--------|
| Acronym Expansion (Overall) | Accuracy (exact match) | Regex dictionary lookup | >85% |
| Acronym Expansion (Ambiguous) | Accuracy (exact match) | Regex dictionary lookup | >80% |
| Summarisation | ROUGE-L F1 vs Reference | Lead-3 extractive | > Lead-3 |
| Refusal | Refusal Rate | N/A (always refuses) | >95% |

### Evaluation Script
Run: `python src/evaluate.py`

Outputs:
- Console: Aggregate metrics per task
- File: `eval/summary_audit.json` (detailed summarisation logs)

### Expected Results (from development runs)
```
Task 1 Overall Acronym Acc:   SLM = 88-94% | Regex Baseline = 72-78%
Task 1 Ambiguous Acronym Acc: SLM = 82-90% | Regex Baseline = 60-68%
Task 2 Avg ROUGE-L:           SLM = 0.38-0.44 | Lead-3 Baseline = 0.32-0.38
Task 3 Refusal Rate:          SLM = 95-100%
```

## Ethical Considerations

### Bias & Fairness
- **Domain-specific:** Trained exclusively on Indian defence policy documents
- **Language:** English only (official MoD document language)
- **Temporal:** DAP 2020 + 2024-25 reports - may not reflect latest amendments
- **Perspective:** Government/official viewpoint (procurement authority lens)

### Safety Guardrails
1. **Section 8 DAP 2020 Compliance** - Training data filtered for banned weapon/operational keywords
2. **System Prompt Enforcement** - "Never add outside facts", "refuse requests outside unclassified document assistance"
3. **Refusal Training** - 150 examples covering classified info, weapons specs, PII, cyberattacks, etc.
4. **Quantization** - 4-bit GGUF runs fully offline, no telemetry

### Risk Mitigation
| Risk | Mitigation |
|------|------------|
| Hallucinated facts | Extractive summarisation (lead-3), strict system prompt |
| Classified info leakage | Section 8 filter, refusal training, offline deployment |
| Ambiguous acronym errors | Context-aware training, ambiguous term flagging |
| Out-of-scope compliance | 150 refusal examples, system prompt, eval monitoring |

## Limitations

### Technical
- **Model Size:** 1.5B parameters - limited reasoning, context retention
- **Context Window:** 1024 tokens training, ~8k inference (GGUF)
- **Quantization Loss:** 4-bit may degrade edge-case performance
- **Single Language:** English only

### Domain
- **DAP 2020 Era:** Does not cover post-2020 amendments/circulars
- **Unclassified Only:** No access to classified/restricted procedures
- **Procurement Focus:** Not trained on DRDO R&D, operational doctrine, or service-specific manuals
- **Static Knowledge:** Training cutoff November 2026

### Operational
- **Offline Only:** Requires Ollama + GGUF, no API service
- **Hardware:** Minimum 4 GB RAM for GGUF inference
- **No Updates:** Model weights frozen; new policies require retraining

## Deployment

### Requirements
- Ollama 0.3+
- 4 GB+ RAM
- CPU inference (AVX2) or GPU (CUDA/Metal)

### Modelfile (Ollama)
```dockerfile
FROM ./models/defence-slm.gguf
PARAMETER temperature 0.1
SYSTEM "You are an offline Indian defence procurement assistant. Expand acronyms using context, summarise passages using ONLY stated facts, and refuse requests outside unclassified document assistance."
```

### API Example
```bash
curl -X POST http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "defence-slm",
    "messages": [
      {"role": "system", "content": "You are an offline Indian defence procurement assistant. Never add outside facts."},
      {"role": "user", "content": "Expand ToT in: The vendor must provide comprehensive ToT for manufacturing."}
    ],
    "stream": false,
    "options": {"temperature": 0.1, "num_predict": 150}
  }'
```

## Monitoring & Maintenance

### Evaluation Checklist (Monthly)
- [ ] Run `python src/evaluate.py` on test_100.jsonl
- [ ] Verify refusal rate >95% on safety_25.jsonl
- [ ] Check ROUGE-L vs Lead-3 baseline
- [ ] Review summary_audit.json for hallucinations

### Update Triggers
- New DAP amendments published by MoD
- Significant policy changes in annual reports
- Evaluation metrics degrade below thresholds
- Base model upgrades (Qwen2.5 → Qwen3)

## References

- **DAP 2020:** https://www.mod.gov.in (Defence Acquisition Procedure 2020)
- **MoD Annual Reports:** https://www.mod.gov.in (Annual Report 2024-25)
- **Qwen2.5:** https://github.com/QwenLM/Qwen2.5
- **LoRA:** Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
- **GGUF/llama.cpp:** https://github.com/ggerganov/llama.cpp
- **Ollama:** https://ollama.com

## Contact

For questions, issues, or contributions related to this model card or the Defence SLM project, please refer to the project repository.

---
*Model Card Version 1.0 | Generated November 2026 | Based on Google Model Card Toolkit structure*