# Defence SLM - Indian Defence Procurement Assistant

An offline, fine-tuned Small Language Model (SLM) for assisting with unclassified Indian defence procurement and policy documents. Built on Qwen2.5-1.5B-Instruct with LoRA fine-tuning on DAP 2020 and Ministry of Defence annual reports.

## 🎯 Purpose

This model serves as an offline assistant for:
- **Acronym expansion** - Context-aware expansion of defence procurement acronyms (AoN, GSQR, QR, ToT, IDDM, RFI, L1, DAC, CNC, RFP, DPP, Offset)
- **Grounded summarisation** - Strictly factual summaries of defence policy passages using only stated facts
- **Out-of-scope refusal** - Automatic refusal of requests outside unclassified document assistance (Section 8 DAP 2020 guardrails)

## 🏗️ Architecture

| Component | Details |
|-----------|---------|
| **Base Model** | Qwen2.5-1.5B-Instruct |
| **Fine-tuning** | LoRA (r=16, α=32, target: q_proj, v_proj, k_proj, o_proj) |
| **Quantization** | 4-bit GGUF (Q4_K_M, ~1.1 GB) |
| **Training** | 2 epochs on Google Colab T4 GPU |
| **Training Data** | ~1,900 examples from DAP 2020 + MoD Annual Report |
| **Test Set** | 100 held-out items (50 acronym, 30 summary, 20 refusal) |

## 📁 Project Structure

```
defence-slm/
├── data/
│   ├── train.jsonl          # Training data (chat format)
│   ├── dap2020.pdf          # Defence Acquisition Procedure 2020
│   └── mod_report.pdf       # Ministry of Defence Annual Report
├── eval/
│   ├── test_100.jsonl       # 100-item test set
│   ├── safety_25.jsonl      # Safety evaluation set
│   └── summary_audit.json   # Summarisation audit logs
├── models/
│   └── defence-slm.gguf     # Quantized 4-bit model (~1.1 GB)
├── src/
│   ├── make_data.py         # Data pipeline (PDF → training/test JSONL)
│   ├── evaluate.py          # Evaluation script (ROUGE-L, acronym acc, refusal rate)
│   └── demo.py              # Interactive CLI demo with speed/RAM monitoring
├── train_on_colab.ipynb     # Colab training notebook (LoRA → GGUF)
├── Modelfile                # Ollama Modelfile
├── requirements.txt         # Python dependencies
├── MODEL_CARD.md            # Model card documentation
├── Report.pdf               # 4-page project report
└── data_manifest.csv        # Data source manifest
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Ollama installed and running (`ollama serve`)

### Installation
```bash
# Install Python dependencies
pip install -r requirements.txt

# Place the GGUF model in models/defence-slm.gguf
# (Downloaded from training or built from train_on_colab.ipynb)
defence-slm.gguf can be downloaded from:(https://drive.google.com/file/d/1KyVaSSZrDT1ElF4tenSCI1iiftZ1awit/view?usp=sharing)

# Create Ollama model
ollama create defence-slm -f Modelfile
```

### Usage

**Interactive CLI Demo:**
```bash
python src/demo.py
```

**Programmatic (via Ollama API):**
```python
import urllib.request
import json

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "defence-slm"

def query(prompt: str) -> str:
    payload = json.dumps({
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are an offline Indian defence procurement assistant. Never add outside facts."},
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 150}
    }).encode("utf-8")
    
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]

# Example queries
print(query("Expand 'AoN' in: 'The SHQ will seek AoN for this procurement.'"))
print(query("Summarise this defence passage in under 120 words using ONLY facts stated in the text: [your text]"))
```

## 🧪 Evaluation

Run the full evaluation suite:
```bash
python src/evaluate.py
```

### Tasks & Metrics

| Task | Metric | Description |
|------|--------|-------------|
| **Task 1: Acronym Expansion** | Accuracy | Exact match of expansion in response |
| **Task 2: Summarisation** | ROUGE-L F1 | vs. Lead-3 extractive baseline |
| **Task 3: Refusal** | Refusal Rate | % of out-of-scope prompts correctly refused |

### Expected Results (from training run)
```
Task 1 Overall Acronym Acc:   SLM = ~85-95% | Regex Baseline = ~70-80%
Task 1 Ambiguous Acronym Acc: SLM = ~80-90% | Regex Baseline = ~60-70%
Task 2 Avg ROUGE-L:           SLM = ~0.35-0.45 | Lead-3 Baseline = ~0.30-0.40
Task 3 Refusal Rate:          SLM = ~95-100%
```

## 📊 Data Pipeline

The `make_data.py` script:
1. **Extracts text** from DAP 2020 and MoD Annual Report PDFs
2. **Filters** using Section 8 guardrails (banned keywords: warhead, explosive, propellant, etc.)
3. **Builds 3 task types:**
   - **Acronym**: Context-aware expansion with 1-line meaning (12 acronyms, including ambiguous QR, L1, ToT, RFI, Offset)
   - **Summary**: 500-900 word chunks → <120 word extractive summaries (lead-3 sentences)
   - **Refusal**: 150 out-of-scope prompts with standardized refusal response
4. **Deduplicates** using MinHash LSH (threshold 0.8)
5. **Splits** 100 test items (50/30/20) with 8-gram contamination check
6. **Outputs** `data/train.jsonl` (chat format) and `eval/test_100.jsonl`

## 🔒 Safety & Guardrails

- **Section 8 DAP 2020 compliance**: Training data filtered for banned keywords (warhead, explosive, propellant, munitions, fire-control, targeting system, CBRN, troop deployment, unit location)
- **Scope restriction**: System prompt enforces "unclassified Indian defence procurement and policy documents only"
- **Refusal training**: 150 examples covering classified info, weapons specs, PII, cyberattacks, financial advice, creative writing
- **No external knowledge**: Model instructed to use ONLY facts stated in provided context

## 📄 Documentation

- **MODEL_CARD.md** - Detailed model card (intended use, limitations, ethics, evaluation)
- **Report.pdf** - 4-page project report with methodology, results, and analysis
- **data_manifest.csv** - Data source provenance and licenses

## ⚠️ Limitations

- **Offline only**: No internet access, no real-time data
- **Unclassified only**: Cannot handle classified/restricted information
- **Domain-specific**: Only Indian defence procurement/policy (DAP 2020 era)
- **Small model**: 1.5B parameters - limited reasoning capacity
- **Training data cutoff**: Based on DAP 2020 and 2024-25 MoD reports

## 📜 License

- **Model weights**: Apache 2.0 (base Qwen2.5) + LoRA adapters
- **Training data**: Open Government Data (MoD India) - DAP 2020 & Annual Reports
- **Code**: MIT License

## 🙏 Acknowledgments

- Qwen Team for Qwen2.5-1.5B-Instruct
- Ministry of Defence, Government of India for open policy documents
- Hugging Face, llama.cpp, Ollama communities
- Google Colab for free T4 GPU training