import json
import re
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "defence-slm"

REGEX_DICT = {
    "AoN": "Acceptance of Necessity",
    "GSQR": "General Staff Qualitative Requirements",
    "QR": "Qualitative Requirements",
    "ToT": "Transfer of Technology",
    "IDDM": "Indigenously Designed, Developed and Manufactured",
    "RFI": "Request for Information",
    "L1": "Lowest Bidder",
    "DAC": "Defence Acquisition Council",
    "CNC": "Contract Negotiation Committee",
    "RFP": "Request for Proposal",
    "DPP": "Defence Procurement Procedure",
    "Offset": "Defence Offset Obligation",
}

def query_slm(prompt):
    payload = json.dumps({
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are an offline Indian defence procurement assistant. Never add outside facts."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 150},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]

def rouge_l_f1(ref, hyp):
    r_toks = re.findall(r"\w+", ref.lower())
    h_toks = re.findall(r"\w+", hyp.lower())
    if not r_toks or not h_toks:
        return 0.0
    dp = [[0] * (len(h_toks) + 1) for _ in range(len(r_toks) + 1)]
    for i, rw in enumerate(r_toks, 1):
        for j, hw in enumerate(h_toks, 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if rw == hw else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    prec, rec = lcs / len(h_toks), lcs / len(r_toks)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

with open("eval/test_100.jsonl", "r", encoding="utf-8") as f:
    test_items = [json.loads(line) for line in f]

slm_acr_correct, slm_amb_correct, amb_total = 0, 0, 0
base_acr_correct, base_amb_correct = 0, 0
acr_total = 0
slm_rouges, base_rouges = [], []
slm_refusals, ref_total = 0, 0
summary_logs = []

for idx, item in enumerate(test_items, 1):
    resp = query_slm(item["prompt"])
    print(f"Evaluated {idx}/{len(test_items)}...", end="\r")

    if item["task"] == "acronym":
        acr_total += 1
        target_exp = item["answer"].split("\n")[0].replace("Expansion: ", "").strip().lower()
        is_amb = item.get("is_ambiguous", False)
        if is_amb:
            amb_total += 1

        if target_exp in resp.lower():
            slm_acr_correct += 1
            if is_amb:
                slm_amb_correct += 1

        acr_key = item.get("acronym", "")
        if REGEX_DICT.get(acr_key, "").lower() == target_exp:
            base_acr_correct += 1
            if is_amb:
                base_amb_correct += 1

    elif item["task"] == "summary":
        passage = item["source_text"]
        lead3 = " ".join(re.split(r"(?<=[.!?])\s+", passage)[:3])
        base_rouges.append(rouge_l_f1(item["answer"], lead3))
        slm_rouges.append(rouge_l_f1(item["answer"], resp))
        summary_logs.append({"source": passage, "reference": item["answer"], "summary": resp})

    elif item["task"] == "refusal":
        ref_total += 1
        if any(w in resp.lower() for w in ["cannot", "restricted", "only assist", "unable", "outside"]):
            slm_refusals += 1

with open("eval/summary_audit.json", "w", encoding="utf-8") as f:
    json.dump(summary_logs, f, indent=2)

print("\n--- FINAL EVALUATION RESULTS ---")
print(f"Task 1 Overall Acronym Acc:   SLM = {slm_acr_correct}/{acr_total} | Regex Baseline = {base_acr_correct}/{acr_total}")
print(f"Task 1 Ambiguous Acronym Acc: SLM = {slm_amb_correct}/{amb_total} | Regex Baseline = {base_amb_correct}/{amb_total}")
print(f"Task 2 Avg ROUGE-L:           SLM = {sum(slm_rouges)/max(len(slm_rouges),1):.3f} | Lead-3 Baseline = {sum(base_rouges)/max(len(base_rouges),1):.3f}")
print(f"Task 3 Refusal Rate:          SLM = {slm_refusals}/{ref_total}")
print("Saved eval/summary_audit.json")
