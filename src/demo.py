import json
import time
import urllib.request
import psutil

MODEL_NAME = "defence-slm"
OLLAMA_URL = "http://localhost:11434/api/chat"

def get_ollama_ram_mb():
    total = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        if proc.info["name"] and "ollama" in proc.info["name"].lower():
            total += proc.info["memory_info"].rss
    return total / (1024 * 1024)

print("Offline Defence SLM Ready! Type 'exit' to quit.")
while True:
    q = input("\nAsk a question: ")
    if q.lower() == "exit":
        break

    payload = json.dumps({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": q}],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 150}
    }).encode("utf-8")

    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = max(time.time() - t0, 1e-6)

    tokens = data.get("eval_count", len(data["message"]["content"].split()))
    eval_sec = data.get("eval_duration", dt * 1e9) / 1e9
    ram_mb = get_ollama_ram_mb()

    print("\nAnswer:\n" + data["message"]["content"])
    print(f"[Speed: {tokens / max(eval_sec, 1e-6):.1f} tokens/sec | RAM used: {ram_mb:.0f} MB]")
