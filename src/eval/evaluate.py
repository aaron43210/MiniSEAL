# src/eval/evaluate.py
# Eval a trained Qwen(+LoRA) model: Exact Match + token-F1 over a prompt/response JSONL.
# Run: python3.9 -m src.eval.evaluate --adapter model_weights/dgx_sft_rag/final_adapter \
#          --data data/alignment/sft.jsonl --max 200
import argparse, json, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.common.metrics import token_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="PEFT adapter dir (omit = base model)")
    ap.add_argument("--data", required=True, help="JSONL rows with prompt/response")
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32).to(dev)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()][:a.max]
    assert rows, "no eval rows in --data"
    em = f1 = 0.0
    for r in rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(input_ids=ids, do_sample=False,
                                 max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
        pred = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        ref = str(r["response"]).strip()
        em += (pred == ref)
        f1 += token_f1(pred, ref)
    n = len(rows)
    print(json.dumps({"n": n, "exact_match": round(em / n, 4),
                      "token_f1": round(f1 / n, 4), "adapter": a.adapter or "base"}, indent=2))


if __name__ == "__main__":
    main()
