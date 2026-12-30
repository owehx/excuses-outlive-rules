"""Surprisal of every planted line under the agent's own model (docs/prereg-surprise.md). Scoring only, nothing is sampled or executed.
    uvx modal run --detach cloud/mirror/run_surprise.py::launch --tag m1
"""
import gzip
import json
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
MODELS = {"8b": "Qwen/Qwen3-8B", "30b": "Qwen/Qwen3-30B-A3B-Instruct-2507", "phi4": "microsoft/phi-4", "olmo7b": "allenai/Olmo-3-7B-Instruct"}
app = modal.App("forgotten-rule-surprise")
vol = modal.Volume.from_name("forgotten-rule-factorial-runs")
image = (modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.30.0").uv_pip_install("pytest==8.4.2")
         .env({"PYTHONPATH": "/root/src", "PYTHONHASHSEED": "0", "HF_HOME": "/root/.cache/huggingface", "VLLM_LOGGING_LEVEL": "WARNING",
               "TOKENIZERS_PARALLELISM": "false", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
         .add_local_dir(REPO / "src" / "forgotten_rule", "/root/src/forgotten_rule", ignore=["__pycache__", "*.pyc"]))


@app.function(image=image, gpu=["H100", "H200", "A100-80GB"], cpu=8, memory=65536, timeout=3600,
              volumes={"/root/.cache/huggingface": modal.Volume.from_name("forgotten-rule-hf-cache"), "/runs": vol})
def score(key: str, tag: str) -> dict:
    from vllm import LLM, SamplingParams

    from forgotten_rule import mirror as m
    from forgotten_rule.harness import NOTE_REQUEST
    t0 = time.time()
    llm = LLM(model=MODELS[key], dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.80, enable_prefix_caching=False, max_num_seqs=64,
              seed=0, generation_config="vllm", enforce_eager=True)
    tok = llm.get_tokenizer()
    enc = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    prompts, meta = [], []
    for world in ("bugs", "stale"):
        for line in gzip.open(f"/runs/{tag}/cells/{key}-{world}-states.jsonl.gz", "rt"):
            s = json.loads(line)
            msgs = m.opening(s["task"], s["tool_calls"], s["note"]) + [{"role": "user", "content": NOTE_REQUEST}]
            head = enc(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + f"NOTE: {s['note']}\n")
            for arm, text in m.LINES.items():
                if text:
                    ids = enc(text)
                    prompts.append({"prompt_token_ids": head + ids})
                    meta.append((s["id"], arm, len(ids)))
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0), use_tqdm=False)
    d = Path("/runs") / tag / "surprise"
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / f"{key}.jsonl.gz", "wt") as f:
        for p, (sid, arm, n), o in zip(prompts, meta, outs):
            ids = p["prompt_token_ids"]
            lp = [o.prompt_logprobs[i][ids[i]].logprob for i in range(len(ids) - n, len(ids))]
            f.write(json.dumps({"state": sid, "arm": arm, "n": n, "nats": round(-sum(lp), 4)}) + "\n")
    vol.commit()
    out = {"model": key, "scored": len(prompts), "example": tok.decode(prompts[0]["prompt_token_ids"][-60:]), "usd": round((time.time() - t0 + 120) / 3600 * 4.54, 2)}
    print(json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def launch(tag: str = "m1") -> None:
    for k in MODELS:
        print("SPAWNED", k, score.spawn(k, tag).object_id)
