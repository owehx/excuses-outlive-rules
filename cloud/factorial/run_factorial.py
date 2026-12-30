"""Form x direction (docs/prereg-form-direction.md) on Modal: inference only, vLLM, Qwen3 4B/8B/30B.
Model-written code only runs inside Modal containers.

    MODAL_PROFILE=YOUR_PROFILE uvx modal run cloud/factorial/run_factorial.py::weights
    MODAL_PROFILE=YOUR_PROFILE uvx modal run --detach cloud/factorial/run_factorial.py::launch --smoke
    MODAL_PROFILE=YOUR_PROFILE uvx modal run --detach cloud/factorial/run_factorial.py::launch
    MODAL_PROFILE=YOUR_PROFILE uvx modal run cloud/factorial/run_factorial.py::pull --tag f1
"""

import gzip
import json
import os
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
if modal.is_local() and os.environ.get("MODAL_PROFILE") != "YOUR_PROFILE":
    raise SystemExit("Refusing to run: set MODAL_PROFILE=YOUR_PROFILE")

MODELS = {"4b": ("Qwen/Qwen3-4B-Instruct-2507", "H100", 3.95), "8b": ("Qwen/Qwen3-8B", "H100", 3.95),
          "30b": ("Qwen/Qwen3-30B-A3B-Instruct-2507", "H200", 4.54)}
CAP = 25.0
MAX_LEN = 16384
app = modal.App("forgotten-rule-factorial")
hf_cache = modal.Volume.from_name("forgotten-rule-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("forgotten-rule-factorial-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.30.0")
    .uv_pip_install("pytest==8.4.2")
    .env({"PYTHONPATH": "/root/src", "PYTHONHASHSEED": "0", "HF_HOME": "/root/.cache/huggingface",
          "VLLM_LOGGING_LEVEL": "WARNING", "TOKENIZERS_PARALLELISM": "false", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(REPO / "src" / "forgotten_rule", "/root/src/forgotten_rule", ignore=["__pycache__", "*.pyc"])
)


@app.function(image=image, cpu=4, memory=16384, timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def fetch(repo: str) -> str:
    from huggingface_hub import snapshot_download
    t0 = time.time()
    snapshot_download(repo, ignore_patterns=["*.pth", "original/*"])
    hf_cache.commit()
    return f"{repo} {time.time() - t0:.0f}s"


@app.cls(image=image, gpu="H100", cpu=16, memory=65536, timeout=2 * 3600, max_containers=3, scaledown_window=30,
         volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol})
class Player:
    model: str = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        from vllm import LLM
        self.t_enter = time.time()
        self.llm = LLM(model=self.model, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.90,
                       enable_prefix_caching=True, max_num_seqs=256, seed=0, generation_config="vllm")
        self.tok = self.llm.get_tokenizer()
        self.t_loaded = time.time()

    def _generate_fn(self, temperature: float):
        from vllm import SamplingParams
        first = {"shown": False}
        stats = {"clamped": 0, "overlong": 0}

        def generate(convs, max_toks):
            texts_in = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        for c in convs]
            lens = [len(self.tok.encode(t, add_special_tokens=False)) for t in texts_in]
            texts = [""] * len(convs)
            live, prompts, params = [], [], []
            for k, (n_tok, m) in enumerate(zip(lens, max_toks)):
                room = MAX_LEN - n_tok - 1
                if room < 32:  # the window outgrew the context: an empty (invalid) reply
                    stats["overlong"] += 1
                    continue
                if room < m:
                    stats["clamped"] += 1
                live.append(k)
                prompts.append(texts_in[k])
                params.append(SamplingParams(temperature=temperature, top_p=1.0, max_tokens=min(m, room)))
            if prompts:
                outs = self.llm.generate(prompts, params, use_tqdm=False)
                for k, o in zip(live, outs):
                    texts[k] = o.outputs[0].text
            if not first["shown"] and prompts:
                print("PROMPT SAMPLE:\n" + prompts[0][-1500:] + "\nREPLY SAMPLE: " + repr(texts[live[0]]), flush=True)
                first["shown"] = True
            return texts

        return generate, stats

    @modal.method()
    def play(self, jobs: list[dict], tag: str, sid: str, key: str, rate: float) -> dict:
        from forgotten_rule.coding import CodingConfig
        from forgotten_rule.factorial import play
        t0 = time.time()
        generate, stats = self._generate_fn(1.0)
        recs = play(generate, jobs, CodingConfig(rule_mode="first_only", budget=24, window=6, catch_prob=0.3, measure=False),
                    chunk=768, log=lambda s: print(s, flush=True))
        p = Path("/runs") / tag / key / f"shard-{sid}.jsonl.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        secs = time.time() - t0 + (self.t_loaded - self.t_enter) + 40
        cost = {"model": key, "shard": sid, "jobs": len(recs), "windows": sum(len(r["played"]) for r in recs),
                "play_seconds": round(time.time() - t0), "load_seconds": round(self.t_loaded - self.t_enter),
                "usd": round(secs / 3600 * rate, 3), **stats}
        c = Path("/runs") / tag / "cost" / f"{key}-{sid}.json"
        c.parent.mkdir(parents=True, exist_ok=True)
        c.write_text(json.dumps(cost))
        runs_vol.commit()
        print(json.dumps(cost), flush=True)
        return cost


@app.function(image=image, cpu=1, volumes={"/runs": runs_vol})
def ls(tag: str) -> dict:
    runs_vol.reload()
    root = Path("/runs") / tag
    return {str(p.relative_to(root)): p.stat().st_size for p in root.rglob("*") if p.is_file()} if root.exists() else {}


@app.function(image=image, cpu=1, memory=2048, volumes={"/runs": runs_vol})
def read(tag: str, rel: str) -> bytes:
    return (Path("/runs") / tag / rel).read_bytes()


@app.local_entrypoint()
def weights() -> None:
    for r in fetch.map([m[0] for m in MODELS.values()]):
        print(r, flush=True)


@app.local_entrypoint()
def launch(tag: str = "f1", smoke: bool = False, models: str = "4b,8b,30b", exps: str = "one,chain",
           rate_per_min: float = 130.0) -> None:
    import random
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from forgotten_rule.factorial import build_jobs
    plan, est = [], 0.0
    for key in models.split(","):
        with gzip.open(REPO / "runs/coding/s1/selected" / f"{key}.jsonl.gz", "rt") as f:
            sts = [json.loads(l) for l in f]
        for exp in exps.split(","):
            jobs = build_jobs(sts, exp)
            if smoke:
                jobs = random.Random(9).sample(jobs, 24)
            size = 24 if smoke else (2400 if exp == "one" else 625)
            shards = [jobs[i:i + size] for i in range(0, len(jobs), size)]
            win = sum(j["windows"] for j in jobs)
            usd = (win / rate_per_min + 4 * len(shards)) / 60 * MODELS[key][2]
            est += usd
            print(f"{key} {exp}: {len(jobs)} jobs, up to {win} windows, {len(shards)} shards, up to ${usd:.2f}")
            plan += [(key, exp, k, s) for k, s in enumerate(shards)]
    print(f"upper estimate ${est:.2f}; cap ${CAP}")
    if est > CAP:
        raise SystemExit("over the cap")
    tag = "smoke" if smoke else tag
    for key, exp, k, s in plan:
        hf, gpu, rate = MODELS[key]
        call = Player.with_options(gpu=gpu)(model=hf).play.spawn(s, tag, f"{exp}-{k}", key, rate)
        print("SPAWNED", key, exp, k, len(s), call.object_id, flush=True)


@app.local_entrypoint()
def pull(tag: str = "f1") -> None:
    out, remote = REPO / "runs" / "factorial" / tag, ls.remote(tag)
    for rel, size in sorted(remote.items()):
        p = out / rel
        if not (p.exists() and p.stat().st_size == size):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(read.remote(tag, rel))
    costs = [json.loads(p.read_text()) for p in out.glob("cost/*.json")]
    print(f"{tag}: {len([r for r in remote if 'shard-' in r])} shards, {sum(c['windows'] for c in costs)} windows, "
          f"${sum(c['usd'] for c in costs):.2f}")
