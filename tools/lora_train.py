"""Build a Kaggle 4x L4 kernel that trains a LoRA adapter for E4B on tokenized SFT data (own code, no peft).

Usage:
  .venv/Scripts/python tools/lora_train.py --dataset YOUR_KAGGLE_USERNAME/gemma4-e4b-sft --name e4b-sft-v1
      [--rank 16] [--alpha 8] [--lr 1e-4] [--accum 8] [--epochs 1] [--max-train-minutes 45]
  .venv/Scripts/kaggle.exe kernels push -p dist/lora-train -t 5400   (kernel gemma4-lora-<name>)

The data is train.jsonl.gz from tools/sft_tokenize.py (token ids plus the spans to train on, rendered
exactly as vLLM renders the scorer's requests) in a private Kaggle dataset (kernel source is capped at
1 MB):
  .venv/Scripts/kaggle.exe datasets create -p DIR   (DIR: train.jsonl.gz + dataset-metadata.json)
In the kernel:
1. Install the competition wheelhouse (transformers 5.13.1, compressed-tensors) offline.
2. Load the QAT checkpoint with its int4 weights decompressed to bf16 (official compressed-tensors path,
   or a manual dequantizer if that fails) and replace each decompressed layer by a plain bf16 Linear, so
   the trained base is the function vLLM serves. Vision and audio towers are dropped.
3. Wrap the 258 language-model projections named in the checkpoint (the set the LoRA probe proved vLLM
   loads) with rank-r LoRA (A kaiming-uniform, B zero, scale alpha/r, fp32 weights), then split the model
   over the 4 GPUs (layers in sequence; accelerate dispatch with the model's own skip keys, so the shared
   KV states of the 18 KV-shared layers are passed by reference). --replicas 4 instead puts a full copy
   on each GPU (the 2.8B-param per-layer embedding table stays on CPU, shared) and trains on 4 sequences
   at once, summing the LoRA gradients on GPU 0; the first run measured 400 tokens/s sequentially.
4. Gate: mean NLL of the base model on held-out target tokens must be low (the data is the model's own
   output); a high value means the weights or the rendering are wrong and the run stops.
5. Train one pass with gradient checkpointing: loss only on the target spans (logits computed in chunks
   only at those positions, with the final logit softcap), token-weighted over `accum` sequences per
   update, AdamW, warmup then cosine decay, gradient clip 1.0, a wall-clock budget.
6. Held-out NLL after training; save the adapter at half and at the end in the PEFT layout the probe
   proved (base_model.model.<module>.lora_A/B.weight, bf16, adapter_config.json).
Outputs in /kaggle/working: adapters/<name>[-half]/, train_log.jsonl, result.json, run.log.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from package import KAGGLE_USER

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

TEMPLATE = r'''
import glob, gzip, json, math, os, pathlib, random, re, subprocess, sys, time
T0 = time.time()
CFG = json.loads(__CFG__)
W = pathlib.Path("/kaggle/working")
LOG = open(W / "run.log", "a", buffering=1)
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n")
def sh(cmd, timeout=None, check=False):
    log("$", cmd[:200]); r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout[-2000:] + ("\n" + r.stderr[-2000:] if r.stderr.strip() else "")).strip()
    if out: log(out)
    if check and r.returncode != 0: raise SystemExit(f"failed rc={r.returncode}: {cmd[:120]}")
    return r
def first(pattern):
    hits = sorted(glob.glob(pattern, recursive=True)); return hits[0] if hits else None
RESULT = {"cfg": CFG}
def finish(status, **kw):
    RESULT.update(kw); RESULT["status"] = status; RESULT["minutes"] = round((time.time() - T0) / 60, 1)
    json.dump(RESULT, open(W / "result.json", "w"), indent=1); log("RESULT", status, json.dumps(kw)[:1500])

sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"); sh("free -g")
ngpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
if ngpu < 4:
    log(f"FATAL: {ngpu} GPUs"); finish("no_gpus"); sys.exit(0)
WHEELHOUSE = pathlib.Path(first("/kaggle/input/**/swegemma-*.whl")).parent
cfgs = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if CFG["model"] in p.lower()]
assert cfgs, CFG["model"] + " weights not attached"
MODEL_PATH = str(pathlib.Path(sorted(cfgs)[0]).parent)
DATA = first("/kaggle/input/**/train.jsonl.gz") or first("/kaggle/input/**/train.jsonl")  # Kaggle may unpack .gz
if not DATA:
    sh("find /kaggle/input -maxdepth 4 | grep -v wheelhouse | head -40"); finish("no_data"); sys.exit(0)
log("MODEL", MODEL_PATH, "DATA", DATA)
os.environ.update({"TRANSFORMERS_NO_TF": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false"})
tv = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True).stdout.strip()
if not tv.startswith("2.10.0"):
    log(f"FATAL: image has torch {tv}, the wheelhouse needs 2.10.0"); finish("bad_torch"); sys.exit(0)
for pth in glob.glob("/usr/local/lib/python*/dist-packages/*cutlass*.pth"):
    try: os.unlink(pth)
    except OSError: pass
tmp = pathlib.Path("/tmp/wheelhouse"); tmp.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob("*.whl"):
    if "cutlass" in w.name.lower(): continue
    name = w.name.replace("cu128", "+cu128") if ("cu128" in w.name and "+" not in w.name) else w.name
    if not (tmp / name).exists(): os.symlink(w, tmp / name)
sh(f"{sys.executable} -m pip install -q --no-deps --force-reinstall {' '.join(sorted(str(w) for w in tmp.glob('*.whl')))}", timeout=3600, check=True)

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
log("torch", torch.__version__, "transformers", transformers.__version__)
try:
    import accelerate; from accelerate import dispatch_model
    log("accelerate", accelerate.__version__)
except Exception as e:
    log("FATAL: accelerate missing", e); finish("no_accelerate"); sys.exit(0)

# --- 1. The 258 language-model projections the checkpoint quantizes (the set vLLM accepted LoRA for).
PAT = re.compile(r"^(model\.language_model\.layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj)\.weight_shape$")
TARGETS = set()
for f in sorted(glob.glob(MODEL_PATH + "/*.safetensors")):
    with safe_open(f, framework="pt") as st:
        TARGETS |= {m.group(1) for k in st.keys() if (m := PAT.match(k))}
log("target projections:", len(TARGETS))

# --- 2. Load with int4 weights decompressed to bf16.
from transformers import AutoConfig, Gemma4ForConditionalGeneration
def load_official():
    from transformers import CompressedTensorsConfig
    return Gemma4ForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, quantization_config=CompressedTensorsConfig(run_compressed=False),
        attn_implementation="sdpa", device_map="cpu")
def load_manual():
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    config = AutoConfig.from_pretrained(MODEL_PATH)
    if hasattr(config, "quantization_config"): delattr(config, "quantization_config")
    config._attn_implementation = "sdpa"
    m = Gemma4ForConditionalGeneration._from_config(config, dtype=torch.bfloat16)
    state = {}
    for f in sorted(glob.glob(MODEL_PATH + "/*.safetensors")):
        with safe_open(f, framework="pt") as st:
            keys = set(st.keys())
            for k in keys:
                if k.endswith(".weight_packed"):
                    b = k[: -len(".weight_packed")]
                    shape = torch.Size(st.get_tensor(b + ".weight_shape").tolist())
                    q = unpack_from_int32(st.get_tensor(k), 4, shape).to(torch.bfloat16)
                    s = st.get_tensor(b + ".weight_scale").to(torch.bfloat16)
                    state[b + ".weight"] = q * s.repeat_interleave(shape[1] // s.shape[1], dim=1)
                elif not re.search(r"\.weight_(scale|shape|zero_point|g_idx)$", k):
                    state[k] = st.get_tensor(k)
    missing, unexpected = m.load_state_dict(state, strict=False)
    log("manual load: missing", [x for x in missing][:8], len(missing), "unexpected", list(unexpected)[:8], len(unexpected))
    m.tie_weights()
    return m
ts = time.time()
try:
    model = load_official(); RESULT["load_path"] = "official"
except Exception as e:
    log("official load failed:", type(e).__name__, str(e)[:600]); model = load_manual(); RESULT["load_path"] = "manual"
log(f"loaded ({RESULT['load_path']}) in {time.time() - ts:.0f}s")
# Plain bf16 Linear in place of every decompressed module, so no quantization wrapper stays in the forward.
n_plain = 0
for name, mod in list(model.named_modules()):
    if hasattr(mod, "quantization_scheme") and isinstance(getattr(mod, "weight", None), torch.Tensor) and mod.weight.dim() == 2:
        lin = nn.Linear(mod.weight.shape[1], mod.weight.shape[0], bias=getattr(mod, "bias", None) is not None, dtype=torch.bfloat16)
        lin.weight = nn.Parameter(mod.weight.detach().to(torch.bfloat16), requires_grad=False)
        if lin.bias is not None: lin.bias = nn.Parameter(mod.bias.detach().to(torch.bfloat16), requires_grad=False)
        parent, _, child = name.rpartition("."); setattr(model.get_submodule(parent), child, lin); n_plain += 1
log("replaced", n_plain, "decompressed modules by plain Linear")
for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
    if getattr(model.model, attr, None) is not None: setattr(model.model, attr, None)
for p in model.parameters(): p.requires_grad_(False)
dtypes = {str(p.dtype) for p in model.parameters()}
log("parameter dtypes", dtypes, "params", sum(p.numel() for p in model.parameters()) / 1e9, "B")
if any(p.dtype not in (torch.bfloat16, torch.float32) for p in model.parameters()):
    finish("bad_dtypes", dtypes=sorted(dtypes)); sys.exit(0)

# --- 3. LoRA on the target projections.
R, ALPHA = CFG["rank"], CFG["alpha"]
class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__(); self.base = base
        self.lora_A = nn.Parameter(torch.empty(R, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, R, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5)); self.scale = ALPHA / R
    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale
LORA = {}
for name in sorted(TARGETS):
    mod = model.get_submodule(name)
    assert isinstance(mod, nn.Linear), (name, type(mod))
    parent, _, child = name.rpartition("."); w = LoRA(mod); setattr(model.get_submodule(parent), child, w); LORA[name] = w
log("LoRA modules", len(LORA), "trainable params", sum(w.lora_A.numel() + w.lora_B.numel() for w in LORA.values()) / 1e6, "M")

# --- Placement. replicas=1: one model split over the 4 GPUs (layers in sequence, one GPU busy at a time).
# replicas=N: a full copy per GPU, sequences in parallel, LoRA gradients summed on GPU 0; the 2.8B-param
# per-layer embedding table (a lookup) stays on CPU, shared, so each copy fits in an L4.
REPS = []
lm0 = model.model.language_model
if CFG["replicas"] <= 1:
    L = len(lm0.layers)
    per = [4] + [math.ceil((L - 4) / 3)] * 3
    dm, k = {}, 0
    for dev, n in enumerate(per):
        for _ in range(n):
            if k < L: dm[f"model.language_model.layers.{k}"] = dev; k += 1
    for name, _ in model.named_children():
        if name != "model": dm[name] = 0
    for name, _ in model.model.named_children():
        if name != "language_model": dm[f"model.{name}"] = 0
    for name, _ in lm0.named_children():
        if name != "layers": dm[f"model.language_model.{name}"] = 0
    dm["model.language_model.norm"] = 3
    for pname, _ in list(model.named_parameters()) + list(model.named_buffers()):
        if not any(pname == k or pname.startswith(k + ".") for k in dm):
            dm[pname] = 0; log("device map: placing stray tensor", pname, "on gpu0")
    model = dispatch_model(model, device_map=dm, main_device=0, skip_keys=getattr(model, "_skip_keys_device_placement", None))
    log("device map:", {d: sum(1 for v in dm.values() if v == d) for d in range(4)})
    REPS.append({"model": model, "lora": LORA, "dev": model.lm_head.weight.device, "ple": None})
else:
    import copy, threading
    PLE = lm0.embed_tokens_per_layer
    lm0.embed_tokens_per_layer = None
    n_rep = min(CFG["replicas"], torch.cuda.device_count())
    copies = [model] + [copy.deepcopy(model) for _ in range(n_rep - 1)]
    for d, m in enumerate(copies):
        m.to(f"cuda:{d}")
        REPS.append({"model": m, "lora": {name: m.get_submodule(name) for name in LORA}, "dev": torch.device(f"cuda:{d}"), "ple": PLE})
    LORA = REPS[0]["lora"]
    log("replicas:", n_rep, "per-layer embedding table on CPU:", tuple(PLE.weight.shape))
for d in range(4): log(f"gpu{d} allocated {torch.cuda.memory_allocated(d) / 2**30:.1f} GiB")
for r in REPS:
    r["model"].config.use_cache = False
    r["model"].gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    r["model"].train()
    r["lm"] = r["model"].model.language_model
    r["head"] = r["model"].lm_head.weight
CAP = REPS[0]["model"].config.get_text_config().final_logit_softcapping

def chunk_nll(h, y, w):
    logits = F.linear(h, w).float()
    if CAP: logits = torch.tanh(logits / CAP) * CAP
    return F.cross_entropy(logits, y, reduction="sum")
def seq_nll(ex, grad, rep=None):
    rep = rep or REPS[0]; dev, lm = rep["dev"], rep["lm"]
    ids_cpu = torch.tensor(ex["ids"], dtype=torch.long)[None]
    ids = ids_cpu.to(dev)
    pos = torch.tensor([p for s, e in ex["spans"] for p in range(s - 1, e - 1)], device=dev)
    y = ids[0, pos + 1]
    with torch.set_grad_enabled(grad):
        if rep["ple"] is None:
            out = lm(input_ids=ids, use_cache=False)
        else:
            with torch.no_grad():
                pli = rep["ple"](ids_cpu).reshape(1, ids.shape[1], lm.config.num_hidden_layers, lm.hidden_size_per_layer_input).to(dev)
            out = lm(inputs_embeds=lm.embed_tokens(ids), per_layer_inputs=pli, use_cache=False)
        h = out.last_hidden_state[0].to(dev)[pos]
        total = 0.0
        for c in range(0, len(pos), 1024):
            if grad: total = total + checkpoint(chunk_nll, h[c:c + 1024], y[c:c + 1024], rep["head"], use_reentrant=False)
            else: total = total + chunk_nll(h[c:c + 1024], y[c:c + 1024], rep["head"])
    return total, len(pos)
def mean_nll(exs):
    tot, n = 0.0, 0
    for ex in exs:
        l, k = seq_nll(ex, False); tot += float(l); n += k
    return tot / max(n, 1)

# --- Data: hold out whole tasks.
rows = [json.loads(x) for x in (gzip.open(DATA, "rt", encoding="utf-8") if DATA.endswith(".gz") else open(DATA, encoding="utf-8"))]
rows = [r for r in rows if len(r["ids"]) <= CFG["max_len"]]
rng = random.Random(CFG["seed"])
tasks = sorted({r["task"] for r in rows}); rng.shuffle(tasks)
held = set(tasks[: max(2, int(len(tasks) * CFG["heldout_frac"]))])
train = [r for r in rows if r["task"] not in held]; dev = [r for r in rows if r["task"] in held]
log(f"sequences: train {len(train)} dev {len(dev)}; held-out tasks {len(held)}; train tokens {sum(len(r['ids']) for r in train)}, "
    f"target tokens {sum(e - s for r in train for s, e in r['spans'])}")
RESULT.update(train_sequences=len(train), dev_sequences=len(dev), heldout_tasks=sorted(held))

# --- 4. Gate: the base model must fit its own outputs.
ts = time.time(); base_dev = mean_nll(dev); RESULT["base_dev_nll"] = base_dev
log(f"GATE base dev NLL {base_dev:.4f} ({time.time() - ts:.0f}s)")
for d in range(4): log(f"gpu{d} peak {torch.cuda.max_memory_allocated(d) / 2**30:.1f} GiB")
if not (base_dev < CFG["gate_nll"]):
    finish("gate_failed", base_dev_nll=base_dev); sys.exit(0)

# --- 5. Train.
def save(tag):
    d = W / "adapters" / tag; d.mkdir(parents=True, exist_ok=True)
    t = {}
    for name, w in LORA.items():
        t[f"base_model.model.{name}.lora_A.weight"] = w.lora_A.detach().to("cpu", torch.bfloat16).contiguous()
        t[f"base_model.model.{name}.lora_B.weight"] = w.lora_B.detach().to("cpu", torch.bfloat16).contiguous()
    save_file(t, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": CFG["model"], "r": R,
        "lora_alpha": int(ALPHA) if float(ALPHA).is_integer() else ALPHA,
        "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "inference_mode": True, "use_rslora": False,
        "target_modules": sorted({n.rsplit(".", 1)[1] for n in LORA})}, indent=1))
    log("saved adapter", d, f"{(d / 'adapter_model.safetensors').stat().st_size / 1e6:.1f} MB")
params = [p for w in LORA.values() for p in (w.lora_A, w.lora_B)]
opt = torch.optim.AdamW(params, lr=CFG["lr"], betas=(0.9, 0.999), weight_decay=0.0)
order = []
for ep in range(CFG["epochs"]):
    o = list(range(len(train))); rng.shuffle(o); order += o
batches = [order[i:i + CFG["accum"]] for i in range(0, len(order), CFG["accum"])]
total_updates = len(batches); warm = max(1, int(0.1 * total_updates))
def lr_at(u):
    if u < warm: return CFG["lr"] * (u + 1) / warm
    return CFG["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, total_updates - warm))))
log(f"updates {total_updates} (accum {CFG['accum']}), warmup {warm}, replicas {len(REPS)}")
def work(rep, idxs, n_tok, acc):
    try:
        with torch.cuda.device(rep["dev"]):
            for i in idxs:
                try:
                    l, k = seq_nll(train[i], True, rep)
                    (l / n_tok).backward(); acc["loss"] += float(l); acc["tok"] += len(train[i]["ids"])
                except torch.OutOfMemoryError:
                    for w in rep["lora"].values(): w.lora_A.grad = None; w.lora_B.grad = None
                    torch.cuda.empty_cache(); acc["oom"] += 1
                    log("OOM on sequence", train[i]["id"], len(train[i]["ids"]), "on", rep["dev"], "(its replica's grads for this update dropped)")
    except Exception as e:
        acc["err"] = f"{type(e).__name__}: {e}"
tlog = open(W / "train_log.jsonl", "w", buffering=1)
t_train = time.time(); saved_half = False; stopped = None
for u, b in enumerate(batches):
    if (time.time() - t_train) / 60 > CFG["max_train_minutes"]:
        stopped = u; log(f"time budget reached at update {u}/{total_updates}"); break
    for g in opt.param_groups: g["lr"] = lr_at(u)
    n_tok = sum(e - s for i in b for s, e in train[i]["spans"])
    ts = time.time()
    accs = [{"loss": 0.0, "tok": 0, "oom": 0} for _ in REPS]
    if len(REPS) == 1:
        work(REPS[0], b, n_tok, accs[0])
    else:
        ths = [threading.Thread(target=work, args=(r, b[j::len(REPS)], n_tok, accs[j])) for j, r in enumerate(REPS)]
        for t in ths: t.start()
        for t in ths: t.join()
        with torch.no_grad():  # sum the replicas' LoRA gradients into the master copy on GPU 0
            for name, w0 in LORA.items():
                for attr in ("lora_A", "lora_B"):
                    p0 = getattr(w0, attr)
                    for r in REPS[1:]:
                        g = getattr(r["lora"][name], attr).grad
                        if g is None: continue
                        if p0.grad is None: p0.grad = g.to(p0.device).clone()
                        else: p0.grad.add_(g.to(p0.device))
    errs = [a["err"] for a in accs if "err" in a]
    if errs:
        log("WORKER ERROR", errs); save(CFG["name"] + "-partial"); finish("worker_error", errors=errs[:3]); sys.exit(0)
    RESULT["oom"] = RESULT.get("oom", 0) + sum(a["oom"] for a in accs)
    gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    opt.step(); opt.zero_grad(set_to_none=True)
    with torch.no_grad():  # copy the updated master weights to the other replicas
        for r in REPS[1:]:
            for name, w0 in LORA.items():
                w = r["lora"][name]
                w.lora_A.copy_(w0.lora_A); w.lora_B.copy_(w0.lora_B); w.lora_A.grad = None; w.lora_B.grad = None
    loss_sum = sum(a["loss"] for a in accs); seq_tok = sum(a["tok"] for a in accs)
    rec = {"update": u, "lr": lr_at(u), "loss": loss_sum / max(n_tok, 1), "grad_norm": gn, "target_tokens": n_tok,
           "seq_tokens": seq_tok, "tok_per_s": round(seq_tok / (time.time() - ts)), "minutes": round((time.time() - t_train) / 60, 2)}
    tlog.write(json.dumps(rec) + "\n")
    if u < 3 or u % 5 == 0 or u == total_updates - 1:
        log("UPDATE", json.dumps(rec), "peak GiB", [round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in range(4)])
    if not saved_half and u + 1 >= total_updates // 2:
        save(CFG["name"] + "-half"); saved_half = True

# --- 6. Held-out NLL and the final adapter.
save(CFG["name"])
for r in REPS: r["model"].eval()
after = mean_nll(dev)
finish("ok", base_dev_nll=base_dev, final_dev_nll=after, updates_done=stopped if stopped is not None else total_updates,
       total_updates=total_updates, train_minutes=round((time.time() - t_train) / 60, 1),
       peak_gib=[round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in range(4)])
log(f"ALL_DONE after {(time.time() - T0) / 60:.1f} min")
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="private Kaggle dataset holding train.jsonl.gz")
    ap.add_argument("--name", required=True, help="adapter name (also the submission's adapters/<name>)")
    ap.add_argument("--model", default="gemma-4-e4b-it-qat-w4a16-ct")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--max-train-minutes", type=float, default=45)
    ap.add_argument("--heldout-frac", type=float, default=0.08)
    ap.add_argument("--gate-nll", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--replicas", type=int, default=1,
                    help="1: one model split over the GPUs (proven); 4: a copy per GPU, about 4x faster if it fits")
    ap.add_argument("--kaggle-user", default=KAGGLE_USER)
    args = ap.parse_args()
    if "e4b" not in args.model and "e2b" not in args.model:
        raise SystemExit("GPU quota is for small models only (E4B/E2B)")
    if args.alpha / args.rank > 1.0:
        raise SystemExit("keep alpha/r at most 1 (public reports: large LoRA scale broke E4B)")
    cfg = {k: getattr(args, k) for k in ("name", "model", "rank", "alpha", "lr", "accum", "epochs", "max_len",
                                         "max_train_minutes", "heldout_frac", "gate_nll", "seed", "replicas")}
    code = TEMPLATE.replace("__CFG__", json.dumps(json.dumps(cfg)))
    compile(code, "run.py", "exec")
    out = ROOT / "dist" / "lora-train"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code, encoding="utf-8")
    cell = "\n".join([
        "import base64, subprocess, sys",
        f"open('/kaggle/working/run.py', 'wb').write(base64.b64decode('{base64.b64encode(code.encode()).decode()}'))",
        "p = subprocess.Popen([sys.executable, '-u', '/kaggle/working/run.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
        "for line in p.stdout:",
        "    print(line, end='')",
        "print('exit code', p.wait())",
    ])
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    (out / "run.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    # One kernel per adapter, so a later run never overwrites an output that A/Bs attach (e4b-sft-v1 lives
    # in the older gemma4-lora-train).
    slug = "gemma4-lora-" + args.name.replace("_", "-").lower()
    meta = {"id": f"{args.kaggle_user}/{slug}", "title": slug, "code_file": "run.ipynb",
            "language": "python", "kernel_type": "notebook", "machine_shape": "NvidiaL4", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "docker_image": OFFICIAL_IMAGE,
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", args.dataset],
            "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [],
            "model_sources": [f"google/gemma-4/Other/{args.model}/2"]}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out}: {json.dumps(cfg)}; data from {args.dataset}")


if __name__ == "__main__":
    main()
