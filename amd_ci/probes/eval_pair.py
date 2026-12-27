# SPDX-License-Identifier: AGPL-3.0-only
import argparse, subprocess, importlib.util
import gc, json, os, sys, tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state")
ap.add_argument("--checkout", type=Path)
ap.add_argument("--out", type=Path)
args = ap.parse_args()
if importlib.util.find_spec("lm_eval") is None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "lm-eval[hf]==0.4.13"],
        check=True,
    )
os.environ.update(
    HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", NO_COLOR="1", COLUMNS="180"
)
from unsloth_cli.commands import eval as mod

assert Path(mod.__file__).resolve().is_relative_to(args.checkout.resolve())
import typer
import re
from typer.testing import CliRunner

gpu = True
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

torch.manual_seed(3407)
if gpu:
    assert torch.cuda.is_available()
    print("Device:", torch.cuda.get_device_name(0), flush=True)
else:
    assert not torch.cuda.is_available()

root = Path(tempfile.mkdtemp()).resolve()
base, adapter = root / "base", root / "adapter"
words = ["<pad>", "<bos>", "<eos>", "<unk>", "fact", "red", "blue", "item"]
tok = Tokenizer(
    models.WordLevel({s: i for i, s in enumerate(words)}, unk_token="<unk>")
)
tok.pre_tokenizer = pre_tokenizers.Whitespace()
t = PreTrainedTokenizerFast(
    tokenizer_object=tok,
    bos_token=words[1],
    eos_token=words[2],
    pad_token=words[0],
    unk_token=words[3],
)
t.save_pretrained(base)
model = LlamaForCausalLM(
    LlamaConfig(
        vocab_size=8,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
)
with torch.no_grad():
    for param in model.parameters():
        param.zero_()
    model.model.norm.weight.fill_(1)
    model.model.embed_tokens.weight[[4, 7], 0] = 1
    model.model.embed_tokens.weight[[5, 6], 1] = 1
    model.lm_head.weight[5, 0] = 1
    model.lm_head.weight[2, 1] = 1
model.save_pretrained(base)
model = LlamaForCausalLM.from_pretrained(str(base))
model = get_peft_model(
    model,
    LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=2, target_modules=["lm_head"]),
)
with torch.no_grad():
    head = model.base_model.model.lm_head
    head.lora_A["default"].weight.zero_()
    head.lora_A["default"].weight[0, 0] = 1
    head.lora_B["default"].weight[6, 0] = 3
model.save_pretrained(adapter, save_embedding_layers=False)
del model, head
gc.collect()
data = root / "probe.jsonl"
data.write_text(
    '{"question":"fact","answer":"blue"}\n{"question":"item","answer":"blue"}\n'
)


def score(name, choice, compare=False):
    cli = typer.Typer()
    cli.command()(mod.evaluate)
    out = root / name
    argv = [
        str(choice),
        "--tasks",
        str(data),
        "--backend",
        "hf",
        "--device",
        "cuda" if gpu else "cpu",
        "--batch-size",
        "1",
        "--max-seq-length",
        "320",
        "--no-load-in-4bit",
        "-o",
        str(out),
    ]
    if compare:
        argv += ["--compare-base"]
    res = CliRunner().invoke(cli, argv, catch_exceptions=False)
    print(name, res.exit_code, res.output[-1000:], flush=True)

    return res, out


def value(out, file="results.json"):
    return json.loads((out / file).read_text(encoding="utf-8"))["results"]["probe"][
        "exact_match,strip"
    ]


ra, a = score("adapter_single", adapter)
rb, b = score("base_single", base)
r, p = score("compare", adapter, True)
obs = dict(
    hip=torch.version.hip,
    peak=torch.cuda.max_memory_allocated(),
    single=[value(a), value(b)],
    exit=r.exit_code,
    missing="No such option" in r.output and "--compare-base" in re.sub(r"\x1b\[[0-9;]*m", "", r.output),
)
if r.exit_code == 0:
    (row,) = json.loads((p / "comparison.json").read_text(encoding="utf-8"))
    obs.update(pair=[value(p), value(p, "base_results.json")], delta=row["delta"])
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(obs), encoding="utf-8")
