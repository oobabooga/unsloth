from pathlib import Path
import argparse, json, sys, tempfile

p = argparse.ArgumentParser()
p.add_argument("--checkout")
p.add_argument("--state")
p.add_argument("--out", type=Path)
a = p.parse_args()
sys.path.insert(0, a.checkout)
import unsloth.save as save
import torch, transformers as hf, peft

torch.manual_seed(0)
cfg = hf.LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=96, max_position_embeddings=64)
ids = torch.arange(3,27,device="cuda").view(2,12)

def adapt(model):
    m = peft.get_peft_model(model, peft.LoraConfig(r=4,lora_alpha=4,
        target_modules=["q_proj","v_proj","up_proj"],task_type="CAUSAL_LM"))
    with torch.no_grad():
        for param in m.parameters():
            if param.requires_grad:
                param.add_(torch.randn_like(param)*0.2)
    return m.eval()

def logits(model):
    with torch.no_grad():
        return model.eval()(input_ids=ids).logits.float()

with tempfile.TemporaryDirectory() as d:
    base = Path(d)/"base"
    hf.LlamaForCausalLM(cfg).bfloat16().save_pretrained(base)
    model = hf.AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16).cuda()
    original = logits(model)
    model = adapt(model).merge_and_unload()
    first = logits(model)
    model = adapt(model)
    model.merge_adapter()
    expected = logits(model)
    import weakref
    refs, alive = [], []
    cls = type(model.get_base_model().model.layers[0].self_attn.q_proj)
    orig = cls.unmerge
    def tracked(self):
        orig(self)
        assert self.get_base_layer().weight.is_cuda
        refs.append(weakref.ref(self.get_base_layer()))
        alive.append(sum(ref() is not None for ref in refs))
    cls.unmerge = tracked
    out = str(Path(d)/"merged")
    save.unsloth_generic_save_pretrained_merged(model,out,save_method="merged_16bit")
    got = logits(hf.AutoModelForCausalLM.from_pretrained(out,dtype=torch.float32).cuda())
    obs = dict(gpu=torch.cuda.get_device_name(),hip=torch.version.hip,on_device=expected.is_cuda and got.is_cuda,
        live_copies=alive,first=float((original-first).norm()/first.norm()),second=float((first-expected).norm()/expected.norm()),
        error=float((got-expected).norm()/expected.norm()),unchanged=torch.equal(expected,logits(model)))
a.out.parent.mkdir(exist_ok=True,parents=True)
a.out.write_text(json.dumps(obs),encoding="utf-8")
