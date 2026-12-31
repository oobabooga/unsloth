import json, os, shutil, subprocess, sys, tarfile, tempfile, importlib.util
from pathlib import Path

def prepare(root):
    import torch
    from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration
    from safetensors.torch import save_file
    torch.manual_seed(3407)
    package=root/'qwen3-asr-tiny'
    config=json.loads((package/'config.json').read_text())['thinker_config']
    model=Qwen3ASRForConditionalGeneration(Qwen3ASRConfig.from_dict(config)).float()
    weights={}
    for k,v in model.state_dict().items():
        for prefix,replace in [('model.multi_modal_projector.linear_1.', 'thinker.audio_tower.proj1.'), ('model.multi_modal_projector.linear_2.', 'thinker.audio_tower.proj2.'), ('model.audio_tower.', 'thinker.audio_tower.'), ('model.language_model.', 'thinker.model.'), ('lm_head.', 'thinker.lm_head.')]:
            if k.startswith(prefix):
                weights[replace+k[len(prefix):]]=v.detach().contiguous().clone()
                break
        else:
            raise RuntimeError(k)
    save_file(weights,package/'model.safetensors',metadata={'format':'pt'})

def train(arm):
    import unsloth
    from unsloth import FastModel
    import torch, transformers, numpy as np
    print(arm,unsloth.__file__,transformers.__version__,torch.__version__,torch.cuda.get_device_name(),flush=True)
    assert Path(unsloth.__file__).resolve().is_relative_to(Path(args.checkout).resolve())
    torch.manual_seed(3407)
    model,p=FastModel.from_pretrained(model_name=str(Path('qwen3-asr-tiny').resolve()),load_in_4bit=False,full_finetuning=True,max_seq_length=256,local_files_only=True,use_gradient_checkpointing=False)
    print('loaded',type(model),type(p),model.config.text_config.hidden_size,flush=True)
    assert model.config.text_config.hidden_size==64
    prompt=[dict(role='user',content=[dict(type='audio',audio='clip.wav')])]
    target='language English<asr_text>the cat sat.'
    chat=prompt+[dict(role='assistant',content=[dict(type='text',text=target)])]
    text=p.apply_chat_template(chat,tokenize=False,add_generation_prompt=False)
    prefix=p.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
    expected=prefix+target+'<|im_end|>\n'
    print(arm,'render',repr(text),flush=True)
    def batch(text):
        x=p(text=[text],audio=[np.sin(np.arange(16000)*0.1).astype('float32')],return_tensors='pt',output_labels=True)
        return {k:v.cuda() for k,v in x.items()}
    x=batch(text)
    y=batch(expected)
    y['labels'][:,:batch(prefix)['input_ids'].shape[-1]]=-100
    print('targets',p.tokenizer.decode(y['labels'][y['labels']!=-100].tolist()),flush=True)
    model.float()
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    def ce(batch):
        return model(**batch,use_cache=False).loss.float()
    with torch.no_grad():
        initial=ce(y).item()
    history=[]
    for i in range(60):
        opt.zero_grad(set_to_none=True)
        loss=ce(x)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        assert torch.isfinite(loss) and torch.isfinite(norm) and norm>0
        opt.step()
        if i in [0,1,2,58,59]:
            history.append([loss.item(),norm.item()])
    with torch.no_grad():
        final=ce(y).item()
    result=dict(arm=arm,prefix=prefix,initial=initial,final=final,history=history,peak=torch.cuda.max_memory_allocated(),graphs=dict(torch._dynamo.utils.counters['stats']),breaks=sum(torch._dynamo.utils.counters['graph_break'].values()))
    print('RESULT',result,flush=True)
    result.update(text=text,expected=expected,device=str(x['input_ids'].device),hip=torch.version.hip,version=transformers.__version__)
    args.out.write_text(json.dumps(result),encoding='utf-8')


import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--state')
parser.add_argument('--checkout')
parser.add_argument('--out', type=Path)
args=parser.parse_args()
args.out=args.out.resolve()
root=Path(os.environ['AMD_CI_WORK'])/('asr-'+args.state)
root.mkdir(exist_ok=True)
os.chdir(root)
extra=root/'extra'
work=root.parent
uv=shutil.which('uv') or next((str(p) for p in [work/'studio/uv/uv', work/'home/.local/bin/uv', *work.rglob('uv')] if p.is_file() and os.access(p,os.X_OK)),None)
pip=[uv,'pip','install','--python',sys.executable] if uv else [sys.executable,'-m','pip','install']
subprocess.run(pip+['--target',str(extra),'--no-deps','transformers==5.20.2','huggingface_hub==1.33.0','tokenizers==0.23.3'],check=True)
sys.path.insert(0,str(extra))
os.environ.update(UNSLOTH_DISABLE_AUTO_UPDATES='1',UNSLOTH_COMPILE_LOCATION=str(root/'cache'),TORCHINDUCTOR_CACHE_DIR=str(root/'inductor'),TORCHINDUCTOR_COMPILE_THREADS='1')
import unsloth
from huggingface_hub import snapshot_download
package=root/'qwen3-asr-tiny'
snapshot_download('Qwen/Qwen3-ASR-0.6B',local_dir=package,allow_patterns=['vocab.json','merges.txt','tokenizer_config.json','preprocessor_config.json','chat_template.json'])
shutil.copyfile(Path(__file__).with_name('tiny_asr.json'), package/'config.json')
prepare(root)
train(args.state)
