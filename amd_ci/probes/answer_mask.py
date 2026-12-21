import argparse
import json
import runpy
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
args = p.parse_args()
runpy.run_path(str(args.checkout / "tests/conftest.py"))
from unsloth_zoo import dataset_utils as du
from huggingface_hub import snapshot_download
from transformers import PreTrainedTokenizerFast

assert Path(du.__file__).resolve().is_relative_to(args.checkout.resolve())
folder = snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["tokenizer-compat/*"],
                           local_dir=args.out.parent / "qwen4_compat", token=False)
tok = PreTrainedTokenizerFast.from_pretrained(Path(folder) / "tokenizer-compat")
mask = du.train_on_responses_only(None, tokenizer=tok, return_function=True,
    instruction_part="<|im_start|>user\n", response_part="</think>")
q = {"role":"user", "content":"What is 2+2?"}
a = {"role":"assistant", "content":"The answer is 4."}
t = dict(a,reasoning_content="Let me calculate 2+2=4.")
chats = [[q,t], [q,a], [dict(q,content="Explain </think> in detail.")],
         [q,dict(t,content="Example: <think>text</think>.")],
         [q,dict(t,reasoning_content="Review <think>x</think>. Then review <think>y</think>.",content="REAL")],
         [q,dict(t,reasoning_content="Review <think>x</think>. I should say 'yes'",content="'yes'")],
         [q,dict(t,reasoning_content="The user asks about </think> so I should say 'yes'",content="'yes'")]]
ids = [tok(tok.apply_chat_template(c, tokenize=False), add_special_tokens=False).input_ids for c in chats]
labels = mask({"input_ids":ids})["labels"]
kept = [tok.decode([i for i in row if i!=-100]) for row in labels]
tok.pad_token = tok.eos_token
mask = du.train_on_responses_only(None, tokenizer=tok, return_function=True,
    instruction_part="<|im_start|>user\n", response_part="</think>")
cut = tok("<|im_start|>assistant\n<think>The user mentions </think> so I should check my notes.",add_special_tokens=False).input_ids
pad = mask({"input_ids":[cut+[tok.pad_token_id]*2],"attention_mask":[[1]*len(cut)+[0,0]]})["labels"][0]
exact = du.train_on_responses_only(None, tokenizer=tok, return_function=True,
    instruction_part="<|im_start|>user\n", response_part="</think>\n\n")
formatted = tok("<|im_start|>assistant\n<think>The opening tag is <think></think>\n\nThe closing tag is:</think>.<|im_end|>",add_special_tokens=False).input_ids
result = exact({"input_ids":[formatted]})["labels"][0]
kept.append(tok.decode([i for i in result if i!=-100]))
args.out.write_text(json.dumps(dict(kept=kept, lengths=list(map(len,ids)),pad_count=sum(i!=-100 for i in pad),
    special=tok.added_tokens_decoder[248069].special)),encoding="utf-8")
