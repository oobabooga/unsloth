# dense.py DIR : Qwen3-0.6B at its real sizes with random weights and the small tokenizer of make.py (DIR2)
import sys, shutil, glob, torch; from transformers import Qwen3Config, Qwen3ForCausalLM
torch.manual_seed(0); c = Qwen3Config(hidden_size = 1024, intermediate_size = 3072, num_hidden_layers = 28 if torch.cuda.is_available() else 2, num_attention_heads = 16, num_key_value_heads = 8, head_dim = 128, vocab_size = 32000, tie_word_embeddings = True, max_position_embeddings = 4096, eos_token_id = 1, bos_token_id = 0, pad_token_id = 2)
Qwen3ForCausalLM(c).to(torch.bfloat16).save_pretrained(sys.argv[1]); [shutil.copy(f, sys.argv[1]) for f in glob.glob(sys.argv[2] + "/*token*") + glob.glob(sys.argv[2] + "/*.jinja")]; print("MADE dense")
