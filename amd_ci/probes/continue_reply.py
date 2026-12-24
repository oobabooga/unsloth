"""A reply cut before a word and continued, on real transformers (or MLX) models: does the joined text keep its spaces and line breaks?
usage: STUDIO_BACKEND=<tree>/studio/backend python continue_reply.py OUT REPO[,REPO...]"""
import json, os, sys, tempfile
os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="conthome_")
sys.path.insert(0, os.environ["STUDIO_BACKEND"])
from core.inference.orchestrator import InferenceOrchestrator
from utils.models.model_config import ModelConfig
print("TREE", sys.modules["core.inference.orchestrator"].__file__, flush=True)
ASK = ["Write a Python function that returns the even numbers of a list. Code only.", "Write a Python function that counts the words of a text. Code only.", "Write a Python function that transposes a matrix given as a list of rows. Code only.",
       "Explain in one paragraph why the sky is blue.", "Explain in one paragraph how a bicycle stays upright.", "List five fruits, one per line, with one fact about each.",
       "Write a short story about a lighthouse keeper.", "Write a small HTML page with a heading and a table of three cities."]
def main():
    rows = []
    for repo in sys.argv[2].split(","):
        be = InferenceOrchestrator(); ok = be.load_model(ModelConfig.from_identifier(repo), max_seq_length=4096, load_in_4bit=False); info = be.models.get(be.active_model_name) or {}
        print("LOADED", ok, repo, "mlx", bool(info.get("is_mlx")), "vision", bool(info.get("is_vision")), flush=True)
        if not ok: raise SystemExit("FATAL: not loaded")
        def say(messages, n, go_on=False):
            text = ""
            for part in be.generate_chat_response(messages=messages, temperature=0.0, max_new_tokens=n, enable_thinking=False, continue_final_message=go_on):
                if isinstance(part, str): text = part
            return text
        for k, ask in enumerate(ASK):
            user = {"role": "user", "content": ask}; whole = say([user], 160); think = whole.rfind("</think>"); start = think + 8 if think >= 0 else 0
            gaps = [i for i in range(start + 20, len(whole) - 40) if whole[i] in " \n" and not whole[i - 1].isspace() and "```" not in whole[i - 12:i]]
            for kind in (" ", "\n"):
                at = [i for i in gaps if whole[i] == kind]
                for i in [at[len(at) * q // 4] for q in (1, 2, 3)] if len(at) >= 4 else at[:3]:
                    on = say([user, {"role": "assistant", "content": whole[start:i].lstrip()}], 24, True)
                    rows.append(dict(repo=repo, ask=k, kind="space" if kind == " " else "line break", at=i, before=whole[max(0, i - 24):i], was=whole[i:i + 24], now=on[:40], kept=on[:1].isspace(), glued=whole[i - 1].isalnum() and on[:1].isalnum()))
                    print("ROW", json.dumps(rows[-1], ensure_ascii=False), flush=True)
        be.unload_model(be.active_model_name)
    json.dump(rows, open(sys.argv[1], "w"), ensure_ascii=False)


if __name__ == "__main__":  # the model's process imports this file again
    main()
