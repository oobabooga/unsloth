TITLE = "Qwen4 explicit answer-only labels"
MODE = "differential"
NEEDS = ["linux", "windows"]
ANSWER = "The answer is 4.<|im_end|>"

def gates(obs):
    return [(k, v.get("_probe_rc") == 0 and v.get("special") and
             v.get("lengths", [])[:2] == [48,38] and v.get("kept", [])[1:2] == [ANSWER],
             str(v.get("lengths"))) for k,v in obs.items() if not k.startswith("_")]

def base_shows_defect(base):
    return base["kept"][0] == ""

def head_is_fixed(head):
    return head["kept"] == [ANSWER, ANSWER, "", "Example: <think>text</think>.<|im_end|>"]

def table(obs):
    return "\n".join(f"{k} {v.get('kept')}" for k,v in obs.items() if not k.startswith("_"))
