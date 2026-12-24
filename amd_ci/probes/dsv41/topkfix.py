"""DS_TOPK = plain | checked | cpu: how lowest_index_topk runs (a way round a top-k that this ROCm torch gets wrong)."""
import os
def apply():
    import unsloth.models.deepseek_v41.indexer_score as S
    v = os.environ.get("DS_TOPK", "plain")
    if v == "checked": S._UNIQUE_KEY_MAX = 0
    if v == "cpu":
        real = S._lowest_index_topk
        S._lowest_index_topk = lambda score, k, lens=None: real(score.cpu(), k, None if lens is None else lens.cpu()).to(score.device)
    return v
