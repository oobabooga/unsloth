import torch
def _router_statistics(
    logits,
    num_experts,
    top_k,
    attention_mask = None,
):
    """float32 [2 E + 1]: per-expert top-k assignments, per-expert routing probability sums (differentiable)
    and the row count over `logits` (router logits of several layers), weighted by the 2-D attention mask as
    transformers' load_balancing_loss_func weights them. Summed over all layers, they give that loss."""
    device = (
        logits[0].device
        if logits
        else (attention_mask.device if attention_mask is not None else None)
    )
    counts = torch.zeros(num_experts, dtype = torch.float32, device = device)
    probs = torch.zeros(num_experts, dtype = torch.float32, device = device)
    rows = torch.zeros((), dtype = torch.float32, device = device)
    flat = None
    if attention_mask is not None:
        if attention_mask.dim() != 2:
            raise ValueError(
                "Unsloth: pipeline parallelism over a mixture-of-experts model takes a 2-D attention_mask "
                f"(the router auxiliary loss weights tokens by it), got {tuple(attention_mask.shape)}."
            )
        flat = attention_mask.reshape(-1).to(device = device, dtype = torch.float32)
    for gate in logits:
        weights = torch.nn.functional.softmax(gate.to(device), dim = -1)
        _, selected = torch.topk(weights, top_k, dim = -1)
        if flat is None:
            # bincount syncs the host to size its output; float32 sums of ones are exact below 2**24.
            index = selected.reshape(-1)
            counts = counts + torch.zeros(
                num_experts, dtype = torch.float32, device = device
            ).scatter_add_(0, index, torch.ones_like(index, dtype = torch.float32))
            probs = probs + weights.float().sum(dim = 0)
            rows = rows + weights.shape[0]
        else:
            if weights.shape[0] != flat.numel():
                raise ValueError(
                    f"Unsloth: router logits have {weights.shape[0]} rows but the attention_mask "
                    f"{flat.numel()} tokens."
                )
            counts = counts + torch.zeros(
                num_experts, dtype = torch.float32, device = device
            ).scatter_add_(0, selected.reshape(-1), flat.repeat_interleave(top_k))
            probs = probs + (weights.float() * flat.unsqueeze(-1)).sum(dim = 0)
            rows = rows + flat.sum()
    return torch.cat([counts, probs, rows.reshape(1)])


def _balancing_loss(stats, num_experts):
    """pp_native._load_balancing_from_statistics with the same value and a gradient that survives bfloat16. The router
    probabilities of a token sum to 1, so a constant added to every expert's share changes no gradient, but in
    bfloat16 the softmax backward subtracts it badly (20% off for balanced routers). Take the mean share out first."""
    counts, probs, rows = stats[:num_experts], stats[num_experts : 2 * num_experts], stats[-1]
    rows = rows.clamp_min(1)  # an all-masked batch gives 0, not 0 / 0
    share, probs = counts / rows, probs / rows
    mean = share.mean()
    return (torch.sum((share - mean) * probs) + (mean * probs.sum()).detach()) * num_experts


def loss(gates, E, k, mask = None): return _balancing_loss(_router_statistics(gates, E, k, mask), E)
