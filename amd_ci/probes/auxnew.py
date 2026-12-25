import torch
# Router probabilities handled at once (8 MiB in bfloat16, 8 layers of 2,048 tokens and 256 experts). One layer at a
# time, 40 layers cost 10 ms more per step on a slow CPU; all at once needs more memory for no gain.
_ROUTER_CHUNK = 1 << 22


def _same_shape_runs(logits):
    """`logits` in order, cut where the shape or dtype changes or a run reaches _ROUTER_CHUNK elements."""
    run = []
    for gate in logits:
        if run and (
            gate.shape != run[0].shape
            or gate.dtype != run[0].dtype
            or (len(run) + 1) * gate.numel() > _ROUTER_CHUNK
        ):
            yield run
            run = []
        run.append(gate)
    if run:
        yield run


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
    for gates in _same_shape_runs(logits):
        layers, tokens = len(gates), gates[0].shape[0]
        if flat is not None and tokens != flat.numel():
            raise ValueError(
                f"Unsloth: router logits have {tokens} rows but the attention_mask {flat.numel()} tokens."
            )
        weights = torch.nn.functional.softmax(torch.stack([g.to(device) for g in gates]), dim = -1)
        selected = torch.topk(weights.detach(), top_k, dim = -1).indices.reshape(layers, -1)
        # float32 sums per expert over the layers first: no float32 copy of the probabilities is ever made.
        per_token = weights.sum(dim = 0, dtype = torch.float32)
        # bincount syncs the host to size its output; float32 sums of ones are exact below 2**24.
        if flat is None:
            taken = torch.ones((), dtype = torch.float32, device = device).expand(selected.numel())
            probs = probs + per_token.sum(dim = 0)
            rows = rows + layers * tokens
        else:
            taken = flat.repeat_interleave(top_k).expand(layers, -1).reshape(-1)
            # Not flat @ per_token: autocast runs a matmul in bfloat16.
            probs = probs + (per_token * flat.unsqueeze(-1)).sum(dim = 0)
            rows = rows + layers * flat.sum()
        counts = counts + torch.zeros_like(counts).scatter_add_(0, selected.reshape(-1), taken)
    return torch.cat([counts, probs, rows.reshape(1)])


def _load_balancing_from_statistics(stats, num_experts):
    """The loss from `_router_statistics`, with a gradient that survives bfloat16: a token's router probabilities sum
    to 1, so a constant in every expert's share changes no gradient, but the bfloat16 softmax backward subtracts it
    badly (19% off on a Radeon with 40 layers). The mean share is taken out first."""
    counts, probs, rows = stats[:num_experts], stats[num_experts : 2 * num_experts], stats[-1]
    # An all-masked micro-batch has no routed rows (counts and probs are 0 too): 0, not 0 / 0 = NaN.
    rows = rows.clamp_min(1)
    share, probs = counts / rows, probs / rows
    mean = share.mean()
    return (torch.sum((share - mean) * probs) + (mean * probs.sum()).detach()) * num_experts


def loss(gates, E, k, mask = None): return _load_balancing_from_statistics(_router_statistics(gates, E, k, mask), E)
