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


class _LayerStatistics(torch.autograd.Function):
    """Sums of one run of layers: top-k counts per expert, routing probabilities per expert, both weighted by `flat`.
    Saves the router logits only, which the layers hold anyway: 40 layers of 8,192 tokens and 256 experts would hold
    320 MB of float32 probabilities (autocast runs softmax in float32) until the backward."""

    @staticmethod
    def forward(ctx, flat, num_experts, top_k, *gates):
        ctx.save_for_backward(flat, *gates)
        # Off: the probabilities stay in the logits' own dtype, the sums in float32.
        with torch.autocast(gates[0].device.type, enabled = False):
            weights = torch.softmax(torch.stack(gates), dim = -1)
            selected = torch.topk(weights, top_k, dim = -1).indices.reshape(-1)
            per_token = weights.sum(dim = 0, dtype = torch.float32)
            if flat is None:
                taken = per_token.new_ones(()).expand(selected.numel())
            else:
                taken = flat.repeat_interleave(top_k).repeat(len(gates))
                per_token *= flat.unsqueeze(-1)
            # bincount syncs the host to size its output; float32 sums of ones are exact below 2**24.
            counts = per_token.new_zeros(num_experts).scatter_add_(0, selected, taken)
            ctx.mark_non_differentiable(counts)
            return counts, per_token.sum(dim = 0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, grad):
        flat, *gates = ctx.saved_tensors
        with torch.autocast(gates[0].device.type, enabled = False):
            stacked = torch.stack(gates).requires_grad_()
            slope = grad if flat is None else grad * flat.unsqueeze(-1)
            with torch.enable_grad():
                weights = torch.softmax(stacked, dim = -1)
            slope = slope.to(stacked.dtype).expand_as(stacked)
            (out,) = torch.autograd.grad(weights, stacked, slope)
        return None, None, None, *out.unbind(0)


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
        run_counts, run_probs = _LayerStatistics.apply(
            flat, num_experts, top_k, *(g.to(device) for g in gates)
        )
        counts, probs = counts + run_counts, probs + run_probs
        rows = rows + layers * (tokens if flat is None else flat.sum())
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
