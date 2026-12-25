import torch
# Router probabilities taken at once (64 MiB as float32): a short step handles all layers in a few operations.
_CHUNK_ELEMENTS = 1 << 24


def _layer_chunks(gates):
    size = max(1, _CHUNK_ELEMENTS // max(gates[0].numel(), 1))
    return [gates[i : i + size] for i in range(0, len(gates), size)]


class _RouterStatistics(torch.autograd.Function):
    """pp_native._router_statistics for router logits of one shape, layers stacked. Keeps no activation for the
    backward but the router logits, which the layers hold anyway: the probabilities are computed again."""

    @staticmethod
    def forward(ctx, flat, num_experts, top_k, *gates):
        ctx.num_experts = num_experts
        ctx.save_for_backward(flat, *gates)
        out = torch.zeros(2 * num_experts + 1, dtype = torch.float32, device = gates[0].device)
        counts, probs = out[:num_experts], out[num_experts : 2 * num_experts]
        for chunk in _layer_chunks(gates):
            weights = torch.stack(chunk).softmax(dim = -1)
            index = torch.topk(weights, top_k, dim = -1).indices
            if flat is None:
                ones = torch.ones((), dtype = torch.float32, device = out.device)
                counts.scatter_add_(0, index.reshape(-1), ones.expand(index.numel()))
                probs += weights.sum(dim = (0, 1), dtype = torch.float32)
            else:
                taken = flat.view(1, -1, 1).expand(index.shape)
                counts.scatter_add_(0, index.reshape(-1), taken.reshape(-1))
                # sum over the layers first: one tensor of [tokens, E] is weighted, not one per layer
                probs += flat @ weights.sum(dim = 0, dtype = torch.float32)
        out[-1] = len(gates) * gates[0].shape[0] if flat is None else len(gates) * flat.sum()
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        flat, *gates = ctx.saved_tensors
        slope = grad[ctx.num_experts : 2 * ctx.num_experts]  # the counts and the row count carry no gradient
        out = []
        for chunk in _layer_chunks(gates):
            weights = torch.stack(chunk).softmax(dim = -1).float()
            weights *= slope - (weights @ slope).unsqueeze(-1)
            if flat is not None:
                weights *= flat.unsqueeze(-1)
            out.extend(layer.to(gates[0].dtype) for layer in weights.unbind(0))
        return None, None, None, *out


def _fast_router_statistics(gates, num_experts, top_k, attention_mask):
    first = gates[0]
    if any(
        g.shape != first.shape or g.dtype != first.dtype or g.device != first.device for g in gates
    ):
        from .pp_native import _router_statistics  # layers on several devices
        return _router_statistics(gates, num_experts, top_k, attention_mask)
    flat = None
    if attention_mask is not None:
        flat = attention_mask.reshape(-1).to(device = first.device, dtype = torch.float32)
    return _RouterStatistics.apply(flat, num_experts, top_k, *gates)


def _load_balancing_from_statistics(stats, num_experts):
    counts, probs, rows = stats[:num_experts], stats[num_experts : 2 * num_experts], stats[-1]
    # An all-masked micro-batch has no routed rows (counts and probs are 0 too): 0, not 0 / 0 = NaN.
    rows = rows.clamp_min(1)
    return torch.sum((counts / rows) * (probs / rows)) * num_experts


def loss(gates, E, k, mask = None): return _load_balancing_from_statistics(_fast_router_statistics(gates, E, k, mask), E)
