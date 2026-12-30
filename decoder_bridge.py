"""Teacher forcing for compatible semantic decoders. No model downloads or weights."""

import torch


@torch.inference_mode()
def record(model, prefix, codes, *, group: str, style: str, split: str, prefill=None):
    """Pass a bound prefill function that can return logits for every position."""
    if prefill is None:
        prefill = model.forward_generate

    cfg = model.config
    if (
        codes.ndim != 2
        or codes.shape[0] != cfg.num_codebooks
        or not codes.shape[1]
        or prefix.ndim != 2
        or prefix.shape[0] != cfg.num_codebooks + 1
        or not prefix.shape[1]
        or not 0 <= int(codes.min()) <= int(codes.max()) < cfg.codebook_size
    ):
        raise ValueError("invalid codec or prompt dimensions")
    device = next(model.parameters()).device
    tokens = torch.cat([codes[:1] + cfg.semantic_begin_id, codes])
    inp = torch.cat([prefix, tokens[:, :-1]], dim=1).to(device=device, dtype=torch.long)
    if inp.shape[1] > 512:
        raise ValueError("short narration only")
    saved = []
    hook = model.norm.register_forward_hook(lambda mod, args, out: saved.append(out))
    try:
        out = prefill(
            inp[None], torch.arange(inp.shape[1], device=device), return_all=True
        )
        n = codes.shape[1]
        return {
            "hidden": saved.pop()[0, -n:].cpu().clone(),
            "logits": out.logits[
                0, -n:, cfg.semantic_begin_id : cfg.semantic_end_id + 1
            ]
            .cpu()
            .contiguous(),
            "target": codes[0].long().cpu().clone(),
            "style": style,
            "group": group,
            "split": split,
        }
    finally:
        hook.remove()


def attach(model, adapter, gain: float = 0.35):
    """Single-stream only. Attach before graph capture. Returns a cleanup function."""
    first = model.config.semantic_begin_id
    last = model.config.semantic_end_id + 1
    if last - first != adapter.net.up.out_features or not 0 <= gain <= 1:
        raise ValueError("semantic vocabulary or gain mismatch")
    original = model.forward_generate
    hidden = []
    handle = model.norm.register_forward_hook(
        lambda module, args, value: hidden.append(value)
    )

    def directed(*args, **kwargs):
        try:
            result = original(*args, **kwargs)
            adapter.apply(hidden.pop(), result.logits[..., first:last], gain)
            return result
        finally:
            hidden.clear()

    model.forward_generate = directed

    def detach():
        model.forward_generate = original
        handle.remove()

    return detach
