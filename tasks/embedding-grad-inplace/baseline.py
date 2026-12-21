"""Frozen baseline for embedding-grad-inplace: what a training run does today.
ttnn.embedding_bw adds the token rows up in an FP32 table of the full size and
rounds it to BF16 (ties to even); ttnn.add adds that table to the gradient."""


def run(device, inputs):
    import ttnn
    ids = inputs['ids']
    if not getattr(ttnn, '__fake__', False):
        import torch
        ids = torch.from_numpy(ids.copy())
    ids = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    # the second argument gives only the number of table rows
    return {'y': ttnn.add(inputs['held'], ttnn.embedding_bw(ids, inputs['held'], inputs['de']))}
