# Task: embedding-grad-inplace

Write `candidate/kernel.py`: a `ttnn.generic_op` program that adds the
gradient of an embedding lookup into the gradient table that is already there.

- `inputs["ids"]`: the token ids, a **numpy array** (uint32, shape
  (1, 1, 1, N)) on the host. N is a multiple of 32.
- `inputs["de"]`: the gradient of the looked-up rows, BF16, TILE, shape
  (1, 1, N, H). Row i belongs to token i.
- `outputs["y"]`: the gradient table, BF16, TILE, shape (1, 1, V, H). The judge
  fills it with the table's old values. **Change it in place.**

For each token i: row `ids[i]` of y gets row i of `de` added. An id can come
more than once.

The training run around this kernel must not change. Today it runs
`ttnn.embedding_bw(ids, table, de)` and then `ttnn.add(y, that)`. In
exact terms, with a "tile row" = 32 table rows:

1. In a tile row with at least one token, y must have **the bits of these two
   ops**, signed zeros included. `embedding_bw` adds in FP32 from zero, in the
   order of the tokens, and rounds each sum once to BF16. `ttnn.add` then adds
   it to the old value and rounds again.
2. A tile row without a token must **keep its old bits**. The stock add writes
   the whole table there and turns -0 into +0. Your kernel must not do that.

The signature is `run(device, inputs, outputs, upload)`. `upload(array)`
takes a uint32 numpy array (rows, words) and returns a ROW_MAJOR uint32
tensor in DRAM with shape (1, 1, rows, words), one page per row. Use it for a
schedule that you compute on the host from the ids. Device data does not come
back to the host: no `to_torch`, no `from_torch`, no torch.

Also write `candidate/emulate.py` (`emulate(ids, de, held) -> {"y": array}`),
a numpy model of what your kernel really does, and host tests in
`candidate/tests/`.

Shapes in the judged runs, (V, H) in tiles and N in tokens: (10, 4, 96),
(10, 4, 64), (64, 8, 256). The speed stage uses a synthetic workload.
V = 151,936, H = 4,096, N = 2,048. A fixed seed selects 300 tile rows.
Each group of 32 tokens includes the same hot ID and repeats some IDs.
There are 1,158 distinct pairs of tile row and group.
The speed gate compares the time per call with the two stock ops.
A harder case, with about
1,040 tile rows, is checked for its bits and its time is reported, without a gate. The time of a call contains your host work (the schedule) and the
upload; the stock side contains the upload of the ids.

Gate (frozen in `task.json`): the bits as above, relative L2 error against the
float64 reference at most 5e-3, scale bias at most 2e-3. Use only
`ttnn.generic_op` and its descriptor types.
