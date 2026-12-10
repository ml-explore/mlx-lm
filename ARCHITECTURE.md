# Block-sparse prefill map

The prototype is an opt-in MLX-LM forward attention path.

```text
  +----------------------------+
  |    Tile and token rules    |
  +----------------------------+
                 |
                 |  causal / window / document
                 v
  +----------------------------+        +--------------------------+
  |      build_block_mask      |        |     Q / K / V arrays     |
  +----------------------------+        +--------------------------+
                 |                                    |
                 |  classify tiles                      |
                 v                                    v
  +----------------------------+ reuse  +--------------------------+
  |         BlockMask          |        |  block_sparse_attention  |
  | CSR and packed predicates  |------->|  Validate and dispatch   |------------------+
  +----------------------------+        +--------------------------+                  |
                                                      |               reference route |
                                                      |                               |
                                                      |  eligible Metal                 |
                                                      |                               |
                                                      |                               |
                                                      v                               v
                                        +--------------------------+     +------------------------+
                                        |    Metal tile kernel     |     |  FP32 dense reference  |
                                        | SIMD-group or tensor ops |     | Bounded mask expansion |
                                        +--------------------------+     +------------------------+
                                                      |                               |
                                                      |  normalize                      |
                                                      |                               |
                                                      |                               |
                                                      v                  same mask    |
                                        +--------------------------+                  |
                                        |     Attention output     |                  |
                                        |    Optional FP32 LSE     |<-----------------+
                                        +--------------------------+
```

- The builder intersects the rules, omits empty tiles, and stores one bit per token pair for partial tiles. The mask batch and head axes can broadcast independently of GQA. [Mask builder](mlx_lm/kernels/_block_mask.py)
- Auto dispatch uses the bounded dense reference on unsupported inputs. A forced Metal backend reports unsupported inputs as an error. An entirely empty mask returns zeros directly on the Metal route. [Dispatch and reference](mlx_lm/kernels/block_sparse_attention.py#L219)
- The tile kernel shares matrix fragments with the existing token-indexed attention path. [Shared fragments](mlx_lm/kernels/sparse_attention.py#L56)

## Inside one Metal threadgroup

```text
  +-------------------------+ list +--------------------------+ chunk +-------------------------+
  |     Read the CSR row    |      |       Stage Q once       |       |    Compute QK scores    |
  |  (batch, head, Q tile)  |----->| Stage 32 listed K/V rows |------>| Apply partial-tile bits |
  +-------------------------+      +--------------------------+       +-------------------------+
                                            ^                                      |
                                            |                                      |
                               +------------+                                      | mask
                               |                                                   |
                               |                                                   v
                               |   +----------------------------+     +-------------------------+
                               |   |    Write output and LSE    | end |   Update FP32 softmax   |
                               |   | Zero output for empty rows |<----|    and weighted V sum   |
                               |   +----------------------------+     +-------------------------+
                               |                                                   |
                               |                                                   |
                               |            next chunk, keep Q and FP32 state  |
                               +---------------------------------------------------+
```

The threadgroup owns one batch item, query head, and query tile. Each SIMD group computes 16 query rows. GQA selects the KV head, and logical sequence lengths guard tail reads. An empty row writes a zero vector and a log-sum-exp (LSE) of negative infinity when requested. [Metal source](mlx_lm/kernels/block_sparse_attention.py#L23)

## Where to profile

- The kernel benchmark feeds the same Q/K/V to block-sparse attention and compatible SDPA or token-indexed baselines. Compare cached-mask dispatch, rebuild plus dispatch, and the mask builder on its own. [Kernel benchmark](benchmarks/block_sparse_prefill.py)
- The model benchmark loads a local checkpoint and replaces only the attention call within the benchmark process. It runs the decoder stack, fills fresh KV caches, and projects the final token. [Model benchmark](benchmarks/block_sparse_model_prefill.py)
