# TurboQuant KV in mote

`--kv-tq 8` or `--kv-tq 6` stores the attention KV cache as TurboQuant codes instead of fp16, for a longer context in
the same memory. It is experimental, off by default and Metal only. `--kv-tq-k N` and `--kv-tq-v N` set the keys' and
the values' width on their own (0 is fp16).

|  | bytes a vector | against fp16 |
| --- | ---: | ---: |
| fp16 | 512 | 1x |
| 8-bit | 256 + 2 = 258 | 2.0x smaller |
| 6-bit | 192 + 2 = 194 | 2.6x smaller |

Only the full-attention layers have a KV cache; the recurrent state and the QSA index are as they were.

## How it works

For every key (after its norm and rope) and value, `kernels/attn_prep.metal`:

1. scales the 256-dim vector to unit norm,
2. rotates it with the orthonormal Hadamard `H/sqrt(HD)`, which spreads a few huge coordinates over all of them,
3. takes each coordinate's nearest level in a Lloyd-Max codebook for the coordinates of a random unit vector,
4. stores the codes (6-bit: four in three bytes), then the norm as an f16.

The query is rotated too, so its dot products with the keys are unchanged. Reading a code back is `level * norm`. The
attention output comes out rotated by the values' rotation: `kernels/attn_unrot.metal` undoes it, and only then applies
the head's output gate, which is per dimension and does not commute with the rotation.

A prompt runs `attn_walk` in place of `attn_tile`, which reads halfs: that is what prefill loses on an M5.

## Measured

UD-IQ1_S on an M5 Ultra. Quality is every position of a 1,000-token text against the fp16 cache's:

| KV | mean KL | top-1 | perplexity |
| --- | ---: | ---: | ---: |
| fp16 | 0 | 100% | 9.26 |
| 8-bit | 0.004 | 97.4% | 9.28 |
| 6-bit | 0.005 | 96.6% | 9.30 |

Speed over the API, a 7,299-token prompt and 400 tokens of reply with MTP:

| KV | prefill tok/s | decode tok/s | drafts that came |
| --- | ---: | ---: | ---: |
| fp16 | 11,100 | 261 | 66% |
| 8-bit | 9,200 | 258 | 66% |
| 6-bit | 9,150 | 255 | 66% |

Not measured: contexts much longer than these, and widths below 6 bits.

## Tests

```sh
python3 tests/tq_kv_ref.py                    # the codebooks, the 6-bit packing and the error on the CPU (numpy)
tests/tq_kv.sh <model.gguf>                   # the same prompt with an fp16 and a 6-bit cache
python3 tests/tq_codebook_gen.py --emit 64    # writes kernels/tq_levels64.h (256: the 8-bit table)
```

`mote logits <model> <ids> 8 --kv-tq N --bin <dir>` writes every position's log-probabilities, for the comparison above.
`--dump-kv <file>` writes the fp16 cache: a `MOTEKV` header, then keys and values as `[token][layer][kv head][dim]` halfs.
