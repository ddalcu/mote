# Mote

A small inference engine for one model, [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), on Apple Silicon. It opens as a coding agent in your terminal, or serves an OpenAI-compatible API.

Overnight, experiment, not for production use. Use [MLX-Serve](https://mlxserve.com) for real things.

```sh
./build.sh release
./mote
```

- Zig and Metal on system frameworks only: no MLX, no llama.cpp, no Python.
- Reads every GGUF quant unsloth ships, IQ1 to BF16, straight from the file. Blocks are decoded inside the Metal kernels.
- MTP speculative decoding, images, a prefix cache, tool calls and reasoning.
- About 6,000 lines of Zig and 2,900 of Metal, plus generated tables. A debug build takes a second.

## Requirements

- An Apple Silicon Mac on macOS 26 or later
- [Zig](https://ziglang.org/download/) 0.17.0

Developed on an M5 Ultra and checked on an M4 Max and, for text through the API, on an M1 Max. A GPU that gives a kernel fewer threads a threadgroup than it needs gets a slower kernel in its place (an M1 Max: `gdn_walk` for `gdn_scan`), and Mote stops at load, naming the kernel, if there is none. M2 and M3 have not been run end to end.

## Models

Run `mote` with no arguments and it looks for a Qwen4-35B-A3B pack in:

- `~/.mote/models`, `~/.mlx-serve/models`
- the Hugging Face cache and LM Studio's folders

It takes the largest pack that fits in memory. If there is none, it lists unsloth's 23 packs, marks which fit this Mac, and downloads the one you pick into `~/.mote/models` together with the vision tower. A download that stops picks up where it left off on the next run.

To use a particular pack, name its first file:

```sh
./mote ~/models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

## Agent

`mote` starts a coding agent in the current directory. It has four tools: `read`, `write`, `edit` and `bash`. Commands run without asking, so start it where that is fine.

| Key | Does |
|---|---|
| Enter | send the message |
| Ctrl-J, Alt-Enter | break the line (pasted line breaks are kept) |
| Ctrl-A, Ctrl-E, arrows | move in the message |
| Ctrl-W, Ctrl-U | delete a word, delete to the start |
| Ctrl-C | stop a reply or a running command; clear the box |
| Ctrl-D | quit |

The border of the input box shows the pack, the tokens used of the context, and the speed of the last reply. With stdin piped in, each line is a message and there is no box.

## Server

```sh
./mote --no-agent --port 8080
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | streaming or not, tools, `reasoning_effort`, `logprobs`, `stop`, `seed`, images as base64 data URLs |
| `GET /v1/models` | the loaded model |
| `GET /health` | |

One reply is generated at a time; other requests wait their turn.

## Options

| Option | |
|---|---|
| `--ctx N` | context in tokens, 131072 by default |
| `--no-mtp` | no speculative decoding |
| `--no-vision` | do not load the vision tower: text only, and its 0.9 GB goes to context |
| `--mmproj <file>` | the vision tower, when it is not beside the model or one directory up |
| `--no-agent` | serve the API instead of the agent |
| `--port N` | the API's port, 8080 by default |

## Memory

The GPU holds the pack's first shard. The second shard, the n-gram table, is read from disk as it is needed. On top of the weights the agent takes about 9 GB at the default context and the server about 19 GB, since it keeps four conversations. A smaller `--ctx` lowers both. On a Mac with less memory the prompt is prefilled in shorter chunks (down to 512 tokens, 8192 where memory allows), which trades some prefill speed for memory.

## Performance

Q8_0 on an M5 Ultra, measured with llmprobe (median of three runs):

| | |
|---|---|
| Decode | 186 tok/s (141 without MTP) |
| Prefill, 10.4K-token prompt | 9,900 to 10,200 tok/s |
| First token, short prompt | 72 ms |
| First token, the same 10.6K-token prompt again | 11 ms |
| First token, 640×480 image | 0.15 s |
| First token, 1536×1536 image | 0.79 s |

UD-IQ2_XXS on an M4 Max decodes at 115 to 128 tok/s (92 without MTP) and prefills at about 1,800 tok/s.

## Tests

```sh
./build.sh test                 # every quant type, and the prompt path's gemm and recurrence, on the GPU against the CPU
tests/api.sh <model.gguf>       # tokenizer, chat template, the API end to end, an agent task
tests/model.sh <model.gguf>     # logits against mlx-serve on the same file; the vision tower against transformers
tests/bench.sh <model.gguf>     # llmprobe's benchmark
```

`MOTE_TEST_GGUF=<model.gguf>` adds rows sampled from a real pack to the first. The last two need [mlx-serve](https://github.com/ddalcu/mlx-serve) and llmprobe. `MOTE_PROFILE=1` prints GPU time per kernel.

## Layout

```
src/       the engine, the API, the agent and its terminal box
kernels/   Metal sources, compiled when mote starts (it reads them from beside the binary)
tests/     the four scripts above and their fixtures
```

## License

MIT, see [LICENSE](LICENSE). Third-party work keeps its own license: [NOTICE](NOTICE) lists it, and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) has the Apache text.
