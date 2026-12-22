# CUDA Inference

CUDA Inference is a small C++17 engine that runs **Llama 3.2 1B Instruct** locally on an NVIDIA GPU. You enter a prompt in your terminal, and the model builds a reply one token at a time.

If you give it several prompts, the engine reads each one separately, then uses CUDA and cuBLAS to generate the replies together. When a short reply finishes, the engine can start on a waiting prompt while the longer replies are still in progress.

[Quick start](#quick-start) · [Compare schedulers](#compare-schedulers) · [CLI reference](#cli-reference) · [Inference notes](notes.md)

![Static batching starts request C at decode step 8. Continuous batching reuses A’s slot at step 4 while B keeps running.](docs/batching.svg)

*Illustrative schedule with room for two active requests. Each column shows one decode step. The diagram omits prompt processing time.*

| Model weights | Token selection | Context per request | Default KV pool |
| --- | --- | --- | --- |
| BF16 SafeTensors | Greedy | 2,048 tokens | 128 MiB |

## Quick start

Use Linux with an NVIDIA GPU that supports BF16, the CUDA Toolkit with cuBLAS, CMake 3.24 or newer, a C++17 compiler, ICU development libraries and the `nlohmann/json.hpp` header. Run all commands from the repository root.

### 1. Build and test

```sh
cmake -S . -B build
cmake --build build --parallel
./build/tokenizer-test models/Llama-3.2-1B-Instruct/original/tokenizer.model
```

The test uses the bundled vocabulary. A successful run prints `Tokenizer tests passed`.

<details>
<summary><strong>Run the tokenizer test without CUDA</strong></summary>

With a C++17 compiler, ICU development libraries and `pkg-config`, build the test directly.

```sh
mkdir -p build
c++ -std=c++17 -Iinclude src/tokenizer.cpp tests/tokenizer_test.cpp \
    $(pkg-config --cflags --libs icu-i18n) -o build/tokenizer-test
./build/tokenizer-test models/Llama-3.2-1B-Instruct/original/tokenizer.model
```

</details>

### 2. Prepare the model

The repository includes the tokenizer. Download the [Llama 3.2 1B Instruct weights](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) separately. The engine expects a single BF16 file.

```sh
mkdir -p models/llama-3.2-1b-instruct
cp models/Llama-3.2-1B-Instruct/original/tokenizer.model models/llama-3.2-1b-instruct/
```

Place the downloaded weights alongside the copied tokenizer. The lowercase directory name matters on Linux.

```text
models/llama-3.2-1b-instruct/
├── model.safetensors
└── tokenizer.model
```

### 3. Generate a response

```sh
./build/cuda-inference "Why does a rainbow form?" 96
```

The engine formats the prompt as a chat message and generates up to 96 new tokens. It prints the response text and token IDs. With multiple prompts, it prints each result as it finishes and labels it with the original request number.

## Compare schedulers

Run the same three prompts with a small KV pool. The 64-token budget applies to each prompt independently.

```sh
./build/cuda-inference --continuous --kv-cache-mib 6 --stats \
    "Say hello." 64 "Explain how rainbows form." "Name a primary color."

./build/cuda-inference --static --kv-cache-mib 6 --stats \
    "Say hello." 64 "Explain how rainbows form." "Name a primary color."
```

**Continuous batching** checks the queue between decode steps. When a request finishes, the next prompt can start if its full cache budget fits. **Static batching** waits for the entire group to finish before admitting another group.

Read the `Scheduler stats` JSON at the end of each run. Exact schedules depend on prompt lengths and when the model stops.

| Field | What to check |
| --- | --- |
| `peak_active` | How many requests ran concurrently? |
| `max_decode_batch` | How many requests shared the busiest decode step? |
| `admission_waits` | How often did the next request have to wait for cache capacity? |
| `final_free_pages` | Does this equal `pool_pages` after generation? |

If a single request exceeds the pool, lower its token budget or increase `--kv-cache-mib`. The [cache sizing example](notes.md#how-much-cache-a-request-needs) walks through the page calculation.

## CLI reference

```text
./build/cuda-inference [options] [prompt] [max_new_tokens] [extra_prompt ...]
```

| Option | Effect |
| --- | --- |
| `--continuous` | Admit queued requests as capacity becomes available. This is the default. |
| `--static` | Run one group to completion at a time. |
| `--kv-cache-mib N` | Set the shared KV pool size in MiB. Defaults to 128. |
| `--stats` | Print scheduler statistics after generation. |
| `--help` | Show usage and exit. |
| `--` | End option parsing before a prompt that begins with two hyphens. |

`max_new_tokens` defaults to 128 and accepts integers from 1 to 2,048. Chat formatting, prompt tokens and output share the 2,048-token context. Generation stops at the remaining context limit, the requested budget or an end-of-turn, end-of-message or end-of-text token.

## How inference works

1. **Tokenize.** The [BPE tokenizer](src/tokenizer.cpp) wraps each prompt in the Instruct chat format and adds the assistant header.
2. **Prefill.** The [engine](src/main.cpp) processes the prompt through 16 transformer layers, caches keys and values, and selects the first output token.
3. **Decode.** The [CUDA kernels](src/kernels.cu) read each request’s own cache pages. Each step processes one token per active request. The scheduler returns the pages to the pool when the request finishes.

For a closer look at page allocation and BF16 rounding across batch sizes, see the [inference notes](notes.md).

## Model terms

**Built with Llama.** The tokenizer and model weights are subject to the [Llama 3.2 Community License](models/LICENSE-LLAMA-3.2) and [Acceptable Use Policy](models/USE_POLICY.md). Keep the [model notice](models/NOTICE) with the tokenizer.
