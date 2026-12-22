# Inference notes

## Where the first token comes from

The [tokenizer](src/tokenizer.cpp) wraps each prompt in a user message and appends an assistant header. Count these formatting tokens when estimating how much context remains.

During prefill, the [engine](src/main.cpp) processes one complete prompt through 16 transformer layers. A causal mask lets each position attend to itself and earlier positions. The engine saves the keys and values at each layer, then projects the last prompt position into vocabulary logits. The highest logit determines the first generated token. An exact tie goes to the lower token ID.

Decode takes the previous prediction as input. Each step packs one token per active request into a batch. The [paged attention kernel](src/kernels.cu) follows a separate page table for each request, so the rows in a batch can have different prefix lengths. It accumulates the weighted values as it reads the cache, using FP32 for the running softmax calculation.

## How much cache a request needs

One page stores keys and values for 16 positions in one layer. Each position has 512 key components and 512 value components. At two bytes per BF16 component, one page takes 32 KiB. Covering the same 16 positions across all 16 layers takes 512 KiB.

For a formatted prompt of 48 tokens and a budget of 32 new tokens, the longest prefix the engine processes is 79 tokens. The last prediction goes straight to the output, so there is no subsequent step that would cache it.

| Calculation | Result |
| --- | ---: |
| Positions to cache | 48 + 32 − 1 = 79 |
| Pages per layer | ⌈79 / 16⌉ = 5 |
| Pages across all layers | 5 × 16 = 80 |
| Reserved capacity | 80 × 32 KiB = 2.5 MiB |

An 8 MiB pool can admit three such requests at once. A fourth must wait. The scheduler reserves capacity at admission and assigns physical pages as each prefix grows. Finishing early releases both the pages already in use and the unused reservation.

## Reading the scheduler statistics

- Compare `peak_active` with `max_decode_batch`. A request can finish during prefill, before it ever joins a decode batch.
- If `admission_waits` is high while `peak_pages` stays below `pool_pages`, check the requested output length. A long budget can hold back the next request even when many physical pages are free.
- At the end of a successful run, `final_free_pages` should equal `pool_pages`. These counts exclude model weights and temporary GPU buffers.

When comparing single and batched runs, small differences in BF16 rounding can change which token wins a close prediction. For a repeatable tokenizer check, run the [fixed test cases](tests/tokenizer_test.cpp).
