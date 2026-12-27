# Real log probability bugs

[How the check did on them](parity.md) · [Use the check](../parity.md) · [Run the upstream code](../../experiments/parity_bugs) · [Stored captures](../../tests/parity_bugs)

93 fixes from 10 open source projects, merged between February 2024 and December 2026. Before each fix, the engine's and the trainer's log probabilities disagreed, or their comparison meant nothing.

19 in verl, 14 in SGLang, 11 in vLLM, 10 in Miles, 9 in TRL, 8 in NeMo RL, 8 in slime, 6 in Megatron-LM, 4 in OpenRLHF and 4 in AReaL.

The last column names the case that ran the upstream code from **before and after** the fix, and what `parity.check` says about the two captures, with equal weight revisions declared where the job recorded none. 71 cases cover 70 of the fixes. The other 23 were read but not run, for the reason given. A verdict refers to a tiny model with random weights, so it shows that the kind of error is found, not how large it was in a real job.

## Weights that did not arrive

The engine, or its prefix cache, holds other weights than the trainer. In 7 of the 10 cases that fail before the fix, the engine's prefill agrees with its own record. That agreement clears nobody.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [Megatron-LM #10749](https://github.com/NVIDIA/Megatron-LM/pull/10749) | 2026-12 | When weights were copied between layouts with different expert parallelism, a rank assumed it already held a replicated expert bias because the data-parallel groups matched. It could copy the bias of another expert. | not run: needs a refit across several ranks that own different experts. |
| [vLLM #67782](https://github.com/vllm-project/vllm/pull/67782) | 2026-11 | On CPU the LM head multiplies with a private packed copy of its weight. With tied embeddings a weight reload refreshed the embedding but not the copy, so the LM head kept the old weights. | `e21` FAIL → PASS |
| [TRL #8300](https://github.com/huggingface/trl/pull/8300) | 2026-11 | vLLM's prefix cache was kept across a weight sync and its keys did not include the weight version. New requests reused prompt KV blocks computed with the old weights. | `t15` FAIL → PASS |
| [NeMo RL #4810](https://github.com/NVIDIA-NeMo/RL/pull/4810) | 2026-10 | With activation checkpointing, module names contain a wrapper prefix that state_dict names do not. The refit therefore found no LoRA modules and sent the engine the base weights without the adapter. | `t18` FAIL → PASS |
| [vLLM #59335](https://github.com/vllm-project/vllm/pull/59335) | 2026-10 | Prefix-cache block hashes identified a LoRA adapter by its name only. After the name was pointed at a new adapter, requests reused KV computed with the old one. | `e20` FAIL → PASS |
| [SGLang #39534](https://github.com/sgl-project/sglang/pull/39534) | 2026-09 | update_weights_from_ipc looked at the first data-parallel rank's reply only. When another rank failed, the server reported success and that rank went on serving the old weights. | `e17` FAIL → PASS |
| [Miles #3128](https://github.com/radixark/miles/pull/3128) | 2026-09 | With --offload-train and engines on other GPUs, the weight sync read the live parameters while the trainer was offloaded, instead of the copy in host memory. | not run: the wrong values come from unmapped GPU memory. |
| [SGLang #35883](https://github.com/sgl-project/sglang/pull/35883) | 2026-08 | The GLM-4 MoE gate caches an fp32 copy of its weight on first use and an online weight update does not refresh it. The model keeps routing with the old gate while all other weights are new. | `e04` FAIL → PASS |
| [verl #7453](https://github.com/verl-project/verl/pull/7453) | 2026-08 | From vLLM 0.25 on, the name mapper stacks q, k and v. verl's in-memory LoRA loader kept using it, which selected wrong tensors for the adapter. | not run: needs vLLM's LoRA manager on a GPU. |
| [AReaL #1569](https://github.com/inclusionAI/AReaL/pull/1569) | 2026-08 | Tokens were labelled with the weight version current when the response arrived, not the version that generated them. If an update landed in between, older logprobs carry the new version's label. | `t11` FAIL → UNKNOWN (the record now shows the mixed versions) |
| [TRL #5313](https://github.com/huggingface/trl/pull/5313) | 2026-07 | With vLLM sleep mode, generate() called reload_weights after the weight sync. That reads the original checkpoint from disk, so every rollout came from the initial model. | `t14` FAIL → PASS |
| [verl #7014](https://github.com/verl-project/verl/pull/7014) | 2026-07 | With lora.merge=True the merged weights were handed out as a lazy generator that was read only after merged_lora_context had restored the base weights, so the engine received weights without the adapter. | `f05` FAIL → PASS |
| [verl #6688](https://github.com/verl-project/verl/pull/6688) | 2026-06 | LoRA tensors were passed to vLLM as views into an IPC buffer that the next bucket overwrites and that is freed after the transfer. | not run: needs CUDA IPC and vLLM's LoRA manager. |
| [verl #5801](https://github.com/verl-project/verl/pull/5801) | 2026-06 | The rollout weight sync sent everything through load_weights, which can skip registered buffers. Buffers that change during training, such as e_score_correction_bias of an MoE router, then stay stale in the engine. | not run: the skipping happens in the vLLM model's load_weights, so a CPU version would have to plant the fault. |
| [SGLang #14064](https://github.com/sgl-project/sglang/pull/14064) | 2025-12 | While generation is paused, the weight update path returned early: it did not record the new weight_version and looked at the first rank's reply only. New weights are served under the old label. | `e14` UNKNOWN → PASS (revisions differ, then agree) |
| [verl #4248](https://github.com/verl-project/verl/pull/4248) | 2025-11 | wake_up() is also what copies the actor's weights into the rollout server. It was skipped when free_cache_engine=False, so the server kept its initial weights. | `f12` FAIL → PASS |
| [vLLM #25458](https://github.com/vllm-project/vllm/pull/25458) | 2025-09 | The map from experts to local slots was a plain attribute and not a registered buffer, so sleep level 2 discarded it and nothing restored it after wake-up and weight reload. | not run: needs GPU sleep mode, which discards device memory, and expert parallelism over several GPUs. |

## Scores on the wrong token

The numbers are right and sit one or more tokens away, or on another response.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [TRL #9120](https://github.com/huggingface/trl/pull/9120) | 2026-12 | For image prompts, text already rendered with the chat template was tokenized with a second BOS token. Gemma 3's token_type_ids were therefore one token off in the trainer's scoring pass. | not run: not attempted. It needs Gemma 3's image processor and a batch with images. |
| [SGLang #59753](https://github.com/sgl-project/sglang/pull/59753) | 2026-12 | Requested prompt positions were not made relative to the tokens of the current prefill step, and rows of earlier chunks were cleared. After a prefix-cache hit or with chunked prefill the wrong positions were read. | not run: only reachable through token_indices_to_pool, which returns scores at chosen prompt positions. It never fills an array over the response tokens. |
| [slime #2593](https://github.com/THUDM/slime/pull/2593) | 2026-12 | The Megatron scoring server matched results to requests by queue position. After Ray restarted a worker loop with a request in flight, every later answer went to the request before it. | `f24` FAIL → PASS |
| [verl #6268](https://github.com/verl-project/verl/pull/6268) | 2026-05 | With use_fused_kernels and Ulysses sequence parallelism the fused forward shifted the input ids inside each shard instead of using the engine's shift over the full sequence, so the last token of every shard was scored against the wrong target. | `f03` FAIL → PASS |
| [SGLang #21583](https://github.com/sgl-project/sglang/pull/21583) | 2026-04 | With incremental streaming each chunk carries only the new output_ids but all logprobs so far. A client that appends both gets a list that is too long and misaligned. | `e07` FAIL → PASS |
| [TRL #5242](https://github.com/huggingface/trl/pull/5242) | 2026-03 | After a tool call the whole conversation was rendered to text and tokenized again. The new ids can differ from the sampled ones, so logprobs and mask are attached to the wrong tokens. | `t17` FAIL → PASS |
| [Megatron-LM #3777](https://github.com/NVIDIA/Megatron-LM/pull/3777) | 2026-03 | When a prompt was prefilled in chunks, logprobs from the unfinished prompt were appended to the list of generated-token logprobs. All later values in that sample shift right. | `t02` FAIL → PASS |
| [verl #4250](https://github.com/verl-project/verl/pull/4250) | 2025-11 | The labels were shifted by one inside each context-parallel rank's own chunks, so the last token of each chunk was scored against the first token of the next chunk on that rank. | `f22` FAIL → PASS |
| [vLLM #29216](https://github.com/vllm-project/vllm/pull/29216) | 2025-11 | With speculative decoding, the offsets that split logprob rows between requests were computed after the rows of unfinished prefill chunks had been removed. Requests behind such a chunk read rows of other tokens. | `e12` FAIL → PASS |
| [TRL #4454](https://github.com/huggingface/trl/pull/4454) | 2025-11 | GFPO keeps only some samples of each group. It filtered tokens and masks but not old_per_token_logps, so the trainer's logprobs were paired with other samples. | `t16` FAIL → PASS |
| [SGLang #9841](https://github.com/sgl-project/sglang/pull/9841) | 2025-08 | When a prefill batch mixes requests with and without return_logprob, the flat array of input logprobs covers all of them, but the read position advances only for requests that asked. Later requests read another request's values. | `e01` FAIL → PASS |
| [Megatron-LM 1b07529](https://github.com/NVIDIA/Megatron-LM/commit/1b075299e346ff987114b28f79f993fda6674405) | 2025-08 | The dynamic engine looked up each step's logprob at the token it had just fed in, not at the token it sampled, so every recorded value belongs to the wrong token. Its prompt scoring made the same mistake. | `t01` FAIL → PASS |
| [Megatron-LM 5ff34d0](https://github.com/NVIDIA/Megatron-LM/commit/5ff34d0440869ee5faf4fed13bb2728c6ce4dc20) | 2025-01 | The static-batch path cut the generated logprobs out of the full array one position too late. Each token got the next token's value and the last token got none. | `t03` FAIL → PASS |
| [OpenRLHF #218](https://github.com/OpenRLHF/OpenRLHF/pull/218) | 2024-02 | The trainer passed left-padded batches without position ids, so positions counted the padding. Visible only on models with absolute positions, because a uniform shift cancels out in rotary embeddings. | `t09` FAIL → PASS |

## Experts replayed wrongly

Routing replay hands the trainer the experts of another token, layer or request, or none.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [SGLang #51942](https://github.com/sgl-project/sglang/pull/51942) | 2026-12 | With separate prefill and decode servers, the decode server returned expert ids for prompt tokens it never ran: zeros, or leftovers of an earlier request in the same KV slots. | `e08` FAIL → PASS |
| [verl #8721](https://github.com/verl-project/verl/pull/8721) | 2026-12 | When a later tool turn made the server process the conversation again, the new expert ids replaced those of earlier turns, whose logprobs were kept. | not run: the effect comes from prefill and decode picking different experts on real kernels. In a toy engine both give the same ids, so the difference would have to be planted. |
| [SGLang #48666](https://github.com/sgl-project/sglang/pull/48666) | 2026-11 | With two-batch overlap, both halves of a split batch store their expert ids in device rows starting at 0 and overwrite each other. The returned routes belong to other tokens. | `e10` FAIL → PASS |
| [NeMo RL #4610](https://github.com/NVIDIA-NeMo/RL/pull/4610) | 2026-10 | vLLM records no expert route for the last sampled token of a call. The gap was filled with experts 0..k-1 and never replaced when the next turn routed that token, so the trainer replayed wrong experts at every turn boundary. | `t19` FAIL → PASS |
| [Miles #3146](https://github.com/radixark/miles/pull/3146) | 2026-10 | In BSHD mode the saved expert ids were flattened sample by sample while Megatron's router consumes tokens position by position, so tokens replayed the experts of other tokens. | `f07` FAIL → PASS |
| [slime #2175](https://github.com/THUDM/slime/pull/2175) | 2026-07 | With allgather_cp each rank holds one contiguous piece of the packed row, but the expert ids were still cut in the zigzag layout, so ranks replayed the ids of other tokens. | not run: it could run on CPU, but was not built because it would repeat f07 to f10. |
| [verl #6046](https://github.com/verl-project/verl/pull/6046) | 2026-04 | After #6029 a resumed request kept only the last call's expert ids. In fully async training the weights can change between the calls, so the first part of the response got ids from a different weight version. | `f11` UNKNOWN → UNKNOWN (the response spans two weight versions) |
| [verl #6029](https://github.com/verl-project/verl/pull/6029) | 2026-04 | When a request is aborted and resumed, the server returns expert ids for the whole sequence. They were appended to the ids of the first part instead of replacing them, which shifted every later token. | `f10` FAIL → PASS |
| [Miles #645](https://github.com/radixark/miles/pull/645) | 2026-02 | One padding row of -1 in a micro-batch made the replayed top-k fall back to the trainer's own routing for the whole micro-batch, and the filler always adds such rows, so replay was silently off. | `f06` FAIL → PASS |
| [vLLM #33013](https://github.com/vllm-project/vllm/pull/33013) | 2026-01 | Two faults in returning routed experts. The ids were recorded after load balancing (EPLB) had mapped experts to physical slots; and since #30623 the recording hook was looked up before the recorder existed, so servers returned zeros. | `e18` FAIL → PASS, `e22` FAIL → PASS |
| [verl #5037](https://github.com/verl-project/verl/pull/5037) | 2026-01 | vLLM reports expert ids for every layer, dense ones included. The replay code gave the i-th router row i, so with dense first layers every router replayed another layer's ids. | `f09` FAIL → PASS |
| [slime #1052](https://github.com/THUDM/slime/pull/1052) | 2025-12 | R3 returns one row of expert ids fewer than a sample has tokens. The packed rows were concatenated without filling that gap, so sample k of a pack read its ids k rows too early. | `f08` FAIL → PASS |

## Masks

Tokens are hidden from the model, counted although nobody sampled them, or left out.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [Megatron-LM #9697](https://github.com/NVIDIA/Megatron-LM/pull/9697) | 2026-12 | Sequence length was measured by looking for the last token that is not padding. With tokenizers where pad and end-of-text share an id, a sampled end token was cut from the packed row and from the loss mask. | `t04` FAIL → PASS |
| [AReaL #2004](https://github.com/inclusionAI/AReaL/pull/2004) | 2026-12 | Several sequences are packed into one row, but only flash attention read the sequence boundaries. With sdpa or eager attention each sequence also attended to the ones packed before it. | `t10` FAIL → PASS |
| [NeMo RL #4154](https://github.com/NVIDIA-NeMo/RL/pull/4154) | 2026-10 | With top-k/top-p, a sampled token can fall just outside the trainer's own candidate set because of rounding. Its trainer logprob is -inf, which was stored as 0.0 while the token stayed in the loss mask. | `t06` FAIL → PASS |
| [vLLM #54442](https://github.com/vllm-project/vllm/pull/54442) | 2026-10 | A structured-output request could be sampled from a logits row that never got its grammar mask. | not run: needs the CUDA rejection sampler and a pipeline-parallel hand-off. The recorded logprobs also stay consistent with the tokens, so a score comparison would not see it. |
| [Miles #2476](https://github.com/radixark/miles/pull/2476) | 2026-08 | Tool tokens get a placeholder rollout logprob of 0.0, but the dashboard subtracted it from the trainer's real value. This is a false alarm in a diagnostic; the run itself is healthy. | `f21` PASS → PASS (the run was healthy, the metric was wrong) |
| [SGLang #33423](https://github.com/sgl-project/sglang/pull/33423) | 2026-08 | Deterministic sampling derives its noise from a 32-bit hash. The largest hash value gives +inf, and added to the -inf of a masked token that is NaN, which wins the argmax, so a masked token is returned. | `e09` FAIL → PASS |
| [NeMo RL #2176](https://github.com/NVIDIA-NeMo/RL/pull/2176) | 2026-05 | Every assistant message was put in the loss mask, including assistant turns that came with the dataset prompt. The engine never sampled those, and their rollout logprob is a 0.0 filler. | `t05` FAIL → PASS |
| [verl #6345](https://github.com/verl-project/verl/pull/6345) | 2026-05 | With use_remove_padding=False the FSDP engine gave the attention mask the length of the response-only loss mask instead of the whole sequence, so the end of longer sequences was treated as padding. | `f04` FAIL → PASS |
| [verl #2543](https://github.com/verl-project/verl/pull/2543) | 2025-07 | The Megatron actor used attention_mask[:, -response_length:] instead of response_mask in its loss, so tool replies counted as generated tokens. | not run: verl recorded no rollout logprobs for multi-turn rollouts at that commit, so there is no A/C pair. The wrong mask is computed inside the loss and never saved. |
| [verl #213](https://github.com/verl-project/verl/pull/213) | 2025-02 | vLLM stops at every EOS id in generation_config, but the response mask was built from the tokenizer's single EOS id, so after any other stop token the padding stayed in the mask. | `f16` FAIL → PASS |
| [OpenRLHF 01b8a23](https://github.com/OpenRLHF/OpenRLHF/commit/01b8a23d79a8b4e965084cdf7d0c769dc569dc82) | 2024-06 | The trainer's attention mask was built as 'token is not EOS and not pad'. Chat templates that end each turn with the EOS token (Llama 3) had those prompt tokens hidden from the trainer. | `t08` FAIL → PASS |

## Two different scores

Temperature, filters, dropout or the output layer differ between the two sides.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [NeMo RL #5589](https://github.com/NVIDIA-NeMo/RL/pull/5589) | 2026-12 | Every pipeline stage divided its output by the sampling temperature. On all stages but the last, that output is hidden states, not logits, so the rest of the network ran on wrong activations. | `t24` FAIL → PASS |
| [TRL #8908](https://github.com/huggingface/trl/pull/8908) | 2026-12 | TRL's fused LM head replaces the model's own output layer. It skipped the model's logit multiplier (24 on Inkling) and included padded vocabulary rows in the normalization. | `t12` FAIL → PASS |
| [TRL #7866](https://github.com/huggingface/trl/pull/7866) | 2026-10 | vLLM reports the logprob within the top-k/top-p candidates it sampled from. The trainer normalized over the whole vocabulary, so its value is lower on every token. | `t13` FAIL → PASS |
| [vLLM #37144](https://github.com/vllm-project/vllm/pull/37144) | 2026-03 | Model Runner V2 handed the raw logits instead of the processed ones to the logprob step, so logprobs_mode=processed_logprobs silently returned raw values. | `e11` FAIL → PASS |
| [AReaL #940](https://github.com/inclusionAI/AReaL/pull/940) | 2026-02 | AReaL's own mixture-of-experts layer multiplied the router score into the expert's input instead of its output. Experts are non-linear, so the trainer ran a different function from the engine on the same weights. | `t20` FAIL → PASS |
| [verl #4755](https://github.com/verl-project/verl/pull/4755) | 2026-01 | verl did not set vLLM's logprobs_mode, whose default returns logprobs from before the temperature, while the trainer divides its logits by the temperature. | `f25` FAIL → PASS |
| [verl #4708](https://github.com/verl-project/verl/pull/4708) | 2025-12 | MegatronPPOActor.compute_log_prob never switched the model to eval(), so after the first update dropout was active while old_log_probs were computed. | `f17` FAIL → PASS |
| [vLLM #30846](https://github.com/vllm-project/vllm/pull/30846) | 2025-12 | The rejection sampler applied temperature and penalties to the target logits in place before the raw logprobs were taken. Tokens scored on draft steps got processed values although raw ones were asked for. | `e13` FAIL → PASS |
| [slime #557](https://github.com/THUDM/slime/pull/557) | 2025-10 | The FSDP actor passed the rollout temperature positionally into gather_log_probs_packed's unused cu_seqlens argument, so the trainer always scored at temperature 1. | `f01` FAIL → PASS |
| [SGLang #8375](https://github.com/sgl-project/sglang/pull/8375) | 2025-08 | Output logprobs were available only after temperature scaling. A trainer that scores at temperature 1 had no matching value until this change added RETURN_ORIGINAL_LOGPROB. | `e05` FAIL → PASS |
| [OpenRLHF #857](https://github.com/OpenRLHF/OpenRLHF/pull/857) | 2025-03 | Tokens were sampled at a temperature other than 1, but the trainer computed logprobs without dividing the logits by it. | `t07` FAIL → PASS |

## The engine's record

Scores are missing, stale or belong to an earlier attempt.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [SGLang #26510](https://github.com/sgl-project/sglang/pull/26510) | 2026-08 | For a request retracted while its prefill is in flight, the stream accumulator ends the logprob slice at max(len(output_ids), 1), so the next slice starts one entry too late. One logprob is lost and the request's values shift by one token. | `e02` FAIL → PASS |
| [AReaL #1554](https://github.com/inclusionAI/AReaL/pull/1554) | 2026-07 | vLLM's chat API reports -9999.0 when a logprob is missing or was clamped. AReaL stored that number as the token's sampling logprob. It now raises an error. | not run: the faulty code only copies a number it receives. The harness would have to put -9999.0 into the server's reply itself. |
| [NeMo RL #3297](https://github.com/NVIDIA-NeMo/RL/pull/3297) | 2026-07 | The worker stored the first entry of vLLM's per-token logprob dict instead of the entry for the sampled token. | not run: vLLM 0.20.0, the version checked, always puts the sampled token first. The fault would only show with a dict ordered by hand. |
| [slime #1995](https://github.com/THUDM/slime/pull/1995) | 2026-06 | The multi-agent example requested logprobs from the server, kept the token ids and dropped the logprobs, so its samples have no rollout_log_probs. | `f15` UNKNOWN → PASS (no engine scores, then real ones) |
| [slime #1861](https://github.com/THUDM/slime/pull/1861) | 2026-05 | In the retool example a sample that was aborted and generated again kept the logprobs of its first attempt, and the new ones were appended after them. | `f13` FAIL → PASS |
| [SGLang #20799](https://github.com/sgl-project/sglang/pull/20799) | 2026-04 | Speculative decoding with the overlap scheduler can accept tokens past max_new_tokens. The returned tokens are cut to the limit but the logprob lists are not. | `e03` FAIL → PASS |
| [slime #1130](https://github.com/THUDM/slime/pull/1130) | 2025-12 | From the second turn on, the retool example sent the server prompt + response as text. The server tokenized it again, so its logprobs can belong to other token ids than the ones saved for training. | `f14` FAIL → PASS |
| [vLLM #30059](https://github.com/vllm-project/vllm/pull/30059) | 2025-12 | The rejection sampler tested `if max_num_logprobs:`, which reads logprobs=0 (sampled token only) as no logprobs. Speculative steps return no rows and other steps do, so the list is short and misaligned. | `e16` FAIL → PASS |
| [SGLang #10702](https://github.com/sgl-project/sglang/pull/10702) | 2025-11 | The n-gram speculative worker computes no logprobs for the tokens it accepts, so only the first token, which comes from prefill, has one. | `e06` FAIL → PASS (one score for 15 tokens) |

## Precision

Rounding and invalid numbers.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [verl #9208](https://github.com/verl-project/verl/pull/9208) | 2026-12 | In batch-invariant mode the trainer copied the formula of a vLLM sampler that vLLM 0.34 removed. The new sampler rounds differently in the last bit. | not run: GPU kernels of vLLM 0.34. Visible only to an exact-equality check. |
| [verl #9106](https://github.com/verl-project/verl/pull/9106) | 2026-12 | The fused cross-entropy kernels computed the target logit and the row maximum on two code paths with different rounding, which could give logprobs above 0 for confident tokens. | not run: TileLang and Triton kernels for CUDA and Ascend. |
| [Miles #4107](https://github.com/radixark/miles/pull/4107) | 2026-11 | forward_only always called eval(), which also selects other attention kernels in Transformer Engine, so log_probs came from a slightly different function than the training forward. | not run: needs Transformer Engine on a GPU. |
| [SGLang #45855](https://github.com/sgl-project/sglang/pull/45855) | 2026-10 | With a shared fp32 logits buffer the bf16 LM head wrote fp32 output, so decode skipped a rounding step that prefill scoring applies. | not run: needs a CUDA kernel with fp32 output. The effect is about one bf16 rounding step, which is inside normal noise. |
| [Miles #1190](https://github.com/radixark/miles/pull/1190) | 2026-05 | The trainer divides its logits by rollout_temperature. For greedy rollouts that is 0, which makes every trainer logprob NaN. | `f20` FAIL → PASS |
| [Miles #811](https://github.com/radixark/miles/pull/811) | 2026-04 | Megatron's Float16Module casts buffers to bfloat16. expert_bias has to stay fp32, but the weight export could read it while it was rounded. | not run: needs the Megatron-Bridge export, and whether routing changes depends on near ties. |
| [slime #245](https://github.com/THUDM/slime/pull/245) | 2025-09 | process_rollout_data turned the server's logprobs into bfloat16 tensors, which keep 8 significant bits, before the trainer used them. | `f02` UNKNOWN → PASS (the engine's scores are the trainer's in bfloat16) |
| [OpenRLHF #634](https://github.com/OpenRLHF/OpenRLHF/pull/634) | 2024-12 | The trainer took log_softmax of bf16 logits, which rounds every logprob to 8 significant bits. | `t21` PASS → PASS (harmless, as expected) |

## Comparisons that prove nothing

One side was filled from the other, or from memory that was never written.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [Miles #3655](https://github.com/radixark/miles/pull/3655) | 2026-09 | With --use-rollout-logprobs the diagnostic took the rollout logprobs as the trainer's side as well, so train_rollout_logprob_abs_diff was exactly 0 whatever the trainer computed. | `f18` UNKNOWN → PASS (a copy, then a real recompute) |
| [Miles #1151](https://github.com/radixark/miles/pull/1151) | 2026-05 | The diagnostic took the logprobs of the training forward instead of the frozen pass. From the second optimizer step of a rollout on, these come from updated weights. | `f19` UNKNOWN → PASS (live scores, then frozen ones) |
| [vLLM #41411](https://github.com/vllm-project/vllm/pull/41411) | 2026-05 | Prompt logprobs collected from earlier prefill chunks lived in the batch object and were lost when the request was evicted from the batch before its prefill finished. Their rows are returned as uninitialized memory. | `e15` FAIL → PASS |
| [TRL #4857](https://github.com/huggingface/trl/pull/4857) | 2026-01 | The off-policy mask from DeepSeek-V3.2 should compare the current policy with the engine's sampling logprobs. It used the trainer's own old_per_token_logps, or a detached copy of the current values when those were not computed. | not run: the stored arrays are right. Only the loss reads the wrong one, so there is no wrong array to record. |

## Other

State shared between packed samples, different prompts and lost tokens.

| Fix | Merged | What went wrong | Before → after |
|---|---|---|---|
| [verl #9080](https://github.com/verl-project/verl/pull/9080) | 2026-12 | Qwen3.5 never received the boundaries of packed samples (cu_seqlens), so the state of its linear-attention layers ran on from one sample into the next. | `f23` FAIL → PASS |
| [Megatron-LM #8358](https://github.com/NVIDIA/Megatron-LM/pull/8358) | 2026-10 | Rotary embeddings created while capturing a CUDA graph went into a shared lru_cache. Their memory could be reused, or read by another graph, while the captured graph still depended on it. | not run: needs CUDA graphs. |
| [Miles #1272](https://github.com/radixark/miles/pull/1272) | 2026-06 | For packed Qwen3-VL batches the position ids were computed over the whole row and did not restart at each sample. | not run: needs Megatron-Bridge's Qwen3-VL model. |
| [NeMo RL #2529](https://github.com/NVIDIA-NeMo/RL/pull/2529) | 2026-05 | Packed batches were built without total_tokens, so Megatron did not build the per-token sequence index. Mamba layers need it to reset their state, so state leaked from one packed sample into the next. | not run: Megatron's Mamba layers need CUDA kernels. |
| [vLLM #42117](https://github.com/vllm-project/vllm/pull/42117) | 2026-05 | Resetting the prefix cache with running requests marks each of them to discard its next output, even when nothing is in flight. After a pause and resume the first valid token is dropped from the response but stays in the model's context. | `e19` FAIL → PASS |
| [NeMo RL #2443](https://github.com/NVIDIA-NeMo/RL/pull/2443) | 2026-05 | Not a bug: with force_on_policy_ratio the trainer stopped re-scoring and now fills prev_logprobs with zeros, because the loss ignores them. Listed because the same field silently stops being evidence. | `t23` PASS → UNKNOWN (not a bug, the scores became fillers) |
| [TRL #3698](https://github.com/huggingface/trl/pull/3698) | 2025-07 | With max_prompt_length set, prompts were padded, truncated and decoded back to text for vLLM with the padding still in them. The engine generated after a run of pad tokens that the trainer masked out. | `t22` FAIL → PASS |

## What to read first

- [SGLang #39534](https://github.com/sgl-project/sglang/pull/39534): the weight update failed on one rank and the server reported success. Both sides carried the same revision.
- [SGLang #35883](https://github.com/sgl-project/sglang/pull/35883): all weights were new except a cached copy of the router.
- [verl #7014](https://github.com/verl-project/verl/pull/7014): a lazy generator was read after the adapter had been taken out again, so the engine never saw it.
- [slime #2593](https://github.com/THUDM/slime/pull/2593): one restarted worker, and every later answer went to the request before it.
- [vLLM #42117](https://github.com/vllm-project/vllm/pull/42117): one token vanished from the response at a pause and stayed in the context.
- [NeMo RL #2443](https://github.com/NVIDIA-NeMo/RL/pull/2443) is not a bug. A field that used to be evidence became a filler of zeros, and the check has to notice.
