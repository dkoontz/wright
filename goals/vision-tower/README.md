# Vision tower backlog

Vision for DeepSeek-V4.1-Flash on 8 Gaudi 2 cards. App developers send screenshots
and documents with a question, and get an answer over `/v1/chat/completions`.

Inference runs on typhon.lan, SSH in using dkoontz@typhon.lan. No inference server is running on the server so you may start test services as needed. When you deploy changes, put your modified version of wright at ~/inference/wright-vision/ds4.1.

## Vision (in progress)

Goal: vision for DeepSeek-V4.1-Flash on 8 Gaudi 2 cards. App developers send  
screenshots and documents with a question, and get an answer over  
`/v1/chat/completions`. 

### Stack

- Model: DeepSeek-V4.1-Flash, checkpoint `deepseek-ai/DeepSeek-V4.1-Flash-1017`,  
revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.
- The checkpoint holds its own vision tower: 259 `vision.*` tensors, 32 blocks,  
hidden size 1024, 16 heads, patch 14, BF16.
- `config.json` sets `max_image_tokens: 1024`, `min_pixels: 544x544`,  
`downsample_ratio: 3`, and `image_token_id: 129264`. The model has no video path.
- Reference code inside the checkpoint: `inference/vision.py`,  
`inference/image_processor.py`.
- Checkpoint mount on the serving host: `/models/deepseek-v41-flash-1017`. The  
copy used for checks lives on `typhon` at  
`~/inference/models/DeepSeek-V4.1-Flash-1017` (`ssh dkoontz@typhon.lan`).  
[The pinned build](../../docs/deepseek-vision-build.md) records the revision,  
the vision weights, and the pin-check command.
- Entry point: `/v1/chat/completions` only. Image input is a base64 data URL.  
PNG, JPEG, WebP, GIF, BMP, and TIFF are in scope.

### Expensive decisions

- First model family: DeepSeek-V4.1-Flash. Its geometry sets the token layout  
that the other families inherit.
- Accepted image input: base64 data URLs. Remote URL fetching stays off.
- Image tokens count against the 131,072 token context limit. An over-long  
request fails the way an over-long text request fails today.
- One image's work is reusable across requests, keyed by image content.
- Layouts that must work: 8 cards, one model, still images only.

### State of the code today

- CPU media preprocessing exists in  
[`crates/resin-recipe/src/media/`](../../crates/resin-recipe/src/media/). It decodes,  
resizes, and patchifies for the Qwen, GLM, DeepSeek, Gemma, and Inkling  
recipes. DeepSeek geometry already matches the checkpoint above.
- `BatchPlan` carries a `media` slot to the runners. Each Gaudi runner refuses  
it: `check_plan` in `crates/resin-py/src/gaudi_qwen.rs` returns "this runner  
has no vision tower; text prompts only".
- `deploy/models.py` has a `media: bool` per `ModelSpec`, false for every Gaudi  
model. `/v1/models` reports it as `supports_vision`.
- The playground UI already sends an `image_url` part.

## Stories

- [01-pin-deepseek-vision-setup](01-pin-deepseek-vision-setup.md) — As a server operator, I want the DeepSeek vision setup pinned, so that all stories share one build.
- [02-one-image-one-question](02-one-image-one-question.md) — As an app developer, I want to ask about one image, so that I can test my client. Requires: #1
- [03-clear-errors-for-bad-image-input](03-clear-errors-for-bad-image-input.md) — As an app developer, I want bad image input refused with a clear error, so that I can fix my client. Requires: #2
- [04-several-images-in-one-request](04-several-images-in-one-request.md) — As an app developer, I want several images in one request to stay distinct, so that I can compare screenshots. Requires: #2
- [05-images-stay-in-the-conversation](05-images-stay-in-the-conversation.md) — As an app developer, I want earlier images to stay in the conversation, so that I can ask follow-ups. Requires: #2
- [06-image-tokens-count-in-the-context-limit](06-image-tokens-count-in-the-context-limit.md) — As an app developer, I want image tokens counted in the context limit, so that long requests fail like text ones. Requires: #2
- [07-repeat-an-image-without-repeat-work](07-repeat-an-image-without-repeat-work.md) — As an app developer, I want a repeated image to reuse its earlier work, so that repeat calls stay fast. Requires: #2
- [08-text-only-models-refuse-images](08-text-only-models-refuse-images.md) — As an app developer, I want a preset that serves text only to refuse images clearly, so that I get no silent wrong answer. Requires: #2
- [09-v1-models-reports-vision](09-v1-models-reports-vision.md) — As a server operator, I want `/v1/models` to show that this model takes images, so that clients pick it for vision. Requires: #2
- [10-text-only-speed-holds](10-text-only-speed-holds.md) — As a server operator, I want text-only speed to stay where it is, so that my throughput results hold. Requires: #1
- [11-image-work-in-metrics](11-image-work-in-metrics.md) — As a server operator, I want each request's image work in the metrics, so that I can find a slow one. Requires: #2
- [12-published-image-examples](12-published-image-examples.md) — As an app developer, I want published image examples with the answer each one gets, so that I can judge my results. Requires: #2
- [13-vision-with-drafting-on](13-vision-with-drafting-on.md) — As a server operator, I want vision to work with speculative decoding on, so that one server gives both images and text speed. Requires: #2
- [14-post-accept-runner-error-kills-server](14-post-accept-runner-error-kills-server.md) — As a server operator, I want one bad request to fail only that request, so that other clients keep their answers. Found during story 04 work; no story owns it yet.
- [15-refusal-ends-the-8-card-server](15-refusal-ends-the-8-card-server.md) — As a server operator, I want one bad image request to fail only that request on the serving layout, so that the other clients of an 8-card server keep their answers. Found while implementing #14; the collective step vote needs a refusal bit.
- [17-refuse-a-request-past-the-aligner-region](17-refuse-a-request-past-the-aligner-region.md) — As an app developer, I want a request whose images exceed one step's aligner region to be refused clearly, so that I get no silent wrong answer. Found 2026-11-22 testing several screenshots in one conversation; the story carries the measurements and the measurement traps that first overstated the limit. Requires: #2
- [18-vision-memory-is-not-in-the-reserve](18-vision-memory-is-not-in-the-reserve.md) — As a server operator, I want the vision buffers counted in the reserve they draw on, so that raising the aligner region fails with numbers instead of a malloc error after the weights load. Found 2026-11-22 working out what story 17's "grow the region" option would cost. Requires: #2
- [19-two-image-requests-in-one-step-answer-one-image](19-two-image-requests-in-one-step-answer-one-image.md) — As an app developer, I want each of my concurrent image requests to answer from its own image, so that sending two screenshots at once is not a lottery. Found 2026-11-26 on 8 cards; diagnosed and fixed without a card, and the card criteria wait for a window. Requires: #2, #4
- [20-one-image-request-per-step](20-one-image-request-per-step.md) — As an app developer, I want concurrent image requests never to be refused for each other's sake, so that the only limit I can hit is the size of my own request. Option 1 of the three story 19 left open: a prefill step carries one image request's images and no other row's image. Requires: #17, #18, #19
- [21-text-row-beside-image-row-answers-with-the-image](21-text-row-beside-image-row-answers-with-the-image.md) — As an app developer, I want a text request to answer from its own prompt even while an image request is being served, so that sending a screenshot and a question at once does not corrupt the question's answer. Found 2026-11-28 on 8 cards, measuring story 20: the text answer comes back garbled and names the image's own number. HTTP 200, so nothing reports it. Requires: #19, #20

## Out of scope

Other model families (GLM-5.3-Flash, Qwen3.8, Mistral-Large-4), video input, the
playground UI, `/v1/responses`, and `/v1/messages`.