# One image, one question

As an app developer, I want to ask about one image, so that I can test my
client.

Requires: #1

## Acceptance criteria

- [x] Given the server serves the pinned DeepSeek model, when I POST
      /v1/chat/completions with one base64 data-URL PNG and a text question,
      then I get 200 and a text answer that correctly reflects the image
      content, with finish_reason stop.
- [x] Given the same request with "stream": true, when I send it, then the
      answer arrives as SSE chunks and ends with [DONE], like a text request.
- [x] Given a sample image, when the operator runs the qualification script
      with its image flag pointed at the server, then the image check reports
      pass.

## Plan

- Clear the registry's media flag for this preset. This also makes
  `/v1/models` report image input; story 09 is now a verification of that.
- At startup, load the vision tower weights from the first weight shard into
  the arena, on the rank that runs the tower.
- Build the 32-block vision program on Gaudi, ported from the checkpoint's
  reference code; run it once per image before the language prefill. Gaudi
  only — no CPU fallback path.
- At prefill, merge each image's embeddings into the language model's input
  embeddings at the image-token positions, keeping the span intact across
  prefill chunks.
- Accept media in the runner's plan check; add one Gaudi test with a pinned
  image and a greedy answer.

## Out of scope

- Several images in one request (story 04); follow-ups and reuse (stories 05,
  07); friendlier bad-input errors (story 03); token accounting (story 06);
  metrics (story 11); other model families; video.

## Notes from refinement

- The path is already plumbed end to end except the runner: the recipe
  prepares `MediaInput` (all six formats decode in resin-recipe), the Engine
  carries it in the plan's media slot, and plan_transport ships native media
  arrays to the runner. Only the runner's plan check refuses it today.
- The 259 `vision.*` tensors all live in the first safetensors shard
  (story 01 verified this on the checks copy).
- Reference code inside the checkpoint: `inference/vision.py`,
  `inference/image_processor.py`.
- The qualification script (scripts/check_server.py) already has an `--image`
  flag that posts "Describe this image briefly"; no preset enables image
  warmup yet.
