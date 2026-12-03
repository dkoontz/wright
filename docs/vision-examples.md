# Image examples with the answer each one gets

These examples let an app developer check a vision server against known results.
Each example is one request with `temperature 0`, an image from this page, and the
answer that the pinned DeepSeek-V4.1-Flash build gave on 8 Gaudi 2 cards. If your
server returns the same answer, your vision path works. The answers came from
the build at `b8c4813` and from the story 04 card verification (change committed
as `18dc2fe`). [Evidence](#evidence) names the file behind each answer.

The checkpoint is the pinned vision build. Read
[the pinned DeepSeek vision build](deepseek-vision-build.md) for its revision and
geometry. The server example below uses the alias `ds41-vision`; replace it with
the model ID that your `GET /v1/models` reports.

## The images

Copy the images into your project, or make them again with
[`mkpng.py`](../goals/vision-tower/evidence/validation-pass1/mkpng.py) (Python
standard library only):

```sh
python3 mkpng.py red42.png 896 448 200,30,30 "HELLO 42"
python3 mkpng.py blue99.png 896 448 30,60,200 "HELLO 99"
python3 mkpng.py page.png 1024 768 20,50,80 "INVOICE 7|TOTAL 148|PAGE 3"
```

| File | Size | Content | sha256 |
|---|---|---|---|
| [images/red42.png](images/red42.png) | 896 x 448 | red background (rgb 200,30,30), white text "HELLO 42" | `6ea249695e982eae31bb980b98ef51aab8f60578c720ea701d8339fbff9d832b` |
| [images/blue99.png](images/blue99.png) | 896 x 448 | blue background (rgb 30,60,200), white text "HELLO 99" | `3670826ab4d0a011985a45a78b90af16005ecaf8859ed2af824f300609ec89e0` |
| [images/page.png](images/page.png) | 1024 x 768 | dark blue page (rgb 20,50,80), three white lines "INVOICE 7", "TOTAL 148", "PAGE 3" | `ecf673b956a0ff57b657841eb5a322459839356e9a486723cacfb3cc356c4a73` |

## The examples

All requests use `temperature 0` and `max_tokens 48`. The image travels as a
base64 data URL. The server accepts only data URLs; it never fetches a remote
URL. The `prompt tokens` column comes from `usage.prompt_tokens` and is a useful
extra check of the image geometry.

Send the request below to `http://127.0.0.1:8083/v1/chat/completions`:

```bash
IMAGE=$(python3 -c "import base64;print(base64.b64encode(open('docs/images/red42.png','rb').read()).decode())")
curl -sS http://127.0.0.1:8083/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"ds41-vision\",
    \"temperature\": 0,
    \"max_tokens\": 48,
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${IMAGE}\"}},
        {\"type\": \"text\", \"text\": \"What color is the background and what text does the image show?\"}
      ]
    }]
  }"
```

The server answered (evidence file `12a.resp`):

> The background is red and the text says "HELLO 42".

The other examples use the same body with a different image and question:

| # | Image | Question (the `text` part) | Answer | Prompt tokens |
|---|---|---|---|---|
| 1 | `red42.png` | `What color is the background and what text does the image show?` | The background is red and the text says "HELLO 42". | 273 |
| 2 | `blue99.png` | `What color is the background and what text does the image show?` | The background is blue and the text says "HELLO 99". | 273 |
| 3 | `page.png` | `What text appears on this page?` | The text on the page is:<br><br>INVOICE 7<br>TOTAL 148<br>PAGE 3 | 508 |
| 4 | `red42.png` + `blue99.png` (one request) | see below | Image 1: red, HELLO 42<br>Image 2: blue, HELLO 99 | 560 |

Example 4 puts both images in the same message, `red42.png` first, and asks:

```text
You are shown exactly two images, image 1 first and image 2 second. Answer with two
lines:
Image 1: <background color>, <text>
Image 2: <background color>, <text>
```

The answer names each image separately, in request order. A server that answers
only one image for a two-image request fails this example.

Each example fits one step's aligner region, which holds 1024 rows. Examples 1 to 3
carry one image each, and example 4 carries 484 rows. [How many images one request
can carry](#how-many-images-one-request-can-carry) gives the rule and the counts.

## How to re-run and judge

1. Serve the model, then run `uv run scripts/check_server.py URL --image
   docs/images/red42.png --output artifacts/server-check.json`. The `--image`
   flag turns on the vision checks. This confirms that the server takes images at
   all.
2. Send the four requests above, and compare the `content` of
   `choices[0].message` with the answers in the table.
3. Judge the answer by its facts, not its wording. The background color and the
   text must match. The sentence around them can change between builds: at
   `b8c4813` the same red image answered "The image has a solid **red**
   background and displays the text "**HELLO 42**" in white, pixelated letters."
   for a slightly different question. `usage.prompt_tokens` must match too,
   because it shows that your image geometry matches the pinned checkpoint.

Repeated requests for one image must give the same answer. A repeat hits the
aligner-row cache and answers faster (about 0.6 s for these images), while
`resin:vision_cache_hits_total` advances and `resin:vision_images_total` stays
put. Read [metrics](metrics.md) for these counters.

## How many images one request can carry

One step's aligner region holds 1024 rows, and the images of a request stack into it in request
order. Size a request by its rows, not by its image count. The limit applies to one step, because
the engine rewrites the region every step. It is the checkpoint's own `max_image_tokens`. One
image always fits, at any shape. An overflow is always a sum over the request's images.

One image fills `ceil(n_h / 3) * ceil(n_w / 3)` rows. `(n_h, n_w)` is its patch grid, after the
geometry in [the pinned vision build](deepseek-vision-build.md). The engine enlarges an image
whose area falls under 544 x 544 (295,936 pixels) to that area, and shrinks an image that would
fill more than 1024 rows. Otherwise the patch grid holds one patch per 14 pixels, so an image of
W x H pixels fills `ceil(W / 42) * ceil(H / 42)` rows.

| Image | Rows | Most images of this size in one request |
|---|---|---|
| 100 x 100 (scaled up to 544 x 544) | 169 | 6 |
| 560 x 560 | 196 | 5 |
| 630 x 630 | 225 | 4 |
| 672 x 672 | 256 | 4, which is 1024 rows exactly |
| 700 x 700 | 289 | 3 |
| 840 x 840 | 400 | 2 |
| 1280 x 800 | 620 | 1 |
| 896 x 448 (`red42.png`, `blue99.png`) | 242 | 4 |
| 1024 x 768 (`page.png`) | 475 | 2 |

The server refuses a request past the limit with HTTP 400 and `invalid_request_error`, before it
does any card work. The message names both numbers, so one pass fixes the request:

```json
{"error": {"type": "invalid_request_error", "message": "the request's images need 1280 aligner rows in one step, and one step's aligner region holds 1024 rows (max_image_tokens). The engine rewrites the region every step, so one image always fits and several images stack their rows. Send fewer images per request."}}
```

The count is the rows of one request, so a conversation that resends its images counts them
again on each turn. Run `scripts/probe_vision_turns.py --ask-index` to see what a conversation
asks of the region. Earlier builds answered such a request with HTTP 200 and wrong content,
because rows past the region took the place of an earlier image.
[The measurements](../goals/vision-tower/reports/aligner-region-cap.md) record that behavior.

The rows a step sums into the region are one request's rows. An image request's prefill step
carries that request and no other row, so a second image request in flight waits for its own step
instead of adding to the first one's sum. A request whose own images fit is therefore always
served, whatever else is in flight, and the refusal above is the only one an image request can
meet.

**Concurrent image requests each answer from their own image.** Two one-image requests that the
server runs at the same time used to describe one of the two images, both with HTTP 200; builds
before the
[story 19](../goals/vision-tower/19-two-image-requests-in-one-step-answer-one-image.md) fix do
that, and sending image requests 0.1 s apart was the workaround. The step's media table now names
the step row that carries each image, so a row merges only its own image. The scheduler also gives
each image request its own prefill step, so two image requests in flight no longer meet in one step
at all, though they still decode together. Measured on 8 cards: two and four concurrent image
requests each answer from their own image, and a decode step carrying two image requests keeps its
answers. Images inside one request, and images across the turns of one conversation, were never
affected:
[../goals/vision-tower/reports/step-batch-image-cross-talk.md](../goals/vision-tower/reports/step-batch-image-cross-talk.md)
records what was measured and what was ruled out, and
[the acceptance criteria](../goals/vision-tower/19-two-image-requests-in-one-step-answer-one-image.md#acceptance-criteria)
record which checks have run.

**An image request answered beside a text request is a known gap.** Image and text requests that are
in flight together are both served, and the image answer is right, but the text answer can come back
garbled and name the image's content, again with HTTP 200. Holding the text request back 0.4 s or
1.0 s after an image request fails 12/12 trials either way; holding it back 3.0 s, past the point
where the image request has finished, is clean 12/12. Sending the text after the image reply has
finished is the only shape measured clean, until that defect is fixed. Reproduce it with
`scripts/probe_vision_mixed.py --stagger 0.4`; [the report](../image_and_text_intermix.md) states
what is measured, what is ruled out, and the work plan.

## Evidence

Every answer above is the raw `choices[0].message.content`, copied verbatim from
a response body in the repository. The server was `ds41-vision` on typhon.lan
(8 Gaudi 2 cards, ctx 262144, `--spec-draft-n-max 3`).

| Example | Evidence file | Build that produced the answer |
|---|---|---|
| 1, 2, 3 | `goals/vision-tower/evidence/validation-pass1/12a.resp`, `12b.resp`, `12c.resp` | The live vision server of validation pass 1, evidence commit `0cc7c40` |
| 4 | `goals/vision-tower/evidence/story04/verify5/03-red-blue.resp` | The story 04 multi-image fix, commit `18dc2fe`, verified on cards |
| 4, repeat check | `goals/vision-tower/evidence/story07/fix3/v6.resp` | Commit `b8c4813`: the same two images in one request answered correctly again, from the align cache. That run worded it as "**Image 1:** * **Color:** Red * **Text:** HELLO 42 / **Image 2:** * **Color:** Blue * **Text:** HELLO 99" |
| 1, wording at `b8c4813` | `goals/vision-tower/evidence/story07/fix3/c1.resp`, `v4.resp` | Commit `b8c4813`: red42 answered correctly cold and on a cache hit |

The validation pass 1 server produced the single-image answers. The `verify5`
run and the run at `b8c4813` produced the multi-image answer. Each evidence
directory carries its raw request body (`.json` or `.resp`), so you can compare
a request byte for byte.
