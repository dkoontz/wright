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

## One request has a row limit

One step's aligner region holds 1024 rows, and a request's images stack into it.
An image that starts past row 1024 is not merged at all, and its span takes the
rows of an earlier image: the answer then describes the wrong image, and the
request still succeeds. An image that only just reaches into the region reads
less reliably than one that fits. The four examples above fit. A request that
carries several screenshots can pass the limit: 6 images of 100 x 100 fit and the
8th's content never arrives; 2 of 1280 x 800 fit and the 3rd does not. One image
per request always fits, because one image's geometry is capped at 1024 rows. To
check a server's limit and see which image an answer describes, run
`scripts/probe_vision_turns.py --ask-index`; the diagnosis is in
[the aligner region cap](../goals/vision-tower/reports/aligner-region-cap.md).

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
