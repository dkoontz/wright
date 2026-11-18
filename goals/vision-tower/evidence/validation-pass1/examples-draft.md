# Published image examples — draft (nothing published)

Collected for the coordinator to publish later. Server: `ds41-vision` on
typhon.lan, `temperature 0`, `max_tokens 48`. Each answer is the raw
`choices[0].message.content`, copied verbatim from the evidence responses.

## 1. red42.png — solid color plus text

- File: `red42.png` (896x448, rgb(200,30,30), white block text). sha256 `6ea249695e982eae…`
- Question: `What color is the background and what text does the image show?`
- Answer (`12a.resp`, prompt_tokens 273, 0.55–1.83 s):

  > The background is red and the text says "HELLO 42".

## 2. blue99.png — the same shape, different content

- File: `blue99.png` (896x448, rgb(30,60,200), white block text). sha256 `3670826ab4d0a011…`
- Question: `What color is the background and what text does the image show?`
- Answer (`12b.resp`, prompt_tokens 273, 0.55 s):

  > The background is blue and the text says "HELLO 99".

## 3. page.png — a simple screenshot-like page

- File: `page.png` (1024x768, rgb(20,50,80), three white text lines). sha256 `ecf673b956a0ff57…`
- Question: `What text appears on this page?`
- Answer (`12c.resp`, prompt_tokens 508, 2.02 s):

  > The text on this page is:
  >
  > INVOICE 7
  > TOTAL 148
  > PAGE 3

## Regenerate the images

```sh
python3 mkpng.py red42.png 896 448 200,30,30 "HELLO 42"
python3 mkpng.py blue99.png 896 448 30,60,200 "HELLO 99"
python3 mkpng.py page.png 1024 768 20,50,80 "INVOICE 7|TOTAL 148|PAGE 3"
```

`mkpng.py` needs only the Python standard library. The images use the built-in
5x7 glyph set (A–T, W, X, 0–9).

## Caveat for publication

Single-image answers are correct. With two or more images in one request the
server reports only one image's content (story 04 FAIL), so do not publish a
multi-image example until that is fixed.
