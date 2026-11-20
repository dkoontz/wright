# Story 12 examples run on typhon, 2026-11-20 08:06Z, ctx 131072, drafts 3, server ds41-vision:8083

Images verified against published sha256 (docs/vision-examples.md): red42.png
6ea249695e982eae..., blue99.png 3670826ab4d0a011..., page.png
ecf673b956a0ff57... all match.

| # | Image(s) | prompt_tokens | Answer this run | Published answer | Verdict |
|---|---|---:|---|---|---|
| 1 | red42.png | 273 (pub 273) | The background is red and the text says "HELLO 42". | same | MATCH verbatim |
| 2 | blue99.png | 273 (pub 273) | The background is blue and the text says "HELLO 99". | same | MATCH verbatim |
| 3 | page.png | 508 (pub 508) | The text on the page is:\n\nINVOICE 7\nTOTAL 148\nPAGE 3 | same | MATCH verbatim |
| 4 | red42+blue99 | 560 (pub 560) | Image 1: red, HELLO 42\nImage 2: blue, HELLO 99 | same | MATCH verbatim |

All four requests: HTTP 200, finish_reason stop, temperature 0, max_tokens 48.
Files: 12-red.{json,resp}, 12-blue, 12-page, 12-redblue. ctx 131072 (published
answers came from a ctx 262144 server); prompt-token counts still match.
