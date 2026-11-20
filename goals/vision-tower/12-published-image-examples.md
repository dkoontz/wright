# Published image examples

As an app developer, I want published image examples with the answer each one gets, so that I can judge my results.

Requires: #2

## Result (publication, 2026-11-19)

Published: `docs/vision-examples.md` holds the three images (copies in
`docs/images/`), the exact request for each, the answer the server gave, and a
two-image example. Each answer cites its evidence file. The single-image answers
came from the validation pass 1 server; the multi-image answer and the repeat
check came from the card runs at `b8c4813` (`evidence/story07/fix3/`) and the
story 04 verification at `18dc2fe` (`evidence/story04/verify5/`).

- [x] The examples and their images are published where a developer can find them.
- [x] Each example gives the exact request (model placeholder, `temperature 0`, the question).
- [x] Each example gives the answer a verified build produced, quoted verbatim, with its evidence file.
- [x] A developer runs the examples on their own server and confirms the answers (needs a card window).

## Result (card session, 2026-11-20)

Confirmed on typhon: all four examples (red42, blue99, page, red42+blue99) returned
HTTP 200 with `finish_reason` stop, the published answers word for word, and the
published `prompt_tokens` (273 / 273 / 508 / 560). The images matched their
published sha256. The server ran at ctx 131072 (the published answers came from a
ctx 262144 server); that made no difference to the answers. Evidence:
`evidence/card-session-1120/story12/`.

## Result (validation pass 1, 2026-11-19)

Draft collected, nothing published: three example images, the question used,
and the server's answer, in `evidence/validation-pass1/examples-draft.md`.
Publication (where they get published) still pending. (Superseded above.)
