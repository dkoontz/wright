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
- [ ] A developer runs the examples on their own server and confirms the answers (needs a card window).

## Result (validation pass 1, 2026-11-19)

Draft collected, nothing published: three example images, the question used,
and the server's answer, in `evidence/validation-pass1/examples-draft.md`.
Publication (where they get published) still pending. (Superseded above.)
