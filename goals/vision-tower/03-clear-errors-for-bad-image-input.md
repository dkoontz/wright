# Clear errors for bad image input

As an app developer, I want bad image input refused with a clear error, so that I can fix my client.

Requires: #2

## Result (validation pass 1, 2026-11-19)

PASS on the live server. All seven bad-input cases return HTTP 400 with a
specific `invalid_request_error` message; no crash. Open question: a 19.8 MB
image is accepted with no size cap. Evidence:
`evidence/validation-pass1/`, `reports/validation-pass1.md`.
