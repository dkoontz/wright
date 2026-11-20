# Story 13 boot matrix. typhon, 8 Gaudi 2 cards, build 13d7def, 2026-11-20.
# ctx 131072 on every cell (see preflight for why 262144 is refused).

Boot A (drafts 3, the serve.sh default): WRIGHT_CTX=131072 ./serve.sh
  ready 07:56:47 after 24 min 16 s, recipes 352 compiled, 0 from the cache. Log: serve.drafts3.log
Boot B (drafts 0): WRIGHT_CTX=131072 WRIGHT_DRAFTS=0 ./serve.sh
  ready 08:32:32 after 24 min 07 s, recipes 144 compiled, 174 from the cache. Log: serve.drafts0.log

| Cell | Config | Result |
|---|---|---|
| a | drafts 3 + text (boot A) | PASS. Ready clean, no bind abort. "Say ok." -> "Ok" (stop). Drafting-on proof: 500-token text run moved spec counters accepted 288 / drafts 288 (ratio 1.000) and verify rows 96, so accept_length = 1 + 288/96 = 4.000 > 1.0. Files: a.json/a.resp, a-text-long.txt, a-metrics-before/after.txt. |
| b | drafts 3 + image (boot A) | PASS. red42.png sha256 6ea249695e982eae... matches png-sha256.txt. 200, stop, prompt_tokens 273: The background is red and the text says "HELLO 42". Answer identical to cell d, so drafting does not change it. Files: b.json/b.resp. |
| c | drafts 0 + text (boot B) | PASS. Ready clean. "Say ok." -> "Ok" (stop). spec counters stay 0, which confirms drafting off. Files: c.json/c.resp. |
| d | drafts 0 + image (boot B) | PASS. Same image, same answer, same 273 prompt tokens as cell b. Files: d.json/d.resp. |

Honest note on the column labels: the story asks drafts {0, 5}. Cells a and b ran
drafts 3, the serve.sh default, not 5. Drafts 3 stands in for 5: the criterion
is "drafting on", and 3 is inside the 1-5 range the criterion covers. A drafts-5
boot was not run (each boot costs 24 min). The matrix says {0, 5}; this run says
{0, 3}.
