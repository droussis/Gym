# Multilingual Instruction Following

Instruction-following verification for **Latin, Cyrillic and Greek** scripts.

The sibling [`instruction_following`](../instruction_following) server runs the
IFEval-G checkers (`verifiable-instructions`, i.e. `open_instruct/IFEvalG`)
unmodified. Those checkers encode English assumptions that fail *silently* on
other languages — returning the wrong boolean rather than raising. Under RLVR
that is either a constant-zero reward on a constraint the model cannot satisfy,
or free reward on a constraint it never satisfied.

This server corrects them and gates each constraint on whether it is meaningful
in the row's language.

## What differs from `instruction_following`

| | `instruction_following` | this server |
|---|---|---|
| Checkers | IFEval-G as-is | IFEval-G + 8 corrections |
| Language | implicit English | `language` per row, drives verification |
| Ineligible constraints | scored, often wrongly | rejected (or scored 0) |
| Language ID | `langdetect` | fastText, calibrated |

Concrete examples, all measured (see `multilingual_if/profile.yaml`):

- `count:lowercase_counting` uses `\b[a-z]+\b`, which matches **zero** characters
  in Cyrillic and Greek — "at most N lowercase words" passes for free.
- `change_case:english_lowercase` is `value.islower() and langdetect.detect(value) == "en"`.
  `islower()` is already Unicode-correct; the English conjunct alone makes the
  constraint unsatisfiable outside English.
- `count_words` uses `\w+`, which excludes combining marks, so the same Polish
  sentence counts as 14 words (NFC) or 18 (NFD). Model output form is not guaranteed.
- `count_sentences` loads `punkt/english.pickle` by name. Greek marks questions
  with `;`, so a 3-question Greek paragraph segments as 1 sentence.
- `ResponseLanguageChecker` returns `True` from its `LangDetectException` path, so
  an emoji-only response satisfies "respond entirely in Bulgarian".

## Row format

```jsonc
{
  "id": 1,
  "language": "el",                    // required for multilingual rows
  "instruction_id_list": ["length_constraints:number_words", "language:response_language"],
  "kwargs": [{"relation": "at least", "num_words": 40}, {"language": "el"}],
  "prompt": "…",
  "responses_create_params": {"input": [{"role": "user", "content": "…"}]}
}
```

`language` may sit at the top level or under `verifier_metadata` — both are
accepted, matching the sibling server's migration behaviour. A row without it
falls back to `config.default_language` (`en`), so an existing English dataset
runs unchanged.

## Config

| key | default | meaning |
|---|---|---|
| `default_language` | `en` | used when a row has no `language` |
| `strict_eligibility` | `true` | raise on an ineligible constraint rather than scoring it 0 |
| `num_processes` | `32` | bound on concurrent verification |

`strict_eligibility` defaults to raising on purpose. An ineligible constraint
reaching the verifier means synthesis was not gated on `eligible_ids(lang)`, and a
silent 0 would look like a model failure rather than a data bug. Set it to `false`
when scoring a dataset you did not generate.

## Run

```bash
gym env start --resources-server multilingual_instruction_following
gym env test  --resources-server multilingual_instruction_following
```

The fastText LID model is resolved at startup (not on first request, so a missing
model fails fast). It is **not** committed here — fastText's pretrained models are
CC-BY-SA, incompatible with Apache-2.0. `multilingual_if/setup_lid.py` resolves it
from `$MULTILINGUAL_IF_LID_MODEL`, a local copy, the `ftlid` package (which vendors
`lid.176.ftz` verbatim — the usable path when `dl.fbaipublicfiles.com` is blocked
by an egress proxy), or a direct download.

Note `numpy<2` in `requirements.txt`: `fasttext` 0.9.3 calls
`np.array(probs, copy=False)`, which raises on numpy 2 at `predict()` time rather
than at import — an unpinned install fails mid-run, not at setup.

## Supported languages

`en de fr es it pt nl pl cs sk hu ro fi et lv lt sv da bg uk ru el ca mt`

Measured 48/48 true positives and 0/552 false positives across all cross-language
pairs. **Not** supported as `response_language` targets: `ga` (generic prose →
`sk` @ 0.22), `nn` (→ `no`), `sl` (→ `sr` @ 0.39), and `bs`/`hr`/`sr` (lid.176
carries a separate `sh` label, so four labels split the mass).

Note that 13 of the 24 supported languages are absent from upstream's
`LANGUAGE_CODES`, so `build_description(language="el")` raises `KeyError`. This
server handles the overridden constraints without touching upstream instruction
state, which is why they work here.

## Provenance

`multilingual_if/` is a vendored copy of the canonical implementation in the
IFDecorator fork — see [`multilingual_if/PROVENANCE.md`](multilingual_if/PROVENANCE.md).
Edit the canonical copy and re-sync; do not edit in place, or the synthesis and
verification sides drift.
