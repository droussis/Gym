# EU+ post-training: environment atlas

**Status: planning notes, not implementation. Nothing here changes Gym code.**
This directory records which NeMo Gym environments already provide which RL
abilities for a EU+ language post-training programme, and what would have to be
built. It will evolve.

The companion design document lives in a **separate repository**
(`IFDecorator`), at `docs/MULTITURN_SYNTHESIS.md`. That one describes the
synthetic data generation pipeline; this one describes the environments that
consume its output.

---

## 1. Where the environments live

**NeMo-RL is the trainer; NeMo Gym holds the environments.** There is no separate
environment registry inside NeMo-RL — a GRPO run points at Gym resources servers.
Gym ships trainer integration guides under
`fern/versions/latest/pages/training-tutorials/`:

- `nemo-rl-grpo/`
- `verl.mdx`
- `unsloth.mdx`
- `offline-training-w-rollouts.mdx`
- `multi-environment-training.mdx` — **the relevant one here.** Mixing several
  environments in one run is the intended path, which is how the portfolio below
  is meant to be consumed.

### Read the `verified` flag correctly

Exactly one of the 106 resources servers carries `verified: true` (`code_gen`).
Per the repo's own `add-verified-flag` pre-commit hook, `verified` means
*baselined and reviewed*, and new servers start `false`. So `false` is the default
state, not a defect signal — but every environment adopted here needs its own
reward-profiling pass before its numbers are trusted. See the
`nemo-gym-reward-profiling` skill.

---

## 2. Runnability tiers

Derived by scanning each server's `requirements.txt`, `configs/*.yaml` and
`app.py` for heavy dependencies (torch, Docker, browser drivers, Ray), API-key and
base-URL references, and judge wiring.

> **This is a triage heuristic, not a verified run matrix.** Several "needs key"
> hits are optional judge endpoints that fall back to the policy model. Confirm
> any single row with `gym env test --resources-server <name>` before planning
> around it.

Every environment listed ships example JSONL in `data/`, so all can be
smoke-tested before committing real data.

### Tier 1 — run today

No API key, no GPU-heavy dependency, rule-based verifier.

```
instruction_following   ifbench            format_verification
structured_outputs      structeval         lc_niah
ruler                   graphwalks         mcqa
gpqa_diamond            hotpotqa_qa        math_with_code
equivalence_rule        string_match       ragtruth
xlam_fc                 calendar           workplace_assistant
reasoning_gym           single_step_tool_use_with_argument_comparison
```

### Tier 2 — needs a judge endpoint

Rubric or LLM-judge scoring. Cost is config plus the per-language reliability
check described in §5.

```
multichallenge   gdpval        iheval          inverse_if
rolemrc          verifif       polymath        math_with_judge
abstention       over_refusal_detection        xstest
genrm_compare    arena_judge   equivalence_llm_judge
text_to_sql      swe_pivot
```

### Tier 3 — heavy or gated

Docker, browser drivers, external services, or large checkpoints. Selective
adoption only.

```
wmt_translation *   longmt_eval *   swebench      swerl_gen
terminus_judge      toolsandbox     math_formal_lean
browsecomp_advanced_harness         litmus_agent
finance_agent_v2    vlm_eval_kit    mrcr
```

`*` — worth the setup cost for this programme; see §3.

---

## 3. Translation

Two generic (not benchmark-locked) verifiers, both relevant because translation
data is already available.

| Environment | Scores | Needs a reference? |
|---|---|---|
| `wmt_translation` | chrF, spBLEU (FLORES-200 tokenizer), xCOMET-XXL, language consistency (GlotLID) | yes |
| `longmt_eval` | reference-free COMETKiwi via the SEGALE pipeline, document-level | **no** |

Three things to get right:

**Do not train on chrF or spBLEU.** Fine as eval metrics — and the
`wmt_translation` README already warns that spBLEU is not comparable to
previously reported BLEU — but as an RL reward, n-gram overlap rewards hedging
and source-copying. Reward on COMET/COMETKiwi; report chrF.

**Language consistency is an anti-hacking guard, already built.**
`wmt_translation` emits a `language_consistency` key backed by GlotLID. That is
the same job `multilingual_if.lid` does with fastText in the IFDecorator repo, so
there are two independent language-ID implementations available. Cross-check them
on the target language set; where they disagree, that pair is not a safe reward
target.

**Reference-free scoring widens the usable data.** Because `longmt_eval` needs no
reference, monolingual corpora become potential translation training signal, not
just parallel data — which matters most in the lower-resource languages, where
parallel corpora run out first.

---

## 4. Capability → environment map

State legend: **ready** works now · **judge** needs a judge endpoint and a
per-language reliability check · **heavy** Docker/GPU/external · **build** does
not exist yet.

### Instruction following

| Ability | Environment | Signal | State |
|---|---|---|---|
| Hard verifiable constraints | `instruction_following`, `ifbench` | rule checkers; `binary` or `fraction` grading | ready |
| Soft / stylistic constraints | `verifif` | ~50 rule validators + ~27 LLM-judge validators | judge |
| Structured-output conformance | `structeval`, `structured_outputs` | parse + key-path validation | ready |
| Instruction hierarchy (system > user > tool) | `iheval` | aligned / conflict / reference settings | judge |
| Counter-intuitive constraints | `inverse_if` | per-task LLM judge | judge |
| Role adherence under a knowledge boundary | `rolemrc` | role-play MRC judge | judge |
| **Multilingual constraint verification** | `multilingual_if` *(IFDecorator repo)* | patched IFEval-G, 54 ids | ready |

### Multi-turn conversation

| Ability | Environment | Signal | State |
|---|---|---|---|
| Memory, retention, coherence, version editing | `multichallenge` | rubric + LLM judge, configurable aggregation | judge |
| Needle-in-haystack recall | `lc_niah`, `ruler` | rule | ready |
| Multi-round coreference over own outputs | `mrcr` | reproduce the Nth occurrence exactly | heavy |
| Multi-hop reference chains | `graphwalks` | rule | ready |
| User simulation + session state | `conversational_tool_use_simulation` | user/tool/agent failure labels; `/next_user_message` supports deterministic replay | judge |
| Turn-local training on a frozen prefix | `swe_pivot` | PivotRL: local single-step rollouts, ≥8 samples, mixed-reward band | judge |
| Slop, spiral, storytelling arc | — | mechanical (self-BLEU, repetition, TTR) + rubric | **build** |
| Adversarial prefix mining | — | attacker league, beam + bisection, fairness gate | **build** |

### Multilingual

| Ability | Environment | Signal | State |
|---|---|---|---|
| Sentence-level translation | `wmt_translation` | chrF, spBLEU, xCOMET-XXL, language consistency | heavy |
| Document-level translation, no reference | `longmt_eval` | COMETKiwi (SEGALE) | heavy |
| Multilingual mathematical reasoning | `polymath` | subclasses `math_with_judge`; per-language difficulty-weighted metrics | judge |
| Response-language adherence | `multilingual_if`, `wmt_translation` | fastText LID · GlotLID | ready |

### Safety, calibration, robustness

| Ability | Environment | Signal | State |
|---|---|---|---|
| Abstain rather than hallucinate | `abstention` | three-tier: correct 1.0 / abstain 0.5 / wrong 0.0 | judge |
| Over-refusal | `over_refusal_detection`, `xstest` | judge | judge |
| Groundedness against retrieved context | `ragtruth` | rule | ready |
| Indirect prompt injection | `indirect_prompt_injection` | rule + key | judge |
| Jailbreak resistance | `jailbreak_detection` | judge | judge |
| Reward-hacking tripwires | IFDecorator `tripwires/` | trap instructions, macro hack rate per checkpoint | ready |

### Reward modelling

| Ability | Environment | Signal | State |
|---|---|---|---|
| Pairwise preference / ELO | `gdpval`, `arena_judge` | weighted judge panel; `{0, 0.5, 1}` → ELO | judge |
| Generative reward model comparison | `genrm_compare` | judge | judge |
| Semantic equivalence | `equivalence_llm_judge`, `equivalence_rule` | judge / rule pair — useful as each other's control | ready |

### Reasoning substrate (largely language-neutral)

| Ability | Environment | State |
|---|---|---|
| Math with executable checking | `math_with_code`, `math_with_autograder` | ready |
| Knowledge QA, multi-hop | `hotpotqa_qa`, `mcqa`, `gpqa_diamond` | ready |
| Procedurally generated reasoning | `reasoning_gym` | ready |
| Tool / function calling | `xlam_fc`, `single_step_tool_use_with_argument_comparison` | ready |

---

## 5. Two observations worth carrying forward

**`multilingual_if` is the only EU-language-aware constraint verifier in the
stack**, apart from the two MT servers. Everything else in the
instruction-following family is language-agnostic by accident rather than by
design — which is exactly the silently-wrong-boolean problem its README
documents (`[a-zA-Z]` matching zero characters in Cyrillic and Greek; langdetect
returning `True` for emoji-only text). Under RLVR that is free reward for
constraints the model never satisfied.

**Judge reliability must be measured per language before any rubric-only reward
is trusted.** Judges degrade outside high-resource languages, and they degrade
silently. The measurement is cheap and gates everything downstream: it decides
which languages can carry rubric reward at all versus staying verifiable-only.
This is step 1 of the build order in the IFDecorator design document.

---

## 6. Gaps

Four, in the order they block work. Everything else above already exists.

1. **Per-language judge reliability table** — cheap, no training, gates the rest.
2. **Mechanical degeneration verifiers** — slop and spiral are distributional, not
   rubric-shaped. Needs lemmatisation for morphologically rich languages.
3. **Adversarial prefix mining loop** — runs offline, emits pivot rows into
   existing infrastructure.
4. **Resumable task state** — the fields that let mining resume for a future
   stronger model. Bookkeeping, but it must be written from the first row.

See `docs/MULTITURN_SYNTHESIS.md` in the IFDecorator repository for the design.
