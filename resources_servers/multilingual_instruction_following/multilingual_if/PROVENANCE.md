# Provenance

`multilingual_if/` is a vendored copy, kept byte-identical to the canonical source:

    IFDecorator (fork) : multilingual_if/

It is vendored rather than imported because the three consumers of this code
(NeMo Gym for RL verification, the IFDecorator flywheel for synthesis, and an
external synthetic-data-generation library) must not depend on one another.

Vendored from IFDecorator branch `claude/multilingual-if-nemo-gym-l0xcf7`.

To re-sync:

    cp <ifdecorator>/multilingual_if/{__init__,checks,eligibility,textops,lid,setup_lid}.py \
       <ifdecorator>/multilingual_if/profile.yaml \
       resources_servers/multilingual_instruction_following/multilingual_if/

`profile.yaml` is the source of truth for which constraints are eligible in which
language, and for the measurements behind every correction. Do not edit the copy
here — edit the canonical one and re-sync, or the synthesis and verification sides
will drift, which is precisely what the shared profile exists to prevent.

## Upstream checkers

The underlying constraint checkers come from `verifiable-instructions`
(https://github.com/abukharin-nv/verifiable-instructions), which is
`open_instruct/IFEvalG` - the same 54-id registry the sibling
`instruction_following` server uses. They are patched at runtime, not forked:
three helpers in `instructions_util` are swapped and six classes are overridden.
