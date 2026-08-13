# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Multilingual instruction-following verification for Latin/Cyrillic/Greek.

The sibling `instruction_following` server runs the IFEval-G checkers unmodified.
Those checkers encode English assumptions that fail silently on other languages -
returning the wrong boolean rather than raising - which under RLVR is either a
constant-zero reward on an unsatisfiable constraint or free reward on one the model
never satisfied. This server applies the corrections and gates each constraint on
whether it is meaningful in the row's language.

See multilingual_if/README.md for the measurements behind every correction.
"""

import asyncio
from typing import Any, Dict, List

# Pre-import packages that nltk pulls in during its init so they are already in
# sys.modules before nltk's inisec.py finder is installed. nltk>=3.9 blocks any
# import originating from nltk if the module path falls inside the process CWD -
# which happens in CI where the server venv lives inside the repo root.
import defusedxml.ElementTree  # noqa: F401
import regex  # noqa: F401
from fastapi import FastAPI
from pydantic import model_validator

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


try:
    from .multilingual_if import checks, eligibility
    from .multilingual_if.setup_lid import ensure_lid_model
except ImportError:  # pragma: no cover - direct execution
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from multilingual_if import checks, eligibility
    from multilingual_if.setup_lid import ensure_lid_model


class MultilingualInstructionFollowingResourcesServerConfig(BaseResourcesServerConfig):
    # Rows without an explicit language fall back to this. Left as "en" so a
    # monolingual English dataset behaves exactly like the sibling server.
    default_language: str = "en"
    # Raise on a constraint that is ineligible for the row's language instead of
    # scoring it 0. An ineligible constraint means synthesis was not gated, and a
    # silent 0 would look like a model failure rather than a data bug.
    strict_eligibility: bool = True
    num_processes: int = 32


class MultilingualInstructionFollowingRunRequest(BaseRunRequest):
    id: int
    verifier_metadata: Dict[str, Any] = {}

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_metadata(cls, data: Any) -> Any:
        """Accept rows that keep verifier fields at the top level.

        Mirrors the sibling server so a dataset can move between the two without
        re-preprocessing. `language` is included so monolingual rows upgrade in
        place. Explicit verifier_metadata values take precedence.
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        metadata = dict(data.get("verifier_metadata") or {})
        for field in ("instruction_id_list", "prompt", "kwargs", "grading_mode", "language"):
            if field not in metadata and field in data:
                metadata[field] = data[field]
        data["verifier_metadata"] = metadata
        return data

    @model_validator(mode="after")
    def _validate_verifier_metadata(self) -> "MultilingualInstructionFollowingRunRequest":
        missing = [f for f in ("instruction_id_list", "prompt", "kwargs") if f not in self.verifier_metadata]
        if missing:
            raise ValueError(f"verifier_metadata is missing required fields: {missing}")
        return self


class MultilingualInstructionFollowingVerifyRequest(MultilingualInstructionFollowingRunRequest, BaseVerifyRequest):
    pass


class MultilingualInstructionFollowingVerifyResponse(BaseVerifyResponse):
    follow_all_instructions: bool
    follow_instruction_list: List[bool]
    language: str
    ineligible_instructions: List[str]
    verifier_metadata: Dict[str, Any]


class MultilingualInstructionFollowingResourcesServer(SimpleResourcesServer):
    config: MultilingualInstructionFollowingResourcesServerConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Resolve the fastText model once at startup rather than on the first
        # request, so a missing model is a startup failure and not a mid-run one.
        ensure_lid_model()
        self._semaphore = asyncio.Semaphore(value=self.config.num_processes)

    def setup_webserver(self) -> FastAPI:
        return super().setup_webserver()

    def _verify_sync(
        self,
        instruction_id_list: List[str],
        kwargs_list: List[Any],
        response_text: str,
        language: str,
        grading_mode: str,
    ) -> tuple[List[bool], List[str]]:
        ineligible = [i for i in instruction_id_list if not eligibility.eligible(i, language)]
        if ineligible and self.config.strict_eligibility:
            raise ValueError(
                f"instructions {ineligible} are not eligible for language {language!r}. "
                f"Gate synthesis on multilingual_if.eligible_ids(lang), or set "
                f"strict_eligibility=false to score them as failures instead."
            )

        follow = [
            False if iid in ineligible else checks.verify_one(iid, kw, response_text, lang=language)
            for iid, kw in zip(instruction_id_list, kwargs_list or [{}] * len(instruction_id_list))
        ]
        return follow, ineligible

    async def verify(
        self, body: MultilingualInstructionFollowingVerifyRequest
    ) -> MultilingualInstructionFollowingVerifyResponse:
        final_response_text = ""
        if body.response.output:
            last_output = body.response.output[-1]
            if hasattr(last_output, "content") and last_output.content:
                final_response_text = last_output.content[0].text

        vm = body.verifier_metadata
        language = vm.get("language") or self.config.default_language
        grading_mode = vm.get("grading_mode", "binary")

        loop = asyncio.get_event_loop()
        async with self._semaphore:
            follow, ineligible = await loop.run_in_executor(
                None,
                self._verify_sync,
                vm["instruction_id_list"],
                vm["kwargs"],
                final_response_text,
                language,
                grading_mode,
            )

        if grading_mode == "binary":
            reward = float(all(follow))
        elif grading_mode == "fraction":
            reward = float(sum(follow) / len(follow)) if follow else 0.0
        else:
            raise ValueError(f"Invalid grading_mode: {grading_mode}")

        return MultilingualInstructionFollowingVerifyResponse(
            **body.model_dump(),
            reward=reward,
            follow_all_instructions=all(follow),
            follow_instruction_list=follow,
            language=language,
            ineligible_instructions=ineligible,
        )


if __name__ == "__main__":
    MultilingualInstructionFollowingResourcesServer.run_webserver()
