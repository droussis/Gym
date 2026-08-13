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
"""Server-level tests.

The constraint-level corrections are covered by multilingual_if's own suite; these
exercise the parts this server adds: language routing, the eligibility gate, and
the legacy-metadata migration.
"""

import asyncio
from unittest.mock import MagicMock

import pytest

from nemo_gym.base_resources_server import NeMoGymResponse
from nemo_gym.server_utils import ServerClient
from resources_servers.multilingual_instruction_following.app import (
    MultilingualInstructionFollowingResourcesServer,
    MultilingualInstructionFollowingResourcesServerConfig,
    MultilingualInstructionFollowingVerifyRequest,
)


GREEK = "Ο καιρός ήταν ασυνήθιστα ζεστός αυτή την εβδομάδα, γι' αυτό πολλοί αποφάσισαν να φάνε έξω."
RUSSIAN = "погода на этой неделе была необычно тёплой, поэтому многие решили поесть на улице."
GERMAN = "Das Wetter war diese Woche ungewöhnlich warm, deshalb haben viele Leute draußen gegessen."


class TestApp:
    def _create_server(self, **overrides):
        config = MultilingualInstructionFollowingResourcesServerConfig(
            host="0.0.0.0", port=8080, entrypoint="", name="", **overrides
        )
        return MultilingualInstructionFollowingResourcesServer(
            config=config, server_client=MagicMock(spec=ServerClient)
        )

    def _request(self, instruction_ids, kwargs, response_content, language=None, grading_mode="binary", request_id=1):
        response = NeMoGymResponse(
            id=f"resp_test_{request_id}",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[
                {
                    "id": f"msg_test_{request_id}",
                    "content": [{"annotations": [], "text": response_content, "type": "output_text"}],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        )
        metadata = {
            "instruction_id_list": instruction_ids,
            "kwargs": kwargs,
            "prompt": "p",
            "grading_mode": grading_mode,
        }
        if language is not None:
            metadata["language"] = language
        return MultilingualInstructionFollowingVerifyRequest(
            id=request_id, verifier_metadata=metadata, response=response
        )

    def _verify(self, server, request):
        return asyncio.get_event_loop().run_until_complete(server.verify(request))

    # --- language routing ---------------------------------------------------

    def test_greek_word_count_uses_greek_segmentation(self):
        """A 3-question Greek paragraph is 3 sentences, not 1."""
        server = self._create_server()
        request = self._request(
            ["length_constraints:number_sentences"],
            [{"relation": "at least", "num_sentences": 3}],
            "Τι κάνεις; Είμαι καλά; Εσύ;",
            language="el",
        )
        assert self._verify(server, request).reward == 1.0

    def test_all_lowercase_is_satisfiable_in_russian(self):
        """Upstream conjoins langdetect == 'en', making this unsatisfiable."""
        server = self._create_server()
        request = self._request(["change_case:english_lowercase"], [{}], RUSSIAN, language="ru")
        assert self._verify(server, request).reward == 1.0

    def test_language_is_echoed_in_the_response(self):
        server = self._create_server()
        result = self._verify(server, self._request(["punctuation:no_comma"], [{}], "abc", language="el"))
        assert result.language == "el"

    def test_missing_language_falls_back_to_config_default(self):
        server = self._create_server(default_language="de")
        result = self._verify(server, self._request(["punctuation:no_comma"], [{}], "abc"))
        assert result.language == "de"

    # --- eligibility gate ---------------------------------------------------

    def test_ineligible_instruction_raises_under_strict_eligibility(self):
        """An ineligible constraint means synthesis was not gated - fail loudly."""
        server = self._create_server(strict_eligibility=True)
        request = self._request(["detectable_format:constrained_response"], [{}], "My answer is yes.", language="de")
        with pytest.raises(ValueError, match="not eligible"):
            self._verify(server, request)

    def test_ineligible_instruction_scores_zero_when_not_strict(self):
        server = self._create_server(strict_eligibility=False)
        request = self._request(["detectable_format:constrained_response"], [{}], "My answer is yes.", language="de")
        result = self._verify(server, request)
        assert result.reward == 0.0
        assert result.ineligible_instructions == ["detectable_format:constrained_response"]
        assert result.follow_instruction_list == [False]

    def test_eligible_instructions_report_no_ineligibility(self):
        server = self._create_server()
        result = self._verify(server, self._request(["punctuation:no_comma"], [{}], "abc", language="ru"))
        assert result.ineligible_instructions == []

    # --- grading modes ------------------------------------------------------

    def test_fraction_grading_mode(self):
        server = self._create_server()
        request = self._request(
            ["change_case:english_lowercase", "punctuation:no_comma"],
            [{}, {}],
            RUSSIAN,  # lowercase yes, but contains a comma
            language="ru",
            grading_mode="fraction",
        )
        result = self._verify(server, request)
        assert result.reward == 0.5
        assert result.follow_instruction_list == [True, False]

    def test_invalid_grading_mode_raises(self):
        server = self._create_server()
        request = self._request(["punctuation:no_comma"], [{}], "abc", language="ru", grading_mode="sideways")
        with pytest.raises(ValueError, match="Invalid grading_mode"):
            self._verify(server, request)

    # --- request shape ------------------------------------------------------

    def test_legacy_top_level_metadata_is_migrated(self):
        """Rows that keep verifier fields at the top level must still verify."""
        response = NeMoGymResponse(
            id="resp_legacy",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[
                {
                    "id": "msg_legacy",
                    "content": [{"annotations": [], "text": GERMAN, "type": "output_text"}],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        )
        request = MultilingualInstructionFollowingVerifyRequest(
            id=2,
            instruction_id_list=["punctuation:no_comma"],
            kwargs=[{}],
            prompt="p",
            language="de",
            response=response,
        )
        assert request.verifier_metadata["language"] == "de"
        assert request.verifier_metadata["instruction_id_list"] == ["punctuation:no_comma"]

    def test_missing_required_metadata_is_rejected(self):
        response = NeMoGymResponse(
            id="resp_bad",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        )
        with pytest.raises(Exception, match="missing required fields"):
            MultilingualInstructionFollowingVerifyRequest(id=3, verifier_metadata={"prompt": "p"}, response=response)

    def test_empty_response_scores_zero(self):
        server = self._create_server()
        result = self._verify(server, self._request(["punctuation:no_comma"], [{}], "", language="el"))
        assert result.reward == 0.0
