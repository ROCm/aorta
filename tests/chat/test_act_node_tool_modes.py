"""The two tool-calling protocols, and the guards around both.

Findings from running gpt-oss-20b against a real gateway, each of which cost a
query and some tokens to discover:

* It never emits a parseable ``ACTION:`` line -- 0 of 8 rounds -- so the text
  protocol burned 11 billed calls and answered nothing. Hence ``llm_tool_mode``.
* Offered tools on the final synthesis call, it keeps calling them and returns
  no prose, so a loop that gathered plenty still answered nothing.
* It repeats an identical tool call when a result disappoints, spending rounds
  that cannot teach it anything.
* The gateway leaked harmony markers into a tool name
  (``search_code<|channel|>commentary``), and the unguarded registry lookup
  turned that into a KeyError that aborted the whole graph run.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from aorta.chat.graph import nodes
from aorta.chat.graph.nodes import (
    _MAX_ESCALATED_ROUNDS,
    _MAX_UNPRODUCTIVE_ROUNDS,
    _NO_ANSWER_MSG,
    TOOL_REGISTRY,
    _execute_tool,
    _normalise_tool_name,
    act_node,
)


def _state(query: str = "find all mitigations"):
    """Default query is search-shaped, which is what forces the tool path."""
    return {
        "messages": [HumanMessage(content=query)],
        "retrieved_context": "### src/x.py\n```\nx = 1\n```",
        "route": "action",
        "plan": None,
        "command_output": None,
        "critic_feedback": None,
        "iteration": 0,
    }


def _tool_call(name: str, args: dict, call_id: str = "c1"):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _fake_llm(round_responses: list, final_text: str = "Final answer."):
    """A model whose bound form yields *round_responses*, unbound the final text.

    Mirrors the real split: the loop runs on ``bind_tools(...)``, and the
    synthesis call runs on the plain model so no tools are on offer.
    """
    plain = MagicMock()
    plain.ainvoke = AsyncMock(return_value=AIMessage(content=final_text))
    bound = MagicMock()
    bound.ainvoke = AsyncMock(side_effect=round_responses)
    plain.bind_tools = MagicMock(return_value=bound)
    return plain, bound


@pytest.fixture()
def native_mode(monkeypatch):
    from aorta.chat.graph import nodes

    monkeypatch.setattr(nodes.settings, "llm_tool_mode", "native")
    monkeypatch.setattr(nodes.settings, "max_act_rounds", 5)
    monkeypatch.setattr(nodes.settings, "max_act_rounds_search", 8)


@pytest.fixture()
def text_mode(monkeypatch):
    from aorta.chat.graph import nodes

    monkeypatch.setattr(nodes.settings, "llm_tool_mode", "text")
    monkeypatch.setattr(nodes.settings, "max_act_rounds", 5)
    monkeypatch.setattr(nodes.settings, "max_act_rounds_search", 8)


class TestSuiteIsIndependentOfLocalConfig:
    def test_the_default_mode_under_test_is_text(self):
        """Pins the conftest guard.

        Without it, a developer profile or exported
        ``AORTA_CHAT_LLM_TOOL_MODE=native`` -- the value a reasoning model
        requires -- silently sent four TestActNode tests down the native path
        and broke them. Deleting the guard should fail here rather than
        somewhere unrelated.
        """
        from aorta.chat.graph import nodes

        assert nodes.settings.llm_tool_mode == "text"


class TestTheGiveUpMessageIsForTheUser:
    """It used to be a developer diagnostic printed in the answer slot.

    Four sentences naming an environment variable, an internal text protocol, a
    provider API and a class of model the user never chose -- phrased as a
    condition they cannot evaluate. The reporter's note was "the chatbot should
    not talk about model". The specifics are still logged, and the tool
    protocol is named on the startup ``LLM backend`` line; the answer slot gets
    one plain sentence and a command to run.
    """

    @pytest.mark.parametrize(
        "leak",
        [
            "AORTA_CHAT",
            "ACTION:",
            "reasoning model",
            "function-calling",
            "native",
            "protocol",
            "tool",
        ],
    )
    def test_it_names_no_internals(self, leak):
        assert leak.lower() not in _NO_ANSWER_MSG.lower()

    def test_it_leaves_the_user_able_to_reach_the_fix(self):
        """Shorter is not the goal -- reachable is. Hence the command."""
        assert "aorta chat doctor" in _NO_ANSWER_MSG

    def test_it_stays_short_enough_to_read_as_an_answer(self):
        assert len(_NO_ANSWER_MSG) < 200

    @pytest.mark.asyncio
    async def test_the_diagnostic_moved_to_the_log_rather_than_vanishing(
        self, text_mode, caplog
    ):
        fake = MagicMock()
        fake.ainvoke = AsyncMock(return_value=AIMessage(content=""))
        with (
            caplog.at_level("WARNING"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
        ):
            await act_node(_state())
        assert "AORTA_CHAT_LLM_TOOL_MODE" in caplog.text


class TestTheRepromptMatchesTheProtocol:
    """The nudge asked for an ``ACTION:`` line in both loops.

    Harmless while only a deliberate setting reached the native path; wrong once
    auto-escalation puts users there, because the function-calling path does not
    parse that syntax and asking for it teaches the model to emit it.
    """

    @pytest.mark.asyncio
    async def test_the_native_loop_never_asks_for_an_action_line(self, native_mode):
        plain, bound = _fake_llm([AIMessage(content="")] * 8, final_text="")
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        sent = [
            message.content
            for call in bound.ainvoke.call_args_list
            for message in call[0][0]
        ]
        assert not any("ACTION:" in text for text in sent if isinstance(text, str))

    @pytest.mark.asyncio
    async def test_the_text_loop_still_does(self, text_mode):
        fake = MagicMock()
        fake.ainvoke = AsyncMock(return_value=AIMessage(content=""))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            await act_node(_state())
        sent = [
            message.content
            for call in fake.ainvoke.call_args_list
            for message in call[0][0]
        ]
        assert any("ACTION:" in text for text in sent if isinstance(text, str))


class TestModeDispatch:
    @pytest.mark.asyncio
    async def test_native_binds_tools(self, native_mode):
        plain, _bound = _fake_llm([AIMessage(content="Answered.")])
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        plain.bind_tools.assert_called_once()

    @pytest.mark.asyncio
    async def test_text_does_not_bind_tools(self, text_mode):
        fake = MagicMock()
        fake.ainvoke = AsyncMock(return_value=AIMessage(content="Answered."))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            await act_node(_state())
        fake.bind_tools.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_unknown_mode_is_rejected_loudly(self, monkeypatch):
        from aorta.chat.graph import nodes

        monkeypatch.setattr(nodes.settings, "llm_tool_mode", "function_calling")
        with pytest.raises(ValueError, match="unknown llm_tool_mode"):
            await act_node(_state())

    @pytest.mark.asyncio
    async def test_the_mode_name_is_case_and_space_tolerant(self, monkeypatch):
        from aorta.chat.graph import nodes

        monkeypatch.setattr(nodes.settings, "llm_tool_mode", "  NATIVE ")
        monkeypatch.setattr(nodes.settings, "max_act_rounds", 5)
        monkeypatch.setattr(nodes.settings, "max_act_rounds_search", 8)
        plain, _bound = _fake_llm([AIMessage(content="Answered.")])
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        assert result["messages"][0].content == "Answered."


class TestToolNameNormalisation:
    def test_harmony_markers_are_stripped(self):
        assert _normalise_tool_name("search_code<|channel|>commentary") == "search_code"

    def test_a_plain_name_is_untouched(self):
        assert _normalise_tool_name("search_code") == "search_code"

    def test_surrounding_whitespace_goes(self):
        assert _normalise_tool_name("  read_file  ") == "read_file"

    def test_a_mangled_name_still_reaches_its_tool(self):
        """The KeyError crash: the name was real, the marker made it unknown."""
        assert _normalise_tool_name("list_files<|channel|>x") in TOOL_REGISTRY


class TestExecuteToolNeverRaises:
    """Awaited rather than called, so a tool cannot stall the event loop.

    ``grep_code`` walks the tree, ``search_code`` embeds a query and
    ``run_terminal_command`` runs a subprocess up to its timeout, all from a
    coroutine a Chainlit request handler is awaiting. ``BaseTool.ainvoke`` hands
    a tool with no coroutine of its own to ``run_in_executor``, so a synchronous
    tool still runs off the loop and needs no wrapper here (issue #444).
    """

    async def test_an_unknown_tool_returns_a_readable_error(self):
        result = await _execute_tool("no_such_tool", {})
        assert "no tool named" in result

    async def test_the_error_lists_what_is_available(self):
        """So the model can correct itself on the next round."""
        result = await _execute_tool("no_such_tool", {})
        for name in TOOL_REGISTRY:
            assert name in result

    async def test_a_mangled_name_is_executed_rather_than_rejected(self):
        stub = MagicMock(ainvoke=AsyncMock(return_value="ok"))
        with patch.dict(TOOL_REGISTRY, {"list_files": stub}):
            assert await _execute_tool("list_files<|channel|>commentary", {}) == "ok"

    async def test_a_tool_that_raises_is_reported_not_propagated(self):
        boom = MagicMock()
        boom.ainvoke = AsyncMock(side_effect=RuntimeError("disk on fire"))
        with patch.dict(TOOL_REGISTRY, {"list_files": boom}):
            assert "disk on fire" in await _execute_tool("list_files", {})

    async def test_a_real_registry_tool_still_runs_through_ainvoke(self):
        """Against the real ``BaseTool``, not a stub, so the shim is exercised."""
        result = await _execute_tool("list_files", {"path": "."})
        assert result and "no tool named" not in result

    async def test_a_synchronous_tool_runs_off_the_event_loop(self):
        """The claim that awaiting is enough for a tool with no coroutine.

        A stub ``AsyncMock`` would prove nothing -- it runs on the loop. This
        uses a real ``@tool``, so ``BaseTool``'s ``run_in_executor`` fallback is
        what is being tested, and thread identity is what shows it worked.
        """
        from langchain_core.tools import tool

        ran_on: list[int] = []

        @tool
        def record_thread(path: str = ".") -> str:
            """Record which thread this ran on."""
            ran_on.append(threading.get_ident())
            return "ok"

        with patch.dict(TOOL_REGISTRY, {"list_files": record_thread}):
            assert await _execute_tool("list_files", {"path": "."}) == "ok"

        assert ran_on, "the tool never ran"
        assert threading.get_ident() not in ran_on


class TestNativeLoop:
    @pytest.mark.asyncio
    async def test_a_tool_call_is_executed_and_fed_back(self, native_mode):
        plain, bound = _fake_llm(
            [
                AIMessage(content="", tool_calls=[_tool_call("list_files", {"path": "."})]),
                AIMessage(content="There are three files."),
            ]
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py\nb.py") as ex,
        ):
            result = await act_node(_state())
        ex.assert_called_once_with("list_files", {"path": "."})
        assert result["messages"][0].content == "There are three files."
        sent = bound.ainvoke.call_args_list[-1][0][0]
        assert any(isinstance(m, ToolMessage) for m in sent)

    @pytest.mark.asyncio
    async def test_an_identical_repeated_call_is_not_run_twice(self, native_mode):
        call = _tool_call("list_files", {"path": "."})
        plain, _bound = _fake_llm(
            [
                AIMessage(content="", tool_calls=[call]),
                AIMessage(content="", tool_calls=[dict(call, id="c2")]),
                AIMessage(content="Done."),
            ]
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py") as ex,
        ):
            await act_node(_state())
        assert ex.call_count == 1

    @pytest.mark.asyncio
    async def test_differing_arguments_are_not_treated_as_a_repeat(self, native_mode):
        plain, _bound = _fake_llm(
            [
                AIMessage(content="", tool_calls=[_tool_call("search_code", {"k": 10})]),
                AIMessage(content="", tool_calls=[_tool_call("search_code", {"k": 20}, "c2")]),
                AIMessage(content="Done."),
            ]
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="hits") as ex,
        ):
            await act_node(_state())
        assert ex.call_count == 2

    @pytest.mark.asyncio
    async def test_the_final_call_offers_no_tools(self, native_mode):
        """The bug: bound to tools, the model kept calling them and said nothing."""
        plain, _bound = _fake_llm(
            [AIMessage(content="", tool_calls=[_tool_call("list_files", {})])] * 8,
            final_text="Synthesised answer.",
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="x"),
        ):
            result = await act_node(_state())
        plain.ainvoke.assert_awaited_once()
        assert result["messages"][0].content == "Synthesised answer."

    @pytest.mark.asyncio
    async def test_the_final_instruction_is_a_user_turn(self, native_mode):
        """As a SystemMessage it had no effect on Anthropic.

        LiteLLM hoists system messages into Anthropic's `system` parameter, so
        appending one never made it the last thing the model saw: the
        conversation still ended on tool results and the model kept working. One
        run's entire answer was "Installed. Now let me build the HIP binary."
        """
        from aorta.chat.graph.nodes import _FINAL_ANSWER_MSG

        plain, _bound = _fake_llm(
            [AIMessage(content="", tool_calls=[_tool_call("list_files", {})])] * 8,
            final_text="Complete answer.",
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="x"),
        ):
            await act_node(_state())

        sent = plain.ainvoke.call_args[0][0]
        assert sent[-1].content == _FINAL_ANSWER_MSG
        assert isinstance(sent[-1], HumanMessage)

    @pytest.mark.asyncio
    async def test_budget_exhaustion_is_logged(self, native_mode, caplog):
        """A truncated-looking answer should be explainable from the logs."""
        plain, _bound = _fake_llm(
            [AIMessage(content="", tool_calls=[_tool_call("list_files", {})])] * 8,
            final_text="Complete answer.",
        )
        with (
            caplog.at_level("WARNING"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="x"),
        ):
            await act_node(_state())
        assert "budget" in caplog.text
        assert "MAX_ACT_ROUNDS" in caplog.text

    @pytest.mark.asyncio
    async def test_an_empty_final_answer_becomes_guidance(self, native_mode):
        plain, _bound = _fake_llm(
            [AIMessage(content="", tool_calls=[_tool_call("list_files", {})])] * 8,
            final_text="",
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="x"),
        ):
            result = await act_node(_state())
        assert result["messages"][0].content == _NO_ANSWER_MSG


def _dead_end_reply(
    output_tokens: int = 105,
    reasoning: str | None = None,
    finish_reason: str = "stop",
):
    """The signature docs/chat/providers.md calls distinctive.

    Empty ``content``, a non-zero output-token count and ``finish_reason:
    stop``: the model spent tokens, finished normally and returned no text, so
    the text went somewhere this protocol cannot read. Taken from the
    reporter's transcript -- "round 1 produced no text despite 105 output
    tokens".
    """
    return AIMessage(
        content="",
        additional_kwargs={"reasoning": reasoning} if reasoning else {},
        response_metadata={"finish_reason": finish_reason} if finish_reason else {},
        usage_metadata={
            "input_tokens": 900,
            "output_tokens": output_tokens,
            "total_tokens": 900 + output_tokens,
        },
    )


def _escalating_llm(native_reply: str = "Answered natively."):
    """A model that dead-ends on the text protocol and answers on the native one.

    Which is the whole claim under test, and the one the docs measured: the same
    query drove 8 real tool calls and a complete answer in ``native`` after 0
    parseable actions in 8 rounds of ``text``.
    """
    plain = MagicMock()
    plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
    bound = MagicMock()
    bound.ainvoke = AsyncMock(return_value=AIMessage(content=native_reply))
    plain.bind_tools = MagicMock(return_value=bound)
    return plain, bound


@pytest.fixture()
def tool_mode_not_chosen(monkeypatch):
    """Nobody set ``llm_tool_mode``, so the default is in force.

    The suite exports ``AORTA_CHAT_LLM_TOOL_MODE=text`` in ``conftest`` to keep
    itself independent of the developer's profile, which makes the setting
    explicit for every test -- and an explicit setting is authoritative. Tests
    about the escalation therefore have to say which of the two they mean.
    """
    monkeypatch.setattr(nodes, "_tool_mode_is_explicit", lambda: False)


class TestTheDeadEndSignature:
    """The trigger, and why it has two halves rather than one.

    **The live check behind this was not run.** Review asked for the trigger to
    be sharpened with "and the reasoning channel is populated", which
    needs one fact from outside this repository: whether the reporter's AMD APIM
    gateway populates ``additional_kwargs["reasoning"]``. Establishing that
    needs a query against their endpoint, and there are no credentials for it
    here.

    So the trigger fires on the documented token signature, tightens itself when
    the channel happens to be present, and ``_REQUIRE_REASONING_CHANNEL`` turns
    the channel into a requirement in one line if it is ever shown to be
    dependable. Both paths are tested because only one of them is verified.
    """

    def test_tokens_spent_on_no_text_is_the_signature(self):
        assert nodes._is_reasoning_dead_end(_dead_end_reply())

    def test_a_populated_reasoning_channel_is_too(self):
        """Even with no usage metadata: a gateway may report one and not both."""
        assert nodes._is_reasoning_dead_end(
            AIMessage(content="", additional_kwargs={"reasoning": "let me think"})
        )

    def test_vllms_field_name_is_read_as_well(self):
        """``langchain-openai`` says ``reasoning``; vLLM says ``reasoning_content``."""
        assert nodes._is_reasoning_dead_end(
            AIMessage(content="", additional_kwargs={"reasoning_content": "hmm"})
        )

    def test_an_empty_reply_that_spent_nothing_is_not_the_signature(self):
        """A truncation or a dropped request must not change the protocol."""
        assert not nodes._is_reasoning_dead_end(AIMessage(content=""))
        assert not nodes._is_reasoning_dead_end(_dead_end_reply(output_tokens=0))

    def test_a_malformed_token_count_is_read_as_none(self):
        reply = AIMessage(content="")
        reply.usage_metadata = {"output_tokens": "many"}  # type: ignore[assignment]
        assert not nodes._is_reasoning_dead_end(reply)

    @pytest.mark.parametrize("reason", ["length", "content_filter", "max_tokens"])
    def test_a_stated_cutoff_disqualifies_the_token_signal(self, reason):
        """Tokens spent with no text also describes a truncation or a filter.

        Neither is a protocol problem -- native would run out of tokens too --
        and this is the half of the trigger that would otherwise switch the
        whole process on one of them.
        """
        assert not nodes._is_reasoning_dead_end(
            _dead_end_reply(finish_reason=reason)
        )

    def test_anthropics_field_name_is_read_as_well(self):
        """LiteLLM normalises to ``finish_reason``; langchain-anthropic does not."""
        reply = _dead_end_reply(finish_reason="")
        reply.response_metadata = {"stop_reason": "max_tokens"}
        assert not nodes._is_reasoning_dead_end(reply)

    def test_an_unstated_finish_reason_does_not_disqualify_it(self):
        """The field is optional, so requiring it would silence the escalation.

        Same asymmetry as the reasoning channel: a *stated* cutoff is evidence,
        an absent one is not, and a gateway that omits it is the one this was
        written for.
        """
        assert nodes._is_reasoning_dead_end(_dead_end_reply(finish_reason=""))

    def test_the_reasoning_channel_survives_a_cutoff(self):
        """It is the stronger signal: the answer demonstrably went elsewhere."""
        assert nodes._is_reasoning_dead_end(
            _dead_end_reply(reasoning="analysis...", finish_reason="length")
        )

    def test_requiring_the_channel_is_a_one_line_change(self, monkeypatch):
        """What flipping the flag buys, so the option stays real rather than aspirational."""
        monkeypatch.setattr(nodes, "_REQUIRE_REASONING_CHANNEL", True)
        assert not nodes._is_reasoning_dead_end(_dead_end_reply())
        assert nodes._is_reasoning_dead_end(_dead_end_reply(reasoning="analysis..."))


class TestAnExplicitProtocolIsAuthoritative:
    """``AORTA_CHAT_LLM_TOOL_MODE`` is documented, so a choice must stick.

    A stock local vLLM started without ``--enable-auto-tool-choice`` cannot
    serve the native protocol at all, so escalating there would trade a bad
    answer for a failed request. The escalation exists for the user who never
    made a choice.
    """

    def test_the_built_in_default_is_not_a_choice(self, monkeypatch):
        from aorta.chat import config

        monkeypatch.delenv("AORTA_CHAT_LLM_TOOL_MODE", raising=False)
        config.reset_settings()
        assert nodes._tool_mode_is_explicit() is False

    def test_the_environment_variable_is_a_choice(self, monkeypatch):
        from aorta.chat import config

        monkeypatch.setenv("AORTA_CHAT_LLM_TOOL_MODE", "text")
        config.reset_settings()
        assert nodes._tool_mode_is_explicit() is True

    def test_the_profile_file_is_a_choice(self, chat_profile, monkeypatch):
        from aorta.chat import config

        monkeypatch.delenv("AORTA_CHAT_LLM_TOOL_MODE", raising=False)
        chat_profile.write_text('llm_tool_mode = "text"\n', encoding="utf-8")
        config.reset_settings()
        assert nodes._tool_mode_is_explicit() is True

    def test_an_unreadable_fields_set_is_treated_as_a_choice(self, monkeypatch):
        """The gate has to fail towards *not* overriding.

        ``model_fields_set`` is how a stated preference is told apart from the
        built-in default, so a settings object that cannot answer leaves the
        question open -- and of the two answers, ``False`` is the one that lets
        the escalation move a mode the user may well have chosen. Guessing in
        that direction would break the only promise this gate makes.
        """
        class _StandInSettings:
            """What a test double looks like: no real ``model_fields_set``."""

            llm_tool_mode = "text"
            model_fields_set = MagicMock()

        monkeypatch.setattr(nodes, "settings", _StandInSettings())
        assert nodes._tool_mode_is_explicit() is True

    @pytest.mark.asyncio
    async def test_a_chosen_text_mode_survives_the_dead_end(self, text_mode):
        """The suite's own conftest export is the explicit setting here."""
        plain, _bound = _escalating_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        plain.bind_tools.assert_not_called()
        assert result["messages"][0].content == _NO_ANSWER_MSG


class TestAutoEscalationToNative:
    """Between "we recognised this exact failure" and "we stopped", try the fix.

    The reporter's transcript: 4 billed calls, `act_node` logging the signature
    on both rounds, and no answer. The docs already recorded that the same query
    in ``native`` drove 8 real tool calls and answered completely, so the one
    thing missing was the retry.
    """

    @pytest.mark.asyncio
    async def test_the_query_is_retried_on_the_native_protocol(
        self, text_mode, tool_mode_not_chosen
    ):
        plain, bound = _escalating_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        plain.bind_tools.assert_called_once()
        assert result["messages"][0].content == "Answered natively."

    @pytest.mark.asyncio
    async def test_it_costs_one_extra_call_not_a_second_loop(
        self, text_mode, tool_mode_not_chosen
    ):
        """The bounded budget: 4 wasted calls in the act node, not more.

        Two text rounds are what the query already paid for; the retry adds one.
        """
        plain, bound = _escalating_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        assert plain.ainvoke.await_count == _MAX_UNPRODUCTIVE_ROUNDS
        assert bound.ainvoke.await_count == 1

    @pytest.mark.asyncio
    async def test_a_retry_that_also_dead_ends_stops_after_one_round(
        self, text_mode, tool_mode_not_chosen
    ):
        """A model that says nothing on both protocols has answered the question.

        A second native round could not add information, and the final synthesis
        call is skipped too: asking a model that has said nothing three times to
        summarise is one more billed call for the same result.
        """
        plain, bound = _escalating_llm()
        bound.ainvoke = AsyncMock(return_value=_dead_end_reply())
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        assert bound.ainvoke.await_count == _MAX_ESCALATED_ROUNDS
        # Two text rounds, then one retrieval fallback. No final synthesis.
        assert plain.ainvoke.await_count == _MAX_UNPRODUCTIVE_ROUNDS + 1
        assert result["messages"][0].content == _NO_ANSWER_MSG

    @pytest.mark.asyncio
    async def test_the_worst_case_budget_is_named(self, text_mode, tool_mode_not_chosen):
        """Everything above and below, added up, for the case where nothing works.

        The reporter's failure billed 4 calls -- router, plan, two act rounds --
        and answered nothing. Total act-node spend when every layer fails is two
        text rounds, one native round and one retrieval fallback, so the query
        costs 6 calls rather than 4. Both extra calls buy an attempt at an
        answer; if either succeeds the user gets one where they previously got
        none. Pinned here so a later change to any one layer has to face the sum.
        """
        plain, bound = _escalating_llm()
        bound.ainvoke = AsyncMock(return_value=_dead_end_reply())
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        assert plain.ainvoke.await_count + bound.ainvoke.await_count == 4

    @pytest.mark.asyncio
    async def test_a_plain_empty_reply_does_not_change_the_protocol(
        self, text_mode, tool_mode_not_chosen
    ):
        """Only the documented signature escalates, not any empty answer."""
        plain, _bound = _escalating_llm()
        plain.ainvoke = AsyncMock(return_value=AIMessage(content=""))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        plain.bind_tools.assert_not_called()
        assert result["messages"][0].content == _NO_ANSWER_MSG

    @pytest.mark.asyncio
    async def test_it_is_kept_for_the_process(self, text_mode, tool_mode_not_chosen):
        """Otherwise every query pays the two wasted rounds again to rediscover it."""
        plain, bound = _escalating_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
            plain.ainvoke.reset_mock()
            await act_node(_state())
        # Second query went straight to native: no text rounds at all.
        plain.ainvoke.assert_not_awaited()
        assert bound.ainvoke.await_count == 2

    @pytest.mark.asyncio
    async def test_it_is_announced_once_and_says_who_decides(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        plain, _bound = _escalating_llm()
        with (
            caplog.at_level("WARNING"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
        ):
            await act_node(_state())
            first = caplog.text.count("this process will use native from here")
            await act_node(_state())
        assert first == 1
        assert caplog.text.count("this process will use native from here") == 1
        assert "AORTA_CHAT_LLM_TOOL_MODE" in caplog.text
        # Names the protocol itself rather than sending the reader to the
        # startup banner, which has scrolled away in a long-lived server log
        # and which `aorta chat ui` writes per session, not at startup. Not
        # `aorta chat doctor` either: it reports extras, the backend, the index
        # and the model cache, but nothing about the tool protocol.
        assert "'text' protocol" in caplog.text
        assert "aorta chat doctor" not in caplog.text

    @pytest.mark.asyncio
    async def test_the_announcement_reports_only_what_was_observed(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """It used to assert reasoning came back even when nothing said so.

        ``_REQUIRE_REASONING_CHANNEL`` is False, so the trigger fires on tokens
        alone far more often than on a populated channel -- and a log line that
        claims an unobserved fact is the kind that sends someone hunting for a
        reasoning field their gateway never sent.
        """
        plain, _bound = _escalating_llm()
        with (
            caplog.at_level("WARNING"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
        ):
            await act_node(_state())
        assert "105 output tokens spent on empty content" in caplog.text
        assert "side channel" not in caplog.text

    @pytest.mark.asyncio
    async def test_an_observed_reasoning_channel_is_named(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        plain, _bound = _escalating_llm()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply(reasoning="hmm"))
        with (
            caplog.at_level("WARNING"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
        ):
            await act_node(_state())
        assert "reasoning returned on a side channel" in caplog.text


class TestConcurrentQueriesShareTheSwitch:
    """Two requests already in flight, and who is owed the retry.

    ``aorta chat ui`` serves many browser sessions from one process, so two
    queries can be inside the text loop at once. Making the decision and the
    state transition the same act meant the second one read its own dead end as
    somebody else's business: it saw the switch already thrown, returned False,
    and took the degraded fallback without trying the protocol just chosen for
    it. The decision records nothing now, so the ordering cannot arise.
    """

    def test_a_second_dead_end_still_gets_the_retry(
        self, text_mode, tool_mode_not_chosen
    ):
        """Called directly, because an event loop will not schedule this on demand.

        The interleaving under test is both requests past the gates and then one
        of them committing -- which is not something two concurrent ``act_node``
        runs can be made to reproduce reliably.
        """
        assert nodes._escalate_to_native(_dead_end_reply()) is True
        nodes._commit_escalation("105 output tokens spent on empty content")
        assert nodes._escalate_to_native(_dead_end_reply()) is True

    def test_the_decision_records_nothing_by_itself(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """Deciding to try native is not the same as having moved to it."""
        with caplog.at_level("WARNING"):
            assert nodes._escalate_to_native(_dead_end_reply()) is True
        assert nodes._resolved_tool_mode() == "text"
        assert caplog.text == ""

    def test_an_explicit_protocol_still_comes_first(self, text_mode):
        """Restructuring the gates must not have dropped the one that matters."""
        assert nodes._escalate_to_native(_dead_end_reply()) is False

    def test_a_reply_without_the_signature_still_comes_first(
        self, text_mode, tool_mode_not_chosen
    ):
        assert nodes._escalate_to_native(AIMessage(content="")) is False


class TestAnEndpointThatRefusesNative:
    """The escalation is speculative, so it must not make the query worse.

    A stock local vLLM started without ``--enable-auto-tool-choice`` rejects any
    request carrying ``tools`` -- and its user is exactly who the escalation
    targets, because never setting ``llm_tool_mode`` is what makes them eligible.
    """

    @staticmethod
    def _refusing_llm():
        plain = MagicMock()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
        bound = MagicMock()
        bound.ainvoke = AsyncMock(
            side_effect=RuntimeError(
                "400: 'auto' tool choice requires --enable-auto-tool-choice"
            )
        )
        plain.bind_tools = MagicMock(return_value=bound)
        return plain, bound

    @pytest.mark.asyncio
    async def test_the_refusal_does_not_escape_the_graph(
        self, text_mode, tool_mode_not_chosen
    ):
        """Unhandled it replaced a poor answer with a traceback out of the run."""
        plain, _bound = self._refusing_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        assert result["messages"][0].content == _NO_ANSWER_MSG

    @pytest.mark.asyncio
    async def test_the_switch_is_never_committed(self, text_mode, tool_mode_not_chosen):
        """Thrown up front, it sent every later query into the same refusal."""
        plain, _bound = self._refusing_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        assert nodes._resolved_tool_mode() == "text"

    @pytest.mark.asyncio
    async def test_one_failure_does_not_strand_the_process(
        self, text_mode, tool_mode_not_chosen
    ):
        """A timeout and a permanent refusal raise the same way here.

        The broad catch cannot tell them apart, so writing native off on the
        first failure would let one bad minute keep a long-lived UI server on
        the protocol its model cannot drive.
        """
        plain, bound = self._refusing_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        assert nodes._escalate_to_native(_dead_end_reply()) is True
        assert bound.ainvoke.await_count == 1

    @pytest.mark.asyncio
    async def test_a_repeating_failure_writes_native_off(
        self, text_mode, tool_mode_not_chosen
    ):
        """What tells a refusal from a blip is that it repeats."""
        plain, bound = self._refusing_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            for _ in range(nodes._MAX_NATIVE_FAILURES + 2):
                await act_node(_state())
        assert bound.ainvoke.await_count == nodes._MAX_NATIVE_FAILURES

    @pytest.mark.asyncio
    async def test_the_failure_is_counted_out_loud_not_diagnosed(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """The log says which attempt this was rather than naming a cause.

        Calling it a refusal on the strength of one broad ``except`` would be
        the same overstatement the escalation warning was corrected for.
        """
        plain, _bound = self._refusing_llm()
        with (
            caplog.at_level("WARNING"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
        ):
            await act_node(_state())
        assert f"attempt 1 of {nodes._MAX_NATIVE_FAILURES}" in caplog.text
        assert "a later query may try again" in caplog.text
        assert "--enable-auto-tool-choice" in caplog.text

    @pytest.mark.asyncio
    async def test_a_loop_that_ran_a_tool_keeps_its_trace(
        self, text_mode, tool_mode_not_chosen
    ):
        """The label depends on it, and the sentinel used to drop it.

        One tool call, then two silent rounds: tools *did* run, so the fallback
        must not tell the user it could not use any.
        """
        from aorta.chat.graph.nodes import _DEGRADED_ANSWER_PREFIX

        plain, _bound = self._refusing_llm()
        plain.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(content='ACTION: list_files(path=".")'),
                _dead_end_reply(),
                _dead_end_reply(),
            ]
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
        ):
            result = await act_node(_state())
        assert _DEGRADED_ANSWER_PREFIX not in result["messages"][0].content
        assert result["tool_trace"]


class TestAnEndpointThatAnswersNothingOnNativeEither:
    """The other way the retry fails: it returns, and it says nothing.

    ``_act_native`` hands back a state update on every path out, including the
    two that gave up, so "the call returned" was never evidence the protocol
    works -- and committing on it moved the whole process onto a protocol that
    had answered nothing. Reading the answer back off the result does not work
    either: ``_abandoned_result`` blanks ``command_output`` for the critic's
    sake and the synthesis path substitutes the give-up notice for empty text,
    so the shapes collide. Hence the explicit signal.
    """

    @staticmethod
    def _silent_llm():
        """Dead-ends on text, and is just as silent on the native retry."""
        plain, bound = _escalating_llm()
        bound.ainvoke = AsyncMock(return_value=_dead_end_reply())
        return plain, bound

    @pytest.mark.asyncio
    async def test_the_switch_is_never_committed(self, text_mode, tool_mode_not_chosen):
        plain, _bound = self._silent_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        assert nodes._resolved_tool_mode() == "text"

    @pytest.mark.asyncio
    async def test_the_next_query_still_starts_on_text(
        self, text_mode, tool_mode_not_chosen
    ):
        """The behavioural half: committing here skipped text for every query."""
        plain, _bound = self._silent_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
            plain.ainvoke.reset_mock()
            await act_node(_state())
        # Text rounds ran again, so the protocol did not move under the user.
        assert plain.ainvoke.await_count >= _MAX_UNPRODUCTIVE_ROUNDS

    @pytest.mark.asyncio
    async def test_a_silent_retry_spends_the_same_budget_as_a_failed_one(
        self, text_mode, tool_mode_not_chosen
    ):
        """Otherwise the retry is billed on every query, forever.

        Nothing was learned about the endpoint, so there is no reason to keep
        paying a native round to rediscover it -- which is the same argument
        ``_MAX_UNPRODUCTIVE_ROUNDS`` exists for one level down.
        """
        plain, bound = self._silent_llm()
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            for _ in range(nodes._MAX_NATIVE_FAILURES + 2):
                await act_node(_state())
        assert bound.ainvoke.await_count == nodes._MAX_NATIVE_FAILURES

    @pytest.mark.asyncio
    async def test_it_is_reported_as_an_attempt_and_not_as_a_config_fault(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """The endpoint served the request, so naming a server flag would mislead."""
        plain, _bound = self._silent_llm()
        with (
            caplog.at_level("WARNING"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
        ):
            await act_node(_state())
        assert "no answer and no tool call either" in caplog.text
        assert f"attempt 1 of {nodes._MAX_NATIVE_FAILURES}" in caplog.text
        assert "this process will use native from here" not in caplog.text
        assert "--enable-auto-tool-choice" not in caplog.text

    @pytest.mark.asyncio
    async def test_a_text_loop_that_ran_a_tool_keeps_its_trace(
        self, text_mode, tool_mode_not_chosen
    ):
        """The label is about the query, not about the protocol that gave up last.

        ``TestAnEndpointThatRefusesNative`` pins this for the raising path,
        where the caller passes the text trace to ``_abandoned_result`` itself.
        The silent path builds its result *inside* the native loop, whose own
        trace is empty by construction -- so without the trace being threaded
        down, a query that had already run a tool under ``text`` came back
        labelled "I could not use my tools for this question".
        """
        from aorta.chat.graph.nodes import _DEGRADED_ANSWER_PREFIX

        plain, _bound = self._silent_llm()
        plain.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(content='ACTION: list_files(path=".")'),
                _dead_end_reply(),
                _dead_end_reply(),
            ]
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
        ):
            result = await act_node(_state())
        assert result["tool_trace"]
        assert _DEGRADED_ANSWER_PREFIX not in result["messages"][0].content

    @pytest.mark.asyncio
    async def test_the_give_up_answer_costs_one_fallback_call_not_two(
        self, text_mode, tool_mode_not_chosen
    ):
        """Threading the trace must not become a second `_abandoned_result`.

        The native loop has already built one by the time the caller sees the
        outcome, so rebuilding it with the right trace would bill the retrieval
        fallback twice on the query that has already paid the most.
        """
        plain, _bound = self._silent_llm()
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch(
                "aorta.chat.graph.nodes._fallback_retrieval_answer",
                new=AsyncMock(return_value=""),
            ) as fallback,
        ):
            await act_node(_state())
        assert fallback.await_count == 1

    @pytest.mark.asyncio
    async def test_a_tool_call_commits_even_when_the_synthesis_is_empty(
        self, text_mode, tool_mode_not_chosen
    ):
        """A tool call *is* the protocol working, whatever happened after it.

        The model drove ``tools`` successfully; that the synthesis which
        followed came back empty is a different failure, and refusing to commit
        on it would make every later query pay the text rounds again to
        rediscover a protocol already shown to work.
        """
        plain, bound = self._silent_llm()
        bound.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(
                    content="",
                    tool_calls=[_tool_call("list_files", {"path": "."})],
                ),
                _dead_end_reply(),
            ]
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
        ):
            await act_node(_state())
        assert nodes._resolved_tool_mode() == "native"


class TestTheDegradedRetrievalFallback:
    """The act loop abandoning is survivable, and the reporter proved it.

    The same information need, asked twice a minute apart against one model and
    one index: 4 billed calls and nothing through the ``action`` route, 2 calls
    and a correct answer naming both files through ``question``. The index,
    retrieval and model were all fine -- the routing decision was the sole
    determinant of success -- so the fallback's output is demonstrated rather
    than hoped for.
    """

    @staticmethod
    def _llm(fallback_text: str):
        """Dead-ends every act round, answers the tool-free fallback call."""
        replies = [AIMessage(content=""), AIMessage(content="")]
        replies.append(AIMessage(content=fallback_text))
        fake = MagicMock()
        fake.ainvoke = AsyncMock(side_effect=replies)
        return fake

    @pytest.mark.asyncio
    async def test_it_answers_instead_of_dead_ending(self, text_mode):
        fake = self._llm("The TokenSpeed docs are docs/tokenspeed.md.")
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state())
        assert "docs/tokenspeed.md" in result["messages"][0].content

    @pytest.mark.asyncio
    async def test_the_answer_is_labelled_as_degraded(self, text_mode):
        """Unlabelled, this would be #433's defect in mirror image."""
        from aorta.chat.graph.nodes import _DEGRADED_ANSWER_PREFIX

        fake = self._llm("The TokenSpeed docs are docs/tokenspeed.md.")
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state())
        reply = result["messages"][0].content
        assert reply.startswith(_DEGRADED_ANSWER_PREFIX)
        assert "could not use my tools" in reply

    @pytest.mark.asyncio
    async def test_the_label_names_no_internals_either(self):
        """Same rule as the give-up message: it lands in the answer slot."""
        from aorta.chat.graph.nodes import _DEGRADED_ANSWER_PREFIX

        for leak in ("AORTA_CHAT", "ACTION:", "act loop", "retrieval", "native"):
            assert leak.lower() not in _DEGRADED_ANSWER_PREFIX.lower()

    @pytest.mark.asyncio
    async def test_it_is_capped_at_one_attempt(self, text_mode):
        fake = self._llm("An answer from context.")
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            await act_node(_state())
        assert fake.ainvoke.await_count == _MAX_UNPRODUCTIVE_ROUNDS + 1

    @pytest.mark.asyncio
    async def test_it_cannot_re_enter_the_act_loop(self, text_mode):
        """Which is what returns the call-count problem the cap exists for.

        ``command_output`` is what the critic judges, and it stays empty -- so
        the critic returns no feedback and the graph ends. An answer with no tool
        output behind it would otherwise be rejected as ungrounded and sent
        straight back into the loop that just gave up.
        """
        from aorta.chat.graph.nodes import critic_node

        fake = self._llm("An answer from context.")
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state())
        assert result.get("command_output") == ""

        # Subscripted, not ``.get``: ``route_after_critic`` reads this with
        # ``state.get(...)``, so a missing key is indistinguishable from ``None``
        # and ``.get(...) is None`` would pass vacuously if the critic stopped
        # returning the field at all.
        verdict = await critic_node({**_state(), **result, "iteration": 0})
        assert verdict["critic_feedback"] is None

    @pytest.mark.asyncio
    async def test_a_fallback_that_also_says_nothing_reports_the_dead_end(
        self, text_mode
    ):
        fake = MagicMock()
        fake.ainvoke = AsyncMock(return_value=AIMessage(content=""))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state())
        assert result["messages"][0].content == _NO_ANSWER_MSG

    @pytest.mark.asyncio
    async def test_a_fallback_that_raises_still_reports_the_dead_end(self, text_mode):
        """This call is an addition to a path that previously made none.

        The likeliest reason the act loop dead-ended is an unwell backend, which
        is exactly when this extra call raises -- and letting it through would
        turn the give-up notice into a traceback on the query that needed the
        notice most.
        """
        fake = MagicMock()
        fake.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(content=""),
                AIMessage(content=""),
                RuntimeError("connection reset by peer"),
            ]
        )
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state())
        assert result["messages"][0].content == _NO_ANSWER_MSG

    @pytest.mark.asyncio
    async def test_a_failed_fallback_is_diagnosable(self, text_mode, caplog):
        fake = MagicMock()
        fake.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(content=""),
                AIMessage(content=""),
                RuntimeError("connection reset by peer"),
            ]
        )
        with (
            caplog.at_level("WARNING"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
        ):
            await act_node(_state())
        assert "connection reset by peer" in caplog.text

    @pytest.mark.asyncio
    async def test_a_loop_that_did_run_a_tool_is_not_labelled_as_toolless(
        self, native_mode
    ):
        """The label has to stay true, so this case gets the plain notice.

        One tool call, then silence: tools *did* run, so "I could not use my
        tools" would be false -- and an inaccurate label is the exact thing this
        fallback is careful about.
        """
        from aorta.chat.graph.nodes import _DEGRADED_ANSWER_PREFIX

        plain, _bound = _fake_llm(
            [
                AIMessage(content="", tool_calls=[_tool_call("list_files", {})]),
                AIMessage(content=""),
                AIMessage(content=""),
            ],
            final_text="",
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
        ):
            result = await act_node(_state())
        assert _DEGRADED_ANSWER_PREFIX not in result["messages"][0].content

    @pytest.mark.asyncio
    async def test_the_fallback_is_reported_in_the_log(self, text_mode, caplog):
        fake = self._llm("An answer from context.")
        with (
            caplog.at_level("INFO"),
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
        ):
            await act_node(_state())
        assert "Answered from retrieved context" in caplog.text


class TestAGiveUpThatGatheredResultsAnswersFromThem:
    """#475: classify the trace instead of testing it for emptiness.

    A loop that ran a tool and then went quiet used to return the give-up
    notice with the results it held recorded in ``tool_trace`` and never turned
    into prose. Driven through the text loop under an explicit ``text`` mode,
    where no escalation is allowed, so the abandon is the only thing under test.
    """

    @staticmethod
    def _llm(*actions: str, answer: str = "Built from the results."):
        """Runs *actions*, goes silent for the cap, then answers the fallback."""
        fake = MagicMock()
        fake.ainvoke = AsyncMock(
            side_effect=[
                *(AIMessage(content=f"ACTION: {action}") for action in actions),
                AIMessage(content=""),
                AIMessage(content=""),
                AIMessage(content=answer),
            ]
        )
        return fake

    @staticmethod
    def _last_request(fake) -> list:
        return fake.ainvoke.call_args_list[-1][0][0]

    @pytest.mark.asyncio
    async def test_results_are_answered_from_and_labelled_partial(self, text_mode):
        from aorta.chat.graph.nodes import _PARTIAL_ANSWER_PREFIX

        fake = self._llm('list_files(path=".")')
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="found_a.py"),
        ):
            result = await act_node(_state())
        reply = result["messages"][0].content
        assert reply.startswith(_PARTIAL_ANSWER_PREFIX)
        assert "Built from the results." in reply
        assert any("found_a.py" in entry for entry in result["tool_trace"])

    @pytest.mark.asyncio
    async def test_the_results_reach_the_model_as_context(self, text_mode):
        """Under the answer prompt, which only lets it state what the context shows."""
        from aorta.chat.graph.nodes import (
            _PARTIAL_RESULTS_HEADING,
            _PARTIAL_SYNTHESIS_NUDGE,
        )

        fake = self._llm('list_files(path=".")')
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="found_a.py"),
        ):
            await act_node(_state())
        sent = self._last_request(fake)
        system = str(sent[0].content)
        assert _PARTIAL_RESULTS_HEADING in system
        assert "found_a.py" in system
        # The retrieved context is kept, not replaced.
        assert "src/x.py" in system
        assert isinstance(sent[-1], HumanMessage)
        assert sent[-1].content == _PARTIAL_SYNTHESIS_NUDGE

    @pytest.mark.asyncio
    async def test_it_costs_the_one_call_the_empty_trace_already_paid(self, text_mode):
        """A path reached because something failed must not grow a second call."""
        fake = self._llm('list_files(path=".")')
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="found_a.py"),
        ):
            await act_node(_state())
        # One tool round, the two silent rounds that hit the cap, one fallback.
        assert fake.ainvoke.await_count == 1 + _MAX_UNPRODUCTIVE_ROUNDS + 1

    @pytest.mark.asyncio
    async def test_only_errors_answer_from_retrieved_context(self, text_mode):
        """Failures are not material, and "could not use my tools" would be false."""
        from aorta.chat.graph.nodes import (
            _DEGRADED_ANSWER_PREFIX,
            _PARTIAL_RESULTS_HEADING,
            _TOOLS_FAILED_PREFIX,
        )
        from aorta.chat.tools.outcome import tool_failure

        fake = self._llm('list_files(path=".")', answer="From the docs.")
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch(
                "aorta.chat.graph.nodes._execute_tool",
                return_value=tool_failure("Tool error: disk on fire"),
            ),
        ):
            result = await act_node(_state())
        reply = result["messages"][0].content
        assert reply.startswith(_TOOLS_FAILED_PREFIX)
        assert _DEGRADED_ANSWER_PREFIX not in reply
        assert _PARTIAL_RESULTS_HEADING not in str(self._last_request(fake)[0].content)
        assert result["tool_trace"], "the failures are still recorded"

    @pytest.mark.asyncio
    async def test_a_mixed_trace_says_both_things(self, text_mode):
        """Incomplete *and* partly failed; either label alone would be half true."""
        from aorta.chat.graph.nodes import (
            _PARTIAL_RESULTS_HEADING,
            _PARTIAL_WITH_FAILURES_PREFIX,
        )
        from aorta.chat.tools.outcome import tool_failure

        fake = self._llm('list_files(path=".")', 'read_file(file_path="gone.py")')
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch(
                "aorta.chat.graph.nodes._execute_tool",
                side_effect=["found_a.py", tool_failure("Error: file 'gone.py' does not exist.")],
            ),
        ):
            result = await act_node(_state())
        assert result["messages"][0].content.startswith(_PARTIAL_WITH_FAILURES_PREFIX)
        system = str(self._last_request(fake)[0].content)
        assert _PARTIAL_RESULTS_HEADING in system
        # The failure goes in too, so the answer can say what could not be read.
        assert "gone.py" in system

    @pytest.mark.asyncio
    async def test_an_empty_synthesis_still_reports_the_dead_end(self, text_mode):
        fake = self._llm('list_files(path=".")', answer="")
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="found_a.py"),
        ):
            result = await act_node(_state())
        assert result["messages"][0].content == _NO_ANSWER_MSG
        assert result["tool_trace"]

    @pytest.mark.asyncio
    async def test_a_synthesis_that_raises_still_reports_the_dead_end(
        self, text_mode, caplog
    ):
        fake = MagicMock()
        fake.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(content='ACTION: list_files(path=".")'),
                AIMessage(content=""),
                AIMessage(content=""),
                RuntimeError("connection reset by peer"),
            ]
        )
        with (
            caplog.at_level(logging.WARNING),
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="found_a.py"),
        ):
            result = await act_node(_state())
        assert result["messages"][0].content == _NO_ANSWER_MSG
        assert "from the gathered tool results failed too" in caplog.text

    @pytest.mark.asyncio
    async def test_the_critic_still_cannot_send_it_back_into_the_loop(self, text_mode):
        """Same as the empty-trace fallback: ``command_output`` stays empty."""
        fake = self._llm('list_files(path=".")')
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="found_a.py"),
        ):
            result = await act_node(_state())
        assert result["command_output"] == ""

    @pytest.mark.asyncio
    async def test_the_outcome_is_logged(self, text_mode, caplog):
        fake = self._llm('list_files(path=".")')
        with (
            caplog.at_level(logging.INFO),
            patch("aorta.chat.graph.nodes._get_llm", return_value=fake),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="found_a.py"),
        ):
            await act_node(_state())
        assert "Answered from the 1 tool result(s) gathered" in caplog.text
        assert "labelled as partial" in caplog.text

    def test_the_labels_name_no_internals(self):
        """They land in the answer slot, under the same rule as the others."""
        from aorta.chat.graph.nodes import (
            _PARTIAL_ANSWER_PREFIX,
            _PARTIAL_WITH_FAILURES_PREFIX,
            _TOOLS_FAILED_PREFIX,
        )

        for label in (
            _PARTIAL_ANSWER_PREFIX,
            _PARTIAL_WITH_FAILURES_PREFIX,
            _TOOLS_FAILED_PREFIX,
        ):
            for leak in ("AORTA_CHAT", "ACTION:", "act loop", "retrieval", "native"):
                assert leak.lower() not in label.lower()

    def test_the_partial_labels_do_not_claim_tools_were_unavailable(self):
        from aorta.chat.graph.nodes import (
            _PARTIAL_ANSWER_PREFIX,
            _PARTIAL_WITH_FAILURES_PREFIX,
        )

        for label in (_PARTIAL_ANSWER_PREFIX, _PARTIAL_WITH_FAILURES_PREFIX):
            assert "could not use my tools" not in label
            assert "incomplete" in label

    def test_a_trace_entry_keeps_the_failure_its_result_carried(self):
        from aorta.chat.graph.nodes import _trace_entry
        from aorta.chat.tools.outcome import tool_failure, tool_result_failed

        assert tool_result_failed(_trace_entry("[t] ->\nboom", tool_failure("boom")))
        assert not tool_result_failed(_trace_entry("[t] ->\nok", "ok"))


class TestWastedCallGuards:
    @pytest.mark.asyncio
    async def test_the_text_loop_gives_up_instead_of_spending_the_budget(self, text_mode):
        """gpt-oss burned 11 calls here; the cap is 2 unproductive rounds.

        Plus the single retrieval fallback that now follows an abandoned loop --
        which is where the answer comes from when it works, and is capped at one
        attempt. Three calls in total, not a budget's worth.
        """
        fake = MagicMock()
        fake.ainvoke = AsyncMock(return_value=AIMessage(content=""))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state())
        assert fake.ainvoke.await_count == _MAX_UNPRODUCTIVE_ROUNDS + 1
        assert result["messages"][0].content == _NO_ANSWER_MSG

    @pytest.mark.asyncio
    async def test_empty_content_is_never_returned_as_the_answer(self, text_mode):
        """It was, and extract_reply then showed the generic failure message."""
        fake = MagicMock()
        fake.ainvoke = AsyncMock(return_value=AIMessage(content="   "))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state())
        assert result["messages"][0].content.strip()

    @pytest.mark.asyncio
    async def test_a_real_text_answer_returns_immediately(self, text_mode):
        """A non-search query needs no tools, so one round is enough."""
        fake = MagicMock()
        fake.ainvoke = AsyncMock(return_value=AIMessage(content="AORTA uses Python 3.10+."))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state("what python version does AORTA need"))
        assert result["messages"][0].content == "AORTA uses Python 3.10+."
        assert fake.ainvoke.await_count == 1

    @pytest.mark.asyncio
    async def test_a_search_query_is_re_prompted_once_then_accepted(self, text_mode):
        """Pre-existing behaviour, now bounded: it used to re-prompt eight times."""
        fake = MagicMock()
        fake.ainvoke = AsyncMock(return_value=AIMessage(content="Answer from context."))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=fake):
            result = await act_node(_state("find all config files"))
        assert fake.ainvoke.await_count == _MAX_UNPRODUCTIVE_ROUNDS
        assert result["messages"][0].content == "Answer from context."

    @pytest.mark.asyncio
    async def test_the_native_loop_also_stops_when_nothing_comes_back(self, native_mode):
        plain, bound = _fake_llm([AIMessage(content="")] * 8, final_text="")
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        assert bound.ainvoke.await_count == _MAX_UNPRODUCTIVE_ROUNDS
        assert result["messages"][0].content == _NO_ANSWER_MSG


class TestTheSignatureCountsWhicheverRoundItAppearedOn:
    """The dead end is a property of the loop, not of its last round.

    The decision was made on whatever response happened to hit the
    unproductive-round cap. A model that returned reasoning and 105 output
    tokens in round 1 and a plain empty reply in round 2 had dead-ended just as
    clearly, but reading only round 2 found no signature and abandoned the
    query -- no retry, no answer.
    """

    @staticmethod
    def _plain_empty_reply():
        """Empty, but with none of the reasoning-model tells."""
        return AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 0,
                "total_tokens": 10,
            },
            response_metadata={"finish_reason": "stop"},
        )

    def _rig(self, rounds):
        plain = MagicMock()
        plain.ainvoke = AsyncMock(side_effect=rounds)
        bound = MagicMock()
        bound.ainvoke = AsyncMock(return_value=AIMessage(content="Native answer."))
        plain.bind_tools = MagicMock(return_value=bound)
        return plain, bound

    @pytest.mark.asyncio
    async def test_a_signature_on_an_earlier_round_still_escalates(
        self, text_mode, tool_mode_not_chosen
    ):
        plain, bound = self._rig([_dead_end_reply(), self._plain_empty_reply()])
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        assert bound.ainvoke.await_count >= 1, "the retry was never attempted"
        assert result["messages"][0].content == "Native answer."

    @pytest.mark.asyncio
    async def test_the_announcement_names_the_round_that_showed_it(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """The evidence in the log must be the round that carried it."""
        plain, _bound = self._rig([_dead_end_reply(), self._plain_empty_reply()])
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            caplog.at_level(logging.WARNING),
        ):
            await act_node(_state())
        # Both rounds get their own empty-content line, and round 2's honestly
        # reports 0 tokens -- so this has to read the *announcement*, which
        # quotes the signature the escalation acted on. Selected on the phrase
        # the troubleshooting table indexes the line by, rather than on the
        # part describing what the round did: that description is the bit most
        # likely to be reworded, and keying on it made this a spurious failure
        # when it was.
        announcement = next(
            line
            for line in caplog.text.splitlines()
            if "will use native from here" in line
        )
        assert "105 output tokens" in announcement, announcement

    @pytest.mark.asyncio
    async def test_the_announcement_does_not_contradict_the_turns_own_trace(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """The switch line describes a round, so it must not deny the query's tools.

        Escalation fires on the round that gave up, and earlier rounds of the
        same query may have run tools -- that is why the retry is seeded with
        their results at all. Phrased as a claim about the model rather than the
        round, the line said "returned no answer and no tool call" on a turn
        whose own ``tool_trace`` listed the call, which is the trace an operator
        reads next.
        """
        rounds = {"n": 0}

        async def text_reply(_messages, **_kw):
            rounds["n"] += 1
            if rounds["n"] == 1:
                return AIMessage(content='ACTION: list_files(path="src")')
            return _dead_end_reply()

        plain = MagicMock()
        plain.ainvoke = AsyncMock(side_effect=text_reply)
        bound = MagicMock()
        bound.ainvoke = AsyncMock(return_value=AIMessage(content="Here they are."))
        plain.bind_tools = MagicMock(return_value=bound)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch(
                "aorta.chat.graph.nodes._execute_tool",
                AsyncMock(return_value="a.py"),
            ),
            caplog.at_level(logging.WARNING),
        ):
            result = await act_node(_state())
        announcement = next(
            line
            for line in caplog.text.splitlines()
            if "will use native from here" in line
        )
        # The tool ran, and the turn says so.
        assert any("list_files" in entry for entry in result["tool_trace"])
        # So the announcement must not claim the query made no tool call.
        assert "no answer and no tool call" not in announcement
        assert "A round returned no text and no tool call" in announcement

    @pytest.mark.asyncio
    async def test_rounds_that_never_showed_it_do_not_escalate(
        self, text_mode, tool_mode_not_chosen
    ):
        """Not "escalate whenever the loop gave up" -- the signature is required."""
        plain, bound = self._rig(
            [self._plain_empty_reply(), self._plain_empty_reply()]
        )
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        assert bound.ainvoke.await_count == 0


class TestOneOutageDoesNotSpendTheWholeFailureBudget:
    """The budget counts probes that learned something, not requests in flight.

    ``_MAX_NATIVE_FAILURES`` is two so that a single bad minute cannot disable
    the escalation for the process: a permanent refusal and a 503 look the same
    on one failure, and the *second* attempt is what separates them. Two
    Chainlit sessions failing inside the same outage are not that second
    attempt -- nothing was probed between them.

    Measured before the fix: two concurrent sessions, one transient 503, both
    increments landed, and every later query in the process was denied its
    retry even after the endpoint recovered.
    """

    @staticmethod
    def _rig(*, failing: bool):
        plain = MagicMock()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
        bound = MagicMock()
        if failing:

            async def outage(*_a, **_kw):
                # Yield, so both sessions are genuinely in flight together.
                await asyncio.sleep(0.01)
                raise RuntimeError("503 transient")

            bound.ainvoke = AsyncMock(side_effect=outage)
        else:
            bound.ainvoke = AsyncMock(return_value=AIMessage(content="Native answer."))
        plain.bind_tools = MagicMock(return_value=bound)
        return plain, bound

    @pytest.mark.asyncio
    async def test_concurrent_failures_in_one_outage_count_once(
        self, text_mode, tool_mode_not_chosen
    ):
        plain, _bound = self._rig(failing=True)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="x"),
        ):
            await asyncio.gather(act_node(_state()), act_node(_state()))
        assert nodes._escalation.native_failures == 1
        assert nodes._escalation.native_failures < nodes._MAX_NATIVE_FAILURES

    @pytest.mark.asyncio
    async def test_a_query_after_the_outage_still_gets_its_retry(
        self, text_mode, tool_mode_not_chosen
    ):
        """The point of the fix, stated as the user-visible outcome."""
        plain, _bound = self._rig(failing=True)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="x"),
        ):
            await asyncio.gather(act_node(_state()), act_node(_state()))
        recovered, bound = self._rig(failing=False)
        with patch("aorta.chat.graph.nodes._get_llm", return_value=recovered):
            result = await act_node(_state())
        assert bound.ainvoke.await_count >= 1, "the retry was denied after one outage"
        assert result["messages"][0].content == "Native answer."

    @pytest.mark.asyncio
    async def test_two_sequential_probes_still_write_native_off(
        self, text_mode, tool_mode_not_chosen
    ):
        """The coalescing must not have become "never reach the budget".

        Two probes with a completed failure between them carry the information
        the budget exists to collect, so they must still spend it.
        """
        plain, _bound = self._rig(failing=True)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="x"),
        ):
            await act_node(_state())
            assert nodes._escalation.native_failures == 1
            await act_node(_state())
        assert nodes._escalation.native_failures == nodes._MAX_NATIVE_FAILURES

    def test_the_reset_clears_every_field(self):
        """An enumerated reset had already fallen behind once."""
        import dataclasses

        nodes._escalation.escalated = True
        nodes._escalation.native_failures = 7
        nodes._escalation.probes_begun = 7
        nodes._escalation.counted_watermark = 7
        nodes.reset_tool_mode_escalation()
        assert nodes._escalation == nodes._EscalationState()
        # And the reset must cover fields added after it was written.
        assert {f.name for f in dataclasses.fields(nodes._EscalationState)} == {
            "escalated",
            "native_failures",
            "probes_begun",
            "counted_watermark",
        }


class TestMixedConcurrentProbeOutcomes:
    """A later failure must not write off native after a concurrent success."""

    @pytest.mark.asyncio
    async def test_a_concurrent_success_absorbs_a_slower_failure(
        self, text_mode, tool_mode_not_chosen
    ):
        plain = MagicMock()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
        calls = {"n": 0}

        async def mixed(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                await asyncio.sleep(0.01)
                raise RuntimeError("503 transient")
            return AIMessage(content="Native answer.")

        bound = MagicMock()
        bound.ainvoke = AsyncMock(side_effect=mixed)
        plain.bind_tools = MagicMock(return_value=bound)

        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            slow_failure, success = await asyncio.gather(act_node(_state()), act_node(_state()))

        assert nodes._escalation.escalated is True
        assert nodes._escalation.native_failures == 0
        assert success["messages"][0].content == "Native answer."
        assert slow_failure["messages"][0].content == _NO_ANSWER_MSG

    @pytest.mark.asyncio
    async def test_the_log_does_not_claim_text_stayed_in_force(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        plain = MagicMock()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
        calls = {"n": 0}

        async def mixed(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                await asyncio.sleep(0.01)
                raise RuntimeError("503 transient")
            return AIMessage(content="Native answer.")

        bound = MagicMock()
        bound.ainvoke = AsyncMock(side_effect=mixed)
        plain.bind_tools = MagicMock(return_value=bound)

        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            caplog.at_level(logging.WARNING),
        ):
            await asyncio.gather(act_node(_state()), act_node(_state()))

        assert "text' protocol stays in force" not in caplog.text
        assert "has already proved native works on this endpoint" in caplog.text
        # The advice is wrong on this branch and must not be printed: native
        # demonstrably works here, so tool-parser flags would send the operator
        # to fix something that is not broken.
        assert "enable-auto-tool-choice" not in caplog.text


class TestACommitReleasesTheRequestsAlreadyInTheTextLoop:
    """A proved protocol outranks the failure budget, reading and writing.

    Issue #485 filed this divergence -- ``escalated`` true while
    ``native_failures`` sits at the cap -- as inert, on the premise that
    nothing reads the counter once native is in force. The premise was wrong.
    :func:`_resolved_tool_mode` only routes requests that *arrive* after the
    commit, and ``_act_text`` reaches the budget check through
    ``_escalate_to_native`` without re-resolving the mode. Every request in
    flight across the commit therefore read a counter that the commit had made
    meaningless, and answered from retrieved context instead of retrying on the
    protocol another request had just demonstrated.

    ``escalated`` has to win at both sites, which is why there are two tests
    here for one idea. On the read side a spent budget must not refuse the
    retry; on the write side that retry's own failure must not be billed to the
    budget or reported as ``text`` still being in force. Fixing only the read
    side let the count run past its own cap.
    """

    @staticmethod
    def _query_in(args, kwargs) -> str:
        payload = args[0] if args else kwargs.get("input")
        if isinstance(payload, (list, tuple)):
            return " ".join(str(getattr(m, "content", m)) for m in payload)
        return str(payload)

    async def _park_a_request_across_a_commit(self, victim_retry, on_committed=None):
        """Drive the interleaving that reaches the divergence, end to end.

        Filling the budget takes two waves, and once it is full no *new*
        request can probe -- so the only thing that can still commit is a probe
        that began while the budget had room. That ordering is forced here
        rather than assumed, and the state it produces is asserted before the
        parked request is released, so neither test can pass by never reaching
        the divergence at all.

        *victim_retry* is what the parked request's native retry does, which is
        the only difference between the read side of this bug and the write
        side.
        """
        probing = asyncio.Event()  # the proof's probe is in flight
        parked = asyncio.Event()  # the victim is inside the text loop
        budget_full = asyncio.Event()  # the second wave spent the last unit
        committed = asyncio.Event()  # native has been proved
        native_queries: list[str] = []

        async def text_call(*args, **kwargs):
            if "in flight" in self._query_in(args, kwargs):
                parked.set()
                await committed.wait()
            return _dead_end_reply()

        async def native_call(*args, **kwargs):
            query = self._query_in(args, kwargs)
            native_queries.append(query)
            if "in flight" in query:  # the victim's retry
                return await victim_retry()
            if "slowly" in query:  # the concurrent proof
                probing.set()
                await budget_full.wait()
                return AIMessage(content="Native answer.")
            raise RuntimeError("503 transient")  # the two failure waves

        plain = MagicMock()
        plain.ainvoke = AsyncMock(side_effect=text_call)
        bound = MagicMock()
        bound.ainvoke = AsyncMock(side_effect=native_call)
        plain.bind_tools = MagicMock(return_value=bound)

        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            # Wave one spends the first unit of the budget.
            await act_node(_state("find all mitigations, wave one"))
            assert nodes._escalation.native_failures == 1

            # The victim resolves 'text' and parks inside its text loop, before
            # anything has been proved.
            victim = asyncio.create_task(act_node(_state("find all mitigations, in flight")))
            await parked.wait()
            assert nodes._escalation.escalated is False

            # A probe begins while the budget still has room; it is the only
            # thing that can commit after the budget fills.
            proof = asyncio.create_task(act_node(_state("find all mitigations, slowly")))
            await probing.wait()

            # Wave two spends the last unit.
            await act_node(_state("find all mitigations, wave two"))
            assert nodes._escalation.native_failures == nodes._MAX_NATIVE_FAILURES

            budget_full.set()
            assert (await proof)["messages"][0].content == "Native answer."

            # The divergence, now real: native is the protocol and the budget
            # that would refuse it is spent.
            assert nodes._escalation.escalated is True
            assert nodes._escalation.native_failures == nodes._MAX_NATIVE_FAILURES

            if on_committed is not None:
                on_committed()
            committed.set()
            result = await victim

        assert any("in flight" in q for q in native_queries), "the retry never ran"
        return result

    @pytest.mark.asyncio
    async def test_a_request_mid_text_loop_retries_on_the_proved_protocol(
        self, text_mode, tool_mode_not_chosen
    ):
        async def answers():
            return AIMessage(content="Native answer.")

        result = await self._park_a_request_across_a_commit(answers)

        assert result["messages"][0].content == "Native answer.", (
            "a request already in the text loop honoured a budget the commit had "
            "made meaningless, and answered from retrieval instead"
        )
        assert result["messages"][0].content != _NO_ANSWER_MSG

    @pytest.mark.asyncio
    async def test_a_failure_after_the_commit_neither_counts_nor_blames_text(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """The write side of the same divergence.

        Letting the retry through is only half of it. If that retry then fails,
        the failure must not be billed to a budget whose question native has
        already answered -- and the log must not tell an operator that ``text``
        is in force while :func:`_resolved_tool_mode` returns native.

        Scoping the suppression to the proof's wave missed this: the parked
        request's probe *begins after* the commit, so it fell through to the
        counting branch and printed "attempt 3 of 2" -- a count past its own
        cap -- alongside two claims that were false at the moment they were
        written.
        """

        async def fails():
            raise RuntimeError("503 transient")

        with caplog.at_level(logging.WARNING):
            result = await self._park_a_request_across_a_commit(fails, on_committed=caplog.clear)

        # The failure was real, so this query still gets the give-up notice.
        assert result["messages"][0].content == _NO_ANSWER_MSG
        # But it is not evidence against a protocol already proved to work.
        assert nodes._escalation.native_failures == nodes._MAX_NATIVE_FAILURES, (
            "a post-commit failure was billed to the budget, running the count "
            "past its own cap"
        )
        assert f"of {nodes._MAX_NATIVE_FAILURES}" not in caplog.text
        assert "text' protocol stays in force" not in caplog.text
        assert nodes._resolved_tool_mode() == "native"
        assert "has already proved native works on this endpoint" in caplog.text
        # The advice is wrong here too: native demonstrably works.
        assert "enable-auto-tool-choice" not in caplog.text


class TestEveryFailureSiteRecitesOneClause:
    """The three failure sites must not each describe the budget themselves.

    This is the drift guard, and it is pointed at a defect that already
    happened: one of these sites said the ``text`` protocol stayed in force
    after a concurrent probe had moved it. It said so because it built its own
    sentence, so the fact lived in three places and only two were corrected.

    So rather than assert three wordings, this asserts they are *the same
    wording* -- the property that makes the class of bug impossible. A site
    that starts explaining the budget again fails here, whether or not what it
    says happens to be true on the day it is written.
    """

    #: What the sites are all reciting on a first, counted failure.
    CLAUSE = "The 'text' protocol stays in force. This is attempt 1 of 2;"

    @staticmethod
    def _text_dead_ends():
        plain = MagicMock()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
        return plain

    async def _clause_from(self, plain, caplog):
        nodes.reset_tool_mode_escalation()
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            caplog.at_level(logging.WARNING),
        ):
            await act_node(_state())
        line = next(
            entry
            for entry in caplog.messages
            if "The escalated native tool-calling request" in entry
        )
        caplog.clear()
        return line

    @pytest.mark.asyncio
    async def test_the_three_sites_emit_the_same_budget_clause(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        # 1. the request raised without having made a tool call
        raised = self._text_dead_ends()
        bound = MagicMock()
        bound.ainvoke = AsyncMock(side_effect=RuntimeError("503 transient"))
        raised.bind_tools = MagicMock(return_value=bound)

        # 2. it failed before it could call anything
        unbindable = self._text_dead_ends()
        unbindable.bind_tools = MagicMock(side_effect=RuntimeError("no schemas"))

        # 3. it reached the endpoint and went quiet
        silent = self._text_dead_ends()
        quiet = MagicMock()
        quiet.ainvoke = AsyncMock(return_value=AIMessage(content=""))
        silent.bind_tools = MagicMock(return_value=quiet)

        lines = [
            await self._clause_from(llm, caplog)
            for llm in (raised, unbindable, silent)
        ]
        assert len(lines) == 3
        for line in lines:
            assert self.CLAUSE in line, line

    @pytest.mark.asyncio
    async def test_the_endpoint_advice_follows_the_failure_not_the_silence(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """Requested by the caller, but withheld by the rule that owns it.

        A request that failed may well be an endpoint that cannot serve
        ``tools``. A model that answered nothing is not that, so the same
        advice there sends the operator to the wrong place.
        """
        raised = self._text_dead_ends()
        bound = MagicMock()
        bound.ainvoke = AsyncMock(side_effect=RuntimeError("503 transient"))
        raised.bind_tools = MagicMock(return_value=bound)
        assert "enable-auto-tool-choice" in await self._clause_from(raised, caplog)

        silent = self._text_dead_ends()
        quiet = MagicMock()
        quiet.ainvoke = AsyncMock(return_value=AIMessage(content=""))
        silent.bind_tools = MagicMock(return_value=quiet)
        assert "enable-auto-tool-choice" not in await self._clause_from(silent, caplog)


class TestTheRetryDoesNotRunATextProtocolToolASecondTime:
    """The escalation must not re-execute what the text round already ran.

    The retry used to start from a bare prompt: ``prior_trace`` reached the
    *returned* trace but never the retry's ``messages``, and its ``seen`` set
    started empty. So a model that wanted the call the text round had already
    made got it executed again. Measured before the fix: one question,
    ``list_files(path="src")`` run twice, and the result recorded twice in the
    trace handed to the critic.

    Cost on the default registry, whose nine tools are all read-only. Not only
    cost with ``enable_shell_tool`` set, which puts ``run_terminal_command`` in
    the same registry the escalated loop binds -- then the repeated call is a
    repeated side effect.
    """

    @staticmethod
    def _text_runs_a_tool_then_dead_ends(
        native_repeats_the_call: bool, native_name: str = "list_files"
    ):
        """Text: one real tool call, then silence. Native: asks for it again."""
        rounds = {"n": 0}

        async def text_reply(_messages, **_kw):
            rounds["n"] += 1
            if rounds["n"] == 1:
                return AIMessage(content='ACTION: list_files(path="src")')
            return _dead_end_reply()

        plain = MagicMock()
        plain.ainvoke = AsyncMock(side_effect=text_reply)
        repeat = _tool_call(native_name, {"path": "src"})
        fresh = _tool_call("read_file", {"path": "other.py"})
        bound = MagicMock()
        bound.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(
                    content="",
                    tool_calls=[repeat if native_repeats_the_call else fresh],
                ),
                AIMessage(content="Here are the files."),
            ]
        )
        plain.bind_tools = MagicMock(return_value=bound)
        return plain, bound

    @pytest.mark.asyncio
    async def test_the_duplicate_call_is_not_executed_again(
        self, text_mode, tool_mode_not_chosen
    ):
        executed = []

        async def record(name, kwargs):
            executed.append((name, tuple(sorted(kwargs.items()))))
            return "a.py\nb.py"

        plain, _bound = self._text_runs_a_tool_then_dead_ends(True)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", side_effect=record),
        ):
            result = await act_node(_state())
        assert len(executed) == 1, f"tool ran {len(executed)}x: {executed}"
        assert len(result["tool_trace"]) == 1, "the result must not be recorded twice"
        assert result["messages"][0].content == "Here are the files."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("order", "runs"), [([1, 2], 1), ([2, 1], 2)])
    async def test_nested_keys_are_unordered_but_lists_are_not(
        self, text_mode, tool_mode_not_chosen, order, runs
    ):
        """Switching protocols must not repeat a plugin's side effect (#495)."""
        submitted = []

        @tool
        def submit(items: list[dict]) -> str:
            """Submit jobs in order."""
            submitted.append(items)
            return "submitted"

        action = 'ACTION: submit(items=[{"name": "job", "order": [1, 2]}])'
        retry = _tool_call("submit", {"items": [{"order": order, "name": "job"}]})
        plain, _ = _fake_llm(
            [AIMessage(content="", tool_calls=[retry]), AIMessage(content="Done.")]
        )
        replies = iter([AIMessage(content=action)])
        plain.ainvoke.side_effect = lambda *_a, **_kw: next(replies, _dead_end_reply())
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch.dict(TOOL_REGISTRY, {"submit": submit}),
        ):
            result = await act_node(_state())
        assert len(submitted) == runs
        assert len(result["tool_trace"]) == runs
        assert result["messages"][0].content == "Done."

    @pytest.mark.asyncio
    async def test_the_retry_is_shown_the_result_it_must_not_ask_for(
        self, text_mode, tool_mode_not_chosen
    ):
        """Seeding ``seen`` alone would refuse a result never shown to it.

        The duplicate guard answers a repeat with "already made, see above" --
        which is a lie the model cannot act on if the prior round happened in a
        protocol whose messages it never received. So the result has to be in
        the prompt, not merely in the guard.
        """
        plain, bound = self._text_runs_a_tool_then_dead_ends(True)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py\nb.py"),
        ):
            await act_node(_state())
        sent = bound.ainvoke.await_args_list[0][0][0]
        prompt = " ".join(str(getattr(m, "content", "")) for m in sent)
        assert "a.py" in prompt, "the retry cannot use a result it was never given"
        assert "Do not repeat these calls" in prompt

    @pytest.mark.asyncio
    async def test_a_harmony_suffixed_name_is_the_same_call(
        self, text_mode, tool_mode_not_chosen
    ):
        """The guard must decide identity the way the dispatcher does.

        `_execute_tool` normalises the name before it looks the tool up, so
        `list_files<|channel|>commentary` *runs* `list_files`. A signature
        built from the raw name calls that a different call, so the duplicate
        the seeding exists to catch is executed anyway -- and the models that
        leak the marker are the models that reach this retry, which makes the
        two facts meet on the same query rather than in theory.
        """
        executed = []

        async def record(name, kwargs):
            executed.append((name, tuple(sorted(kwargs.items()))))
            return "a.py\nb.py"

        plain, _bound = self._text_runs_a_tool_then_dead_ends(
            True, native_name="list_files<|channel|>commentary"
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", side_effect=record),
        ):
            result = await act_node(_state())
        assert len(executed) == 1, f"tool ran {len(executed)}x: {executed}"
        assert len(result["tool_trace"]) == 1, "the result must not be recorded twice"

    def test_the_signature_agrees_with_the_dispatcher_on_the_name(self):
        """The unit form of the above, pinned against the dispatcher's rule.

        Asserted as equality with what `_execute_tool` would look up, rather
        than against a literal, so the two cannot drift apart if the marker
        syntax changes.
        """
        mangled = "list_files<|channel|>commentary"
        assert nodes._normalise_tool_name(mangled) == "list_files"
        assert nodes._call_signature(mangled, {"path": "src"}) == nodes._call_signature(
            nodes._normalise_tool_name(mangled), {"path": "src"}
        )

    @pytest.mark.asyncio
    async def test_a_different_call_still_runs(
        self, text_mode, tool_mode_not_chosen
    ):
        """The guard must not have become "no tools after an escalation"."""
        executed = []

        async def record(name, kwargs):
            executed.append(name)
            return "contents"

        plain, _bound = self._text_runs_a_tool_then_dead_ends(False)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", side_effect=record),
        ):
            result = await act_node(_state())
        assert executed == ["list_files", "read_file"]
        assert len(result["tool_trace"]) == 2

    def test_the_two_protocols_agree_on_what_a_call_is_called(self):
        """One signature function, because seeding compares across protocols.

        The text loop parses kwargs and the native loop reads structured
        ``args``. Two separately-written format strings that have to agree is
        how the seeding stops matching without anything failing.
        """
        from aorta.chat.graph.nodes import _call_signature

        assert _call_signature("list_files", {"path": "src"}) == _call_signature(
            "list_files", {"path": "src"}
        )
        # Argument order must not make two identical calls look different.
        assert _call_signature("f", {"a": 1, "b": 2}) == _call_signature(
            "f", {"b": 2, "a": 1}
        )
        assert _call_signature("f", {}) == _call_signature("f", None)
        assert _call_signature("f", {"a": 1}) != _call_signature("f", {"a": 2})
        # The text protocol also accepts Python literals outside JSON.
        assert _call_signature("f", {"a": {1: "x", "1": "y"}}) == _call_signature(
            "f", {"a": {"1": "y", 1: "x"}}
        )
        assert _call_signature("f", {"a": (1, 2)}) != _call_signature("f", {"a": [1, 2]})


class TestADuplicateOnlyRetryStillCountsAsAWorkingProtocol:
    """Deduplicating the retry must not make it look like a failed probe.

    The duplicate guard above created this: before it, every structured call
    native made appended a result, so ``trace`` was a faithful proxy for "the
    model emitted ``tool_calls``". After it, a retry whose calls all repeat the
    text round's leaves ``trace`` empty while having demonstrated exactly the
    thing the escalation exists to test. The give-up branch then read the proxy
    and reported ``answered=False``.

    Measured on that code: one duplicate call plus a silent follow-up left
    ``escalated=False`` and ``native_failures=1``, and logged "returned no
    answer and no tool call either" about a round that made one. Two such
    queries would have written native off for the process. The signal is
    ``tool_called``, which the loop already keeps and which the docstring on
    ``_NativeOutcome.answered`` already described -- the code had drifted from
    it, not the other way round.
    """

    @staticmethod
    def _native_repeats_then(*replies):
        """Text runs a tool then dead-ends; native repeats it, then ``replies``."""
        rounds = {"n": 0}

        async def text_reply(_messages, **_kw):
            rounds["n"] += 1
            if rounds["n"] == 1:
                return AIMessage(content='ACTION: list_files(path="src")')
            return _dead_end_reply()

        plain = MagicMock()
        plain.ainvoke = AsyncMock(side_effect=text_reply)
        bound = MagicMock()
        bound.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(
                    content="", tool_calls=[_tool_call("list_files", {"path": "src"})]
                ),
                *replies,
            ]
        )
        plain.bind_tools = MagicMock(return_value=bound)
        return plain

    async def _run(self, *replies):
        with (
            patch(
                "aorta.chat.graph.nodes._get_llm",
                return_value=self._native_repeats_then(*replies),
            ),
            patch(
                "aorta.chat.graph.nodes._execute_tool",
                AsyncMock(return_value="a.py"),
            ),
        ):
            return await act_node(_state())

    @pytest.mark.asyncio
    async def test_a_duplicate_call_proves_the_protocol(
        self, text_mode, tool_mode_not_chosen
    ):
        await self._run(AIMessage(content=""), AIMessage(content=""))
        assert nodes._escalation.escalated is True

    @pytest.mark.asyncio
    async def test_it_does_not_spend_a_failure(
        self, text_mode, tool_mode_not_chosen
    ):
        await self._run(AIMessage(content=""), AIMessage(content=""))
        assert nodes._escalation.native_failures == 0

    @pytest.mark.asyncio
    async def test_the_log_does_not_claim_no_tool_call_was_made(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        with caplog.at_level(logging.WARNING):
            await self._run(AIMessage(content=""), AIMessage(content=""))
        give_up = [
            r for r in caplog.messages if "abandoned" in r and "native mode" in r
        ]
        assert give_up, caplog.messages
        # It made one. Saying otherwise sends the reader to the vLLM tool-parser
        # flags for an endpoint whose tool calling demonstrably works.
        assert "no tool call" not in give_up[0]
        assert "repeated one the text protocol had already made" in give_up[0]

    @pytest.mark.asyncio
    async def test_the_announcement_does_not_claim_the_query_was_answered(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        with caplog.at_level(logging.WARNING):
            result = await self._run(AIMessage(content=""), AIMessage(content=""))
        switch = [r for r in caplog.messages if "will use native from here" in r]
        assert switch, caplog.messages
        # The user got the give-up notice, so "answered it" would be false.
        # It rides on `messages`; `_abandoned_result` blanks `command_output`
        # by design, so that field is not the one to read here.
        assert "wasn't able to answer that" in result["messages"][-1].content
        assert "answered it" not in switch[0]
        assert "emitted structured tool calls" in switch[0]

    @pytest.mark.asyncio
    async def test_a_retry_that_answers_still_says_so(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """The negative: the new wording must not swallow the ordinary case."""
        with caplog.at_level(logging.WARNING):
            await self._run(AIMessage(content="Here are the files."))
        switch = [r for r in caplog.messages if "will use native from here" in r]
        assert switch and "answered it" in switch[0]

    @pytest.mark.asyncio
    async def test_a_fresh_call_is_not_described_as_a_repeat(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """"All of them repeats" is a claim, and it is false when one was fresh.

        This is the ordinary shape of the empty-synthesis path, not a rare one:
        native asks for something the text round never ran, it executes, and the
        call that would have summarised it comes back empty. Reusing the
        duplicate-only wording here told the operator the retry did nothing new
        when it had just executed a tool.
        """
        rounds = {"n": 0}

        async def text_reply(_messages, **_kw):
            rounds["n"] += 1
            if rounds["n"] == 1:
                return AIMessage(content='ACTION: list_files(path="src")')
            return _dead_end_reply()

        plain = MagicMock()
        plain.ainvoke = AsyncMock(side_effect=text_reply)
        bound = MagicMock()
        bound.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(
                    content="",
                    tool_calls=[_tool_call("read_file", {"path": "other.py"})],
                ),
                AIMessage(content=""),
            ]
        )
        plain.bind_tools = MagicMock(return_value=bound)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch(
                "aorta.chat.graph.nodes._execute_tool",
                AsyncMock(return_value="contents"),
            ),
            caplog.at_level(logging.WARNING),
        ):
            await act_node(_state())
        switch = [r for r in caplog.messages if "will use native from here" in r]
        assert switch, caplog.messages
        assert "repeats of calls" not in switch[0]
        assert "no text to summarise them" in switch[0]
        # Still not "answered it": the user got the give-up notice.
        assert "answered it" not in switch[0]

    @pytest.mark.asyncio
    async def test_a_silent_retry_with_no_tool_call_still_counts(
        self, text_mode, tool_mode_not_chosen
    ):
        """The guard this must not disarm: genuine silence is still a failure."""
        rounds = {"n": 0}

        async def text_reply(_messages, **_kw):
            rounds["n"] += 1
            if rounds["n"] == 1:
                return AIMessage(content='ACTION: list_files(path="src")')
            return _dead_end_reply()

        plain = MagicMock()
        plain.ainvoke = AsyncMock(side_effect=text_reply)
        bound = MagicMock()
        bound.ainvoke = AsyncMock(return_value=AIMessage(content=""))
        plain.bind_tools = MagicMock(return_value=bound)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch(
                "aorta.chat.graph.nodes._execute_tool",
                AsyncMock(return_value="a.py"),
            ),
        ):
            await act_node(_state())
        assert nodes._escalation.escalated is False
        assert nodes._escalation.native_failures == 1


class TestABackendThatFallsOverPartWayThroughNative:
    """A failure *after* native worked is not a failure of native.

    The escalated retry's progress lives in the loop's locals, so an exception
    used to discard it: the tool results went missing, and the endpoint was
    charged a native failure on the strength of a round that had demonstrably
    driven ``tools``. Two of those wrote native off for the process.
    """

    @staticmethod
    def _llm_that_breaks_after_one_tool_call():
        """Text dead-ends; native calls a tool, then the backend goes away."""
        plain = MagicMock()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
        bound = MagicMock()
        bound.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(
                    content="", tool_calls=[_tool_call("list_files", {"path": "."})]
                ),
                RuntimeError("503 Service Unavailable"),
            ]
        )
        plain.bind_tools = MagicMock(return_value=bound)
        return plain, bound

    @pytest.mark.asyncio
    async def test_the_native_tool_result_survives_the_failure(
        self, text_mode, tool_mode_not_chosen
    ):
        """The results were gathered; losing them loses the query's only material."""
        plain, _bound = self._llm_that_breaks_after_one_tool_call()
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py\nb.py"),
        ):
            result = await act_node(_state())
        assert any("a.py" in entry for entry in result["tool_trace"])

    @pytest.mark.asyncio
    async def test_the_answer_is_not_labelled_as_toolless(
        self, text_mode, tool_mode_not_chosen
    ):
        """A tool ran, so the degraded label would be a false statement."""
        from aorta.chat.graph.nodes import _DEGRADED_ANSWER_PREFIX

        plain, _bound = self._llm_that_breaks_after_one_tool_call()
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
        ):
            result = await act_node(_state())
        assert _DEGRADED_ANSWER_PREFIX not in result["messages"][0].content

    @pytest.mark.asyncio
    async def test_the_gathered_results_are_answered_from(
        self, text_mode, tool_mode_not_chosen
    ):
        """#475: the failed call was the synthesis, so one tool-free call replaces it.

        This path used to end on the give-up notice with the results sitting
        unused in ``tool_trace``, and the notice blamed the configuration of an
        endpoint that had just done real work.
        """
        from aorta.chat.graph.nodes import _PARTIAL_ANSWER_PREFIX

        plain, _bound = self._llm_that_breaks_after_one_tool_call()
        plain.ainvoke = AsyncMock(
            side_effect=[
                _dead_end_reply(),
                _dead_end_reply(),
                AIMessage(content="The files are a.py and b.py."),
            ]
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py\nb.py"),
        ):
            result = await act_node(_state())
        reply = result["messages"][0].content
        assert reply.startswith(_PARTIAL_ANSWER_PREFIX)
        assert "a.py and b.py" in reply
        assert result["tool_trace"], "the gathered results must still be recorded"

    @pytest.mark.asyncio
    async def test_the_log_does_not_promise_an_answer_it_cannot_give(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """The failure line names an attempt, not an outcome.

        An earlier version said "Answering from what was gathered" when the
        code returned the notice, and the next one said "no answer to give"
        before the attempt below had run. Whether it answered is logged by
        ``_abandoned_result`` once it knows.
        """
        plain, _bound = self._llm_that_breaks_after_one_tool_call()
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
            caplog.at_level(logging.WARNING),
        ):
            result = await act_node(_state())
        assert result["messages"][0].content == _NO_ANSWER_MSG
        assert result["tool_trace"], "the gathered results must still be recorded"
        assert "one tool-free attempt to answer from them follows" in caplog.text
        assert "no answer to give" not in caplog.text
        assert "Answering from what was gathered" not in caplog.text

    @pytest.mark.asyncio
    async def test_the_switch_is_not_announced_as_an_answer(
        self, text_mode, tool_mode_not_chosen, caplog
    ):
        """The protocol moved because tools were called, not because it answered.

        ``_commit_escalation`` hard-coded "Native function calling answered it",
        which is false here -- this path is reached *after* the request raised.
        An operator reading the log would see the switch announced as a success
        on the one query it did not rescue.
        """
        plain, _bound = self._llm_that_breaks_after_one_tool_call()
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
            caplog.at_level(logging.WARNING),
        ):
            await act_node(_state())
        assert "answered it" not in caplog.text
        assert "drove real tool calls before the backend failed" in caplog.text
        # The switch still moves -- the protocol is proven either way.
        assert "will use native from here" in caplog.text

    @pytest.mark.asyncio
    async def test_it_does_not_count_against_the_native_failure_budget(
        self, text_mode, tool_mode_not_chosen
    ):
        """Two transient 503s must not strand the process on ``text`` for good."""
        plain, _bound = self._llm_that_breaks_after_one_tool_call()
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
        ):
            await act_node(_state())
        assert nodes._escalation.native_failures == 0

    @pytest.mark.asyncio
    async def test_the_protocol_moves_because_tool_calling_demonstrably_worked(
        self, text_mode, tool_mode_not_chosen
    ):
        """The escalation asks one question, and this run answered it yes.

        Deliberately different from ``TestAnEndpointThatRefusesNative``, where
        the refusal arrives *before* any tool call and so proves the opposite.
        The two cases reach the same ``except`` and must not reach the same
        conclusion.
        """
        plain, _bound = self._llm_that_breaks_after_one_tool_call()
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
        ):
            await act_node(_state())
        assert nodes._escalation.escalated is True

    @pytest.mark.asyncio
    async def test_a_refusal_before_any_tool_call_still_counts_as_a_failure(
        self, text_mode, tool_mode_not_chosen
    ):
        """The other half of the split, so the new branch cannot swallow both."""
        plain = MagicMock()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
        bound = MagicMock()
        bound.ainvoke = AsyncMock(side_effect=RuntimeError("400: tools not supported"))
        plain.bind_tools = MagicMock(return_value=bound)
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            await act_node(_state())
        assert nodes._escalation.native_failures == 1
        assert nodes._escalation.escalated is False

    @pytest.mark.asyncio
    async def test_a_backend_that_cannot_even_be_built_is_still_caught(
        self, text_mode, tool_mode_not_chosen
    ):
        """Only the calls *inside* the loop carry progress.

        The loop resolves the backend and binds the tool schemas before it makes
        any request, and those raise plainly rather than as a
        ``_NativeLoopError``. Narrowing the caller's ``except`` to the new
        exception alone would have put the traceback back on the query this
        whole path exists to keep an answer on.
        """
        plain = MagicMock()
        plain.ainvoke = AsyncMock(return_value=_dead_end_reply())
        plain.bind_tools = MagicMock(side_effect=RuntimeError("no tool schema"))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=plain):
            result = await act_node(_state())
        assert result["messages"][0].content
        assert nodes._escalation.native_failures == 1


class TestTheFallbackDoesNotAskForToolOutputItCannotHave:
    """The retrieval fallback runs without tools, so its nudge must not want any.

    ``_ensure_ends_with_user`` appends a user turn whenever the conversation
    ends on an assistant one, which is exactly the shape a critic-triggered
    retry produces. The default nudge tells the model to ground every claim in
    tool output "obtained in this turn" -- an instruction this request makes
    impossible, on the one path guaranteed to receive it.
    """

    @staticmethod
    def _state_after_a_rejected_answer():
        state = _state()
        state["messages"] = [
            HumanMessage(content="find all mitigations"),
            AIMessage(content="A rejected answer."),
        ]
        state["critic_feedback"] = "Not grounded in any tool output."
        return state

    @pytest.mark.asyncio
    async def test_the_fallback_nudge_replaces_the_tool_grounding_one(self, text_mode):
        from aorta.chat.graph.nodes import (
            _FALLBACK_RETRY_NUDGE,
            _RETRY_NUDGE,
            _fallback_retrieval_answer,
        )

        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="From the docs: ..."))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=llm):
            answer = await _fallback_retrieval_answer(
                self._state_after_a_rejected_answer()
            )
        assert answer == "From the docs: ..."
        sent = [str(m.content) for m in llm.ainvoke.await_args.args[0]]
        assert _FALLBACK_RETRY_NUDGE in sent
        assert _RETRY_NUDGE not in sent

    @pytest.mark.asyncio
    async def test_the_trailing_turn_is_still_a_user_turn(self, text_mode):
        """The nudge's other job: models that disallow prefill reject the request."""
        from aorta.chat.graph.nodes import _fallback_retrieval_answer

        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
        with patch("aorta.chat.graph.nodes._get_llm", return_value=llm):
            await _fallback_retrieval_answer(self._state_after_a_rejected_answer())
        assert isinstance(llm.ainvoke.await_args.args[0][-1], HumanMessage)


class TestTheReportedTraceDescribesTheQueryNotTheProtocol:
    """``tool_trace`` is state the critic and the next turn read, so it must be whole.

    Three ways out of the escalated native loop, and every one of them reports
    a trace: the rescue, the synthesis and the give-up. Each was reached by a
    text loop that may already have run a tool, and dropping that work loses a
    real tool result from the record on a query that has paid the most for it.
    """

    @staticmethod
    def _text_ran_a_tool_then_dead_ended(native_reply):
        plain = MagicMock()
        plain.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(content='ACTION: list_files(path=".")'),
                _dead_end_reply(),
                _dead_end_reply(),
                AIMessage(content="Synthesised."),
            ]
        )
        bound = MagicMock()
        bound.ainvoke = AsyncMock(**native_reply)
        plain.bind_tools = MagicMock(return_value=bound)
        return plain

    @pytest.mark.asyncio
    async def test_a_native_rescue_keeps_the_text_protocols_tool_result(
        self, text_mode, tool_mode_not_chosen
    ):
        """The escalation worked, which is no reason to forget how it got there."""
        plain = self._text_ran_a_tool_then_dead_ended(
            {"return_value": AIMessage(content="Rescued answer.")}
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="from_text.py"),
        ):
            result = await act_node(_state())
        assert result["messages"][0].content == "Rescued answer."
        assert any("from_text.py" in entry for entry in result["tool_trace"])

    @pytest.mark.asyncio
    async def test_a_native_synthesis_keeps_it_too(
        self, text_mode, tool_mode_not_chosen
    ):
        """The other reporting exit: budget spent, synthesis asked for.

        The two protocols' tool results are given different values on purpose.
        Native runs a tool of its own on this path, so a fixture that returned
        one string for both would pass on the native entry alone and assert
        nothing about the text protocol's.
        """
        plain = self._text_ran_a_tool_then_dead_ended(
            {
                "side_effect": [
                    AIMessage(
                        content="",
                        tool_calls=[_tool_call("list_files", {"path": "native"})],
                    ),
                    AIMessage(content=""),
                    AIMessage(content=""),
                ]
            }
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch(
                "aorta.chat.graph.nodes._execute_tool",
                side_effect=["from_text.py", "from_native.py"],
            ),
        ):
            result = await act_node(_state())
        joined = "\n".join(result["tool_trace"])
        assert "from_text.py" in joined
        assert "from_native.py" in joined

    @pytest.mark.asyncio
    async def test_the_other_protocols_work_cannot_buy_a_synthesis_call(
        self, text_mode, tool_mode_not_chosen
    ):
        """The distinction the merge must not erase.

        ``answered`` and the give-up branch still read the native loop's *own*
        trace. If the merged trace were used there instead, a native round that
        gathered nothing would look productive because the text loop had run a
        tool, and would be billed for a synthesis call to summarise nothing.

        The give-up still answers from the text protocol's results (#475), but
        through the one labelled fallback call, not the loop's own synthesis.
        """
        from aorta.chat.graph.nodes import _FINAL_ANSWER_MSG, _PARTIAL_ANSWER_PREFIX

        plain = self._text_ran_a_tool_then_dead_ended(
            {"return_value": _dead_end_reply()}
        )
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="from_text.py"),
        ):
            result = await act_node(_state())
        # Gave up rather than synthesising: no request asked for a final answer.
        sent = [str(m.content) for call in plain.ainvoke.call_args_list for m in call[0][0]]
        assert _FINAL_ANSWER_MSG not in sent
        assert result["messages"][0].content.startswith(_PARTIAL_ANSWER_PREFIX)
        # ...and the text protocol's work is still in the record.
        assert any("from_text.py" in entry for entry in result["tool_trace"])


class TestTheExtraSendsDoNotRepeatTheRedactionNotice:
    """Two new outbound paths in one turn, and still one notice.

    The notice is owed once per session, not once per redacting turn, and this
    PR is the first thing to put three separate ``_send`` call sites inside a
    single act turn: the text rounds, the escalated native round, and the
    retrieval fallback. Each redacts, so each *could* have announced itself.
    Pinned here rather than in ``test_redaction.py`` because what is new is
    these paths, not the notice.
    """

    @pytest.mark.asyncio
    async def test_one_notice_covers_every_send_in_an_escalated_turn(
        self, text_mode, tool_mode_not_chosen
    ):
        import io

        from aorta.chat import redaction

        redaction.reset_session_notice()
        stderr = io.StringIO()

        async def plain_invoke(messages, **_kwargs):
            joined = " ".join(str(getattr(m, "content", "")) for m in messages)
            # Empty on the text protocol, fine on the tool-free fallback.
            return _dead_end_reply() if "ACTION:" in joined else AIMessage(content="ok")

        plain = MagicMock()
        plain.ainvoke = AsyncMock(side_effect=plain_invoke)
        bound = MagicMock()
        bound.ainvoke = AsyncMock(return_value=_dead_end_reply())
        plain.bind_tools = MagicMock(return_value=bound)
        state = _state("find mitigations in /home/cust7/secret/run.log")
        state["retrieved_context"] = "### /home/cust7/secret/run.log\n```\nx\n```"

        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch.object(redaction, "_notice_stream", lambda: stderr),
        ):
            await act_node(state)

        # The turn really did make the extra calls this test is about.
        assert plain.ainvoke.await_count + bound.ainvoke.await_count >= 3
        assert stderr.getvalue().count("aorta chat: redacted") == 1


class TestTheGiveUpLogDoesNotBlameTheRoundBudget:
    """The line an operator reads has to name the limit that was actually hit.

    A native loop that gathered results and *then* went quiet fell through to
    the budget message -- "hit its N-round budget with the model still calling
    tools" -- when neither half was true. It sent the reader to MAX_ACT_ROUNDS,
    the one knob that would not have helped.
    """

    @pytest.mark.asyncio
    async def test_a_loop_that_went_quiet_after_a_tool_call_says_so(
        self, native_mode, caplog
    ):
        plain = MagicMock()
        bound = MagicMock()
        bound.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(
                    content="", tool_calls=[_tool_call("list_files", {"path": "."})]
                ),
                AIMessage(content=""),
                AIMessage(content=""),
            ]
        )
        plain.ainvoke = AsyncMock(return_value=AIMessage(content="Final answer."))
        plain.bind_tools = MagicMock(return_value=bound)
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
            caplog.at_level(logging.WARNING),
        ):
            result = await act_node(_state())
        assert "gave up after" in caplog.text
        assert "tool result(s) already gathered" in caplog.text
        assert "round budget was not the limit" in caplog.text
        assert "still calling tools" not in caplog.text
        # The synthesis still runs -- only the log line was wrong.
        assert result["messages"][0].content == "Final answer."

    @pytest.mark.asyncio
    async def test_a_loop_that_really_ran_out_of_rounds_still_says_that(
        self, native_mode, caplog
    ):
        """The message this fix must not take away from the case it belongs to."""
        calls = [
            AIMessage(content="", tool_calls=[_tool_call("list_files", {"path": f"{i}"})])
            for i in range(12)
        ]
        plain, _bound = _fake_llm(calls, final_text="Final answer.")
        with (
            patch("aorta.chat.graph.nodes._get_llm", return_value=plain),
            patch("aorta.chat.graph.nodes._execute_tool", return_value="a.py"),
            caplog.at_level(logging.WARNING),
        ):
            await act_node(_state())
        assert "still calling tools" in caplog.text
        assert "Raise MAX_ACT_ROUNDS" in caplog.text
        assert "gave up after" not in caplog.text


class TestTheDocumentedCallCeilingsMatchTheCaps:
    """The call ceilings in `providers.md` are derived, not observed.

    Every figure on that page is a sum of five caps -- `_MAX_UNPRODUCTIVE_ROUNDS`,
    `_MAX_ESCALATED_ROUNDS`, `max_act_rounds`, `max_act_rounds_search` and
    `max_retry_iterations`. Nothing stops someone raising one of those and
    leaving the prose behind, and a stale spend figure is the kind of error a
    reader cannot catch: it reads like a measurement.

    The page previously said only that the worst case was "the normal budget,
    not double it", which was true of the failure path and wrong by roughly
    half for a productive escalation -- 6 calls against 13. So the numbers are
    now stated per case, and recomputed here from the caps rather than
    hard-coded, which is what makes this a drift guard rather than a second
    copy of the same claim.
    """

    PAGE = "docs/chat/providers.md"

    def _page(self) -> str:
        from pathlib import Path

        return (Path(__file__).resolve().parents[2] / self.PAGE).read_text(
            encoding="utf-8"
        )

    @staticmethod
    def _ceilings() -> dict[str, int]:
        """Recompute the four figures the way the run was measured.

        Defaults, deliberately: the page quotes the shipped configuration, so a
        settings object mutated by another test would make this pass or fail on
        someone else's fixture.
        """
        from aorta.chat.config import Settings

        caps = Settings()
        # router + plan, then the text rounds that buy the diagnosis.
        prefix = 2 + nodes._MAX_UNPRODUCTIVE_ROUNDS
        search = caps.max_act_rounds_search
        return {
            # ... one escalated native round, then the retrieval fallback. No
            # critic call: `command_output` is empty on this path, so it
            # short-circuits and the graph ends.
            "silent": prefix + nodes._MAX_ESCALATED_ROUNDS + 1,
            # ... the full native budget, a synthesis call, and the critic's
            # one validation call. `act` always flows to `critic`, so omitting
            # it would make these act-loop subtotals rather than turn costs.
            "search": prefix + search + 1 + 1,
            "other": prefix + caps.max_act_rounds + 1 + 1,
            # Passes after the first are native from the start, so they pay no
            # text rounds; the critic costs one call per pass.
            "turn": (
                2
                + (nodes._MAX_UNPRODUCTIVE_ROUNDS + search + 1)
                + (caps.max_retry_iterations - 1) * (search + 1)
                + caps.max_retry_iterations
            ),
            # One act pass with no escalation, quoted by the page's own
            # "What a question costs" table.
            "one_pass": 2 + search + 1 + 1,
            # The same turn on a query that never escalates, which is the
            # figure the call counter's own docstring quotes.
            "turn_unescalated": (
                2
                + caps.max_retry_iterations * (search + 1)
                + caps.max_retry_iterations
            ),
        }

    def test_the_caps_still_produce_the_numbers_measured(self):
        """The arithmetic itself, pinned against the run that produced it.

        Measured by driving the graph with a counting double: 6 for a turn
        silent on both protocols, 14 for a productive escalation the critic
        accepts on a search query, 11 elsewhere, 34 for one it rejects every
        pass, and 32 for that same rejected turn once the protocol has already
        moved. If a cap moves these change together and the assertions below
        re-point at the new figures; if the *arithmetic* is what someone
        changes, this is the test that objects.
        """
        assert self._ceilings() == {
            "silent": 6,
            "search": 14,
            "other": 11,
            "turn": 34,
            "one_pass": 12,
            "turn_unescalated": 32,
        }

    def test_the_critic_pass_is_counted_in_the_productive_figures(self):
        """Pinned separately because leaving it out is the mistake made here.

        `act` has an unconditional edge to `critic`, and a productive turn
        gives the critic a non-empty `command_output` to validate -- so it
        spends a call. The first version of these figures stopped at the act
        loop and still called the result a turn cost, which understated an
        accepted turn by exactly one. Asserted as a difference so it cannot be
        satisfied by two independently-wrong numbers.
        """
        from aorta.chat.config import Settings

        caps = Settings()
        ceilings = self._ceilings()
        act_loop_only = 2 + nodes._MAX_UNPRODUCTIVE_ROUNDS + caps.max_act_rounds_search + 1
        assert ceilings["search"] - act_loop_only == 1

    def test_the_page_states_each_ceiling(self):
        page = self._page()
        for case in (
            "silent",
            "search",
            "other",
            "turn",
            "one_pass",
            "turn_unescalated",
        ):
            value = self._ceilings()[case]
            assert f"**{value}**" in page, (
                f"providers.md no longer states the {case} ceiling of {value}; "
                "the caps moved and the prose did not follow"
            )

    def test_the_call_counter_docstring_states_its_own_ceilings(self):
        """`callcount.py` is the module whose whole job is cost visibility.

        It carried the same defect independently, and worse: "roughly fifteen
        in the worst case", which came from counting the critic retries as
        three extra calls rather than three extra act loops. A wrong ceiling is
        least affordable in the file that exists to tell an operator what a
        query will cost, so its two figures are pinned here as well rather than
        left as a second uncovered copy.
        """
        from aorta.chat.inference import callcount

        doc = callcount.__doc__ or ""
        ceilings = self._ceilings()
        for case in ("turn", "turn_unescalated"):
            assert str(ceilings[case]) in doc, (
                f"callcount.py no longer states the {case} ceiling of "
                f"{ceilings[case]}"
            )
        assert "roughly fifteen in the worst case" not in doc

    def test_the_page_does_not_keep_the_old_undifferentiated_claim(self):
        """The wording that made one case's figure read as both.

        Asserted as an absence because the correction was to *split* a claim,
        and a split is the one edit a positive assertion cannot detect: both
        numbers can be present while the sentence that conflated them survives
        alongside them.
        """
        page = self._page()
        assert "the normal budget, not double it" not in page
        # The same claim in the page's older cost section, which reached "past
        # forty" from the same miscount -- assuming `max_retry_iterations`
        # hand-backs rather than passes, so four act passes instead of three.
        # Correcting one section and not the other left the page holding two
        # incompatible cost models, which is worse than one wrong number.
        assert "past forty" not in page
        assert "up to `max_retry_iterations` times" not in page
