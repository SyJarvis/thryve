"""Tests for the agent subsystem (using mocks – no real LLM calls)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from thryve.agent.loop import AgentLoop
from thryve.agent.models import LoopConfig, StopReason
from thryve.context.models import ChatResponse, FinishReason, Message, ToolCall


def _make_mock_llm(responses: list[ChatResponse]) -> MagicMock:
    """Return a mock ProviderAdapter that yields *responses* in order."""
    llm = MagicMock()
    llm.chat = AsyncMock(side_effect=responses)
    llm.bind_tools = MagicMock(return_value=llm)
    return llm


class TestAgentLoop:
    @pytest.mark.asyncio
    async def test_simple_completion(self):
        """LLM responds with text and no tool calls – loop completes immediately."""
        llm = _make_mock_llm([
            ChatResponse(content="Done!", finish_reason=FinishReason.STOP),
        ])

        loop = AgentLoop(llm, tools=[], config=LoopConfig(max_turns=5))
        messages = [Message(role="user", content="hello")]
        result = await loop.execute(messages)

        assert result.stop_reason == StopReason.COMPLETED
        assert result.final_response == "Done!"
        assert len(result.steps) == 1

    @pytest.mark.asyncio
    async def test_tool_call_then_completion(self):
        """LLM calls a tool, gets result, then completes."""
        from thryve.tools.models import Tool, ToolParameter

        def add(a: int, b: int) -> int:
            return a + b

        tool = Tool(
            name="add",
            description="Add two numbers",
            parameters=[
                ToolParameter("a", "integer"),
                ToolParameter("b", "integer"),
            ],
            handler=add,
        )

        llm = _make_mock_llm([
            ChatResponse(
                content="",
                tool_calls=[ToolCall(id="tc_1", name="add", arguments={"a": 3, "b": 4})],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            ChatResponse(content="The answer is 7.", finish_reason=FinishReason.STOP),
        ])

        loop = AgentLoop(llm, tools=[tool], config=LoopConfig(max_turns=5))
        messages = [Message(role="user", content="What is 3 + 4?")]
        result = await loop.execute(messages)

        assert result.stop_reason == StopReason.COMPLETED
        assert "7" in result.final_response
        assert len(result.steps) == 2

    @pytest.mark.asyncio
    async def test_max_turns_reached(self):
        """Loop should stop when max turns is hit."""
        from thryve.tools.models import Tool

        llm = _make_mock_llm([
            ChatResponse(
                content="",
                tool_calls=[ToolCall(id=f"tc_{i}", name="do", arguments={"x": i})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
            for i in range(10)
        ])

        t = Tool(name="do", description="do something", handler=lambda x: x)
        loop = AgentLoop(llm, tools=[t], config=LoopConfig(max_turns=3))
        messages = [Message(role="user", content="go")]
        result = await loop.execute(messages)

        assert result.stop_reason == StopReason.MAX_TURNS
        assert len(result.steps) == 3

    @pytest.mark.asyncio
    async def test_doom_loop_detection(self):
        """Loop detects repeated identical tool calls."""
        from thryve.tools.models import Tool

        t = Tool(name="fetch", description="fetch", handler=lambda url: "data")
        same_tc = ToolCall(id="tc_x", name="fetch", arguments={"url": "http://example.com"})
        llm = _make_mock_llm([
            ChatResponse(content="", tool_calls=[same_tc], finish_reason=FinishReason.TOOL_CALLS),
            ChatResponse(content="", tool_calls=[same_tc], finish_reason=FinishReason.TOOL_CALLS),
            ChatResponse(content="", tool_calls=[same_tc], finish_reason=FinishReason.TOOL_CALLS),
            ChatResponse(content="", tool_calls=[same_tc], finish_reason=FinishReason.TOOL_CALLS),
        ])

        loop = AgentLoop(llm, tools=[t], config=LoopConfig(max_turns=10, loop_detection_window=3))
        messages = [Message(role="user", content="keep going")]
        result = await loop.execute(messages)

        assert result.stop_reason == StopReason.LOOP_DETECTED
