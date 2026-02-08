"""Tests for core data models."""

from thryve.core.context.models import (
    BackendInfo,
    ChatResponse,
    FinishReason,
    ImagePart,
    Message,
    TextPart,
    ToolCall,
    ToolResult,
    UsageInfo,
)


class TestMessage:
    def test_plain_text_message(self):
        msg = Message(role="user", content="Hello")
        assert msg.text == "Hello"
        assert msg.role == "user"

    def test_multimodal_message(self):
        msg = Message(
            role="user",
            content=[
                TextPart(text="Look at this image:"),
                ImagePart(data="https://example.com/img.png"),
            ],
        )
        assert msg.text == "Look at this image:[image]"

    def test_tool_call_message(self):
        tc = ToolCall(id="tc_1", name="search", arguments={"query": "test"})
        msg = Message(role="assistant", content="", tool_calls=[tc])
        assert msg.tool_calls is not None
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].name == "search"

    def test_tool_result_message(self):
        msg = Message(role="tool", content="result data", tool_call_id="tc_1")
        assert msg.tool_call_id == "tc_1"


class TestChatResponse:
    def test_basic_response(self):
        resp = ChatResponse(content="Hello!")
        assert resp.content == "Hello!"
        assert resp.tool_calls is None
        assert resp.finish_reason == FinishReason.STOP

    def test_response_with_tools(self):
        tc = ToolCall(id="tc_1", name="calc", arguments={"x": 1})
        resp = ChatResponse(
            content="",
            tool_calls=[tc],
            finish_reason=FinishReason.TOOL_CALLS,
        )
        assert resp.tool_calls is not None
        assert resp.finish_reason == FinishReason.TOOL_CALLS


class TestBackendInfo:
    def test_info(self):
        info = BackendInfo(provider="openai", model="gpt-4o-mini", supports_tools=True)
        assert info.provider == "openai"
        assert info.supports_tools is True
        assert info.supports_vision is False


class TestToolResult:
    def test_success(self):
        tr = ToolResult(tool_call_id="tc_1", success=True, content="42")
        assert tr.success
        assert tr.content == "42"

    def test_failure(self):
        tr = ToolResult(tool_call_id="tc_1", success=False, error="boom")
        assert not tr.success
        assert tr.error == "boom"
