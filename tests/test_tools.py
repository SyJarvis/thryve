"""Tests for the tool subsystem."""

import asyncio

from thryve.core.context.models import ToolCall
from thryve.core.tools.executor import ToolExecutor
from thryve.core.tools.models import Tool, ToolParameter, tool
from thryve.core.tools.registry import ToolRegistry


class TestToolModel:
    def test_to_openai_format(self):
        t = Tool(
            name="add",
            description="Add two numbers",
            parameters=[
                ToolParameter(name="a", type="number", description="First number"),
                ToolParameter(name="b", type="number", description="Second number"),
            ],
        )
        fmt = t.to_openai_format()
        assert fmt["type"] == "function"
        assert fmt["function"]["name"] == "add"
        schema = fmt["function"]["parameters"]
        assert "a" in schema["properties"]
        assert "b" in schema["properties"]
        assert schema["required"] == ["a", "b"]

    def test_to_anthropic_format(self):
        t = Tool(
            name="search",
            description="Search the web",
            parameters=[
                ToolParameter(name="query", type="string", required=True),
            ],
        )
        fmt = t.to_anthropic_format()
        assert fmt["name"] == "search"
        assert "input_schema" in fmt


class TestToolDecorator:
    def test_basic_decorator(self):
        @tool()
        def greet(name: str) -> str:
            """Say hello."""
            return f"Hello, {name}"

        assert isinstance(greet, Tool)
        assert greet.name == "greet"
        assert greet.description == "Say hello."
        assert len(greet.parameters) == 1
        assert greet.parameters[0].name == "name"
        assert greet.parameters[0].required is True

    def test_decorator_with_defaults(self):
        @tool(name="my_search", description="Custom search")
        def search(query: str, limit: int = 10) -> str:
            """Original docstring."""
            return query

        assert search.name == "my_search"
        assert search.description == "Custom search"
        assert len(search.parameters) == 2
        assert search.parameters[1].required is False


class TestToolRegistry:
    def test_register_and_get(self):
        reg = ToolRegistry()
        t = Tool(name="test", description="t")
        reg.register(t)
        assert reg.get("test") is t
        assert "test" in reg

    def test_from_tools(self):
        tools = [Tool(name=f"t{i}", description="x") for i in range(3)]
        reg = ToolRegistry.from_tools(tools)
        assert len(reg) == 3

    def test_list_tools(self):
        reg = ToolRegistry()
        reg.register(Tool(name="a", description="a"))
        reg.register(Tool(name="b", description="b"))
        assert len(reg.list_tools()) == 2


class TestToolExecutor:
    def test_execute_sync_handler(self):
        def add(a: int, b: int) -> int:
            return a + b

        t = Tool(name="add", description="add", handler=add)
        reg = ToolRegistry.from_tools([t])
        executor = ToolExecutor(reg)

        tc = ToolCall(id="tc1", name="add", arguments={"a": 3, "b": 4})
        result = asyncio.get_event_loop().run_until_complete(executor.execute(tc))
        assert result.success
        assert result.content == "7"

    def test_execute_async_handler(self):
        async def multiply(a: int, b: int) -> int:
            return a * b

        t = Tool(name="multiply", description="multiply", handler=multiply)
        reg = ToolRegistry.from_tools([t])
        executor = ToolExecutor(reg)

        tc = ToolCall(id="tc2", name="multiply", arguments={"a": 5, "b": 6})
        result = asyncio.get_event_loop().run_until_complete(executor.execute(tc))
        assert result.success
        assert result.content == "30"

    def test_execute_missing_tool(self):
        reg = ToolRegistry()
        executor = ToolExecutor(reg)
        tc = ToolCall(id="tc3", name="nonexistent", arguments={})
        result = asyncio.get_event_loop().run_until_complete(executor.execute(tc))
        assert not result.success
        assert "not registered" in result.error

    def test_execute_handler_error(self):
        def broken() -> None:
            raise ValueError("oops")

        t = Tool(name="broken", description="broken", handler=broken)
        reg = ToolRegistry.from_tools([t])
        executor = ToolExecutor(reg)

        tc = ToolCall(id="tc4", name="broken", arguments={})
        result = asyncio.get_event_loop().run_until_complete(executor.execute(tc))
        assert not result.success
        assert "oops" in result.error
