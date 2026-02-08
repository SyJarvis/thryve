"""Tests for the graph/DAG workflow subsystem."""

import asyncio

import pytest

from thryve.core.graph.graph import Graph
from thryve.core.graph.node import FunctionNode


class TestGraph:
    def test_topological_sort_linear(self):
        g = Graph()
        a = FunctionNode("a", func=lambda i: "a")
        b = FunctionNode("b", func=lambda i: "b")
        c = FunctionNode("c", func=lambda i: "c")
        g.chain(a, b, c)

        order = g.topological_sort()
        assert order == ["a", "b", "c"]

    def test_topological_sort_diamond(self):
        """
        A → B
        A → C
        B → D
        C → D
        """
        g = Graph()
        for name in "ABCD":
            g.add_node(FunctionNode(name, func=lambda i, n=name: n))
        g.add_edge("A", "B")
        g.add_edge("A", "C")
        g.add_edge("B", "D")
        g.add_edge("C", "D")

        order = g.topological_sort()
        assert order.index("A") < order.index("B")
        assert order.index("A") < order.index("C")
        assert order.index("B") < order.index("D")
        assert order.index("C") < order.index("D")

    def test_cycle_detection(self):
        g = Graph()
        a = FunctionNode("a", func=lambda i: None)
        b = FunctionNode("b", func=lambda i: None)
        g.add_node(a).add_node(b)
        g.add_edge("a", "b").add_edge("b", "a")

        with pytest.raises(ValueError, match="cycle"):
            g.topological_sort()

    def test_execution_layers(self):
        g = Graph()
        for name in "ABCD":
            g.add_node(FunctionNode(name, func=lambda i, n=name: n))
        g.add_edge("A", "B")
        g.add_edge("A", "C")
        g.add_edge("B", "D")
        g.add_edge("C", "D")

        layers = g.get_execution_layers()
        assert layers[0] == ["A"]
        assert set(layers[1]) == {"B", "C"}
        assert layers[2] == ["D"]


class TestGraphExecution:
    def test_simple_chain_execution(self):
        async def step1(inputs):
            return inputs.get("x", 0) + 1

        async def step2(inputs):
            return inputs.get("step1", 0) * 2

        g = Graph()
        g.chain(
            FunctionNode("step1", func=step1),
            FunctionNode("step2", func=step2),
        )

        results = asyncio.get_event_loop().run_until_complete(
            g.execute({"x": 10})
        )

        assert results["step1"] == 11
        assert results["step2"] == 22

    def test_parallel_execution(self):
        """Nodes B and C should both receive A's output."""

        async def a(inputs):
            return 5

        async def b(inputs):
            return inputs.get("A", 0) + 10

        async def c(inputs):
            return inputs.get("A", 0) + 20

        async def d(inputs):
            return inputs.get("B", 0) + inputs.get("C", 0)

        g = Graph()
        for name, fn in [("A", a), ("B", b), ("C", c), ("D", d)]:
            g.add_node(FunctionNode(name, func=fn))
        g.add_edge("A", "B")
        g.add_edge("A", "C")
        g.add_edge("B", "D")
        g.add_edge("C", "D")

        results = asyncio.get_event_loop().run_until_complete(
            g.execute({})
        )

        assert results["A"] == 5
        assert results["B"] == 15
        assert results["C"] == 25
        assert results["D"] == 40
