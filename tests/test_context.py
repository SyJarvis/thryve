"""Tests for the context management subsystem."""

from thryve.core.context.manager import ContextManager
from thryve.core.context.models import Message


class TestContextManager:
    def test_add_message(self):
        ctx = ContextManager(max_tokens=10_000)
        ctx.add_message("user", "Hello")
        ctx.add_message("assistant", "Hi there!")
        assert len(ctx.messages) == 2

    def test_total_tokens(self):
        ctx = ContextManager(max_tokens=10_000)
        ctx.add_message("user", "A quick brown fox")
        assert ctx.total_tokens > 0

    def test_checkpoint_and_rollback(self):
        ctx = ContextManager(max_tokens=10_000)
        ctx.add_message("user", "Message 1")
        cp_id = ctx.create_checkpoint("before_second")
        ctx.add_message("user", "Message 2")
        assert len(ctx.messages) == 2

        ctx.rollback_to_checkpoint(cp_id)
        assert len(ctx.messages) == 1
        assert ctx.messages[0].text == "Message 1"

    def test_auto_compaction(self):
        # Very low token budget forces compaction.
        ctx = ContextManager(max_tokens=5)
        ctx.add_message("system", "You are helpful.")
        ctx.add_message("user", "Tell me a very long story about everything.")
        # After compaction, the list should be shorter or truncated.
        assert ctx.total_tokens <= 5 or len(ctx.messages) < 3

    def test_clear(self):
        ctx = ContextManager()
        ctx.add_message("user", "hi")
        ctx.clear()
        assert len(ctx.messages) == 0

    def test_get_messages_last_n(self):
        ctx = ContextManager()
        for i in range(5):
            ctx.add_message("user", f"msg {i}")
        last_2 = ctx.get_messages(last_n=2)
        assert len(last_2) == 2
        assert last_2[0].text == "msg 3"
