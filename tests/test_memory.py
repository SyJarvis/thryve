"""Tests for the memory subsystem."""

import os
import tempfile

from thryve.core.memory.manager import MemoryManager


class TestMemoryManager:
    def _make_manager(self) -> tuple[MemoryManager, str]:
        tmpdir = tempfile.mkdtemp()
        db_path = os.path.join(tmpdir, "test_memory.db")
        return MemoryManager(storage_path=db_path), db_path

    def test_append_and_search(self):
        mm, _ = self._make_manager()
        mm.append_to_short_term("Python is a programming language.")
        mm.append_to_short_term("Rust is a systems programming language.")
        results = mm.search("Python", top_k=5)
        assert len(results) >= 1
        assert any("Python" in r.text for r in results)
        mm.close()

    def test_promote_to_long_term(self):
        mm, _ = self._make_manager()
        mm.promote_to_long_term("Important fact: water boils at 100°C")
        results = mm.search("water", top_k=5, source="long_term")
        assert len(results) >= 1
        mm.close()

    def test_compact_does_not_crash(self):
        mm, _ = self._make_manager()
        mm.append_to_short_term("Some old data")
        deleted = mm.compact()
        # Nothing should be deleted since data is fresh.
        assert deleted == 0
        mm.close()
