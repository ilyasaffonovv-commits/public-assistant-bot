import unittest

from ddgs.exceptions import DDGSException, RatelimitException

from assistant import websearch


def _raises(exc: Exception):
    def fn() -> list:
        raise exc
    return fn


class RunTest(unittest.IsolatedAsyncioTestCase):
    async def test_nothing_found_is_an_empty_list_not_a_failure(self) -> None:
        self.assertEqual(await websearch._run(_raises(DDGSException("No results found."))), [])

    async def test_real_failures_still_raise(self) -> None:
        for exc in (RatelimitException("429 Too Many Requests"), DDGSException("boom"), RuntimeError("x")):
            with self.subTest(exc=exc), self.assertRaises(websearch.SearchError):
                await websearch._run(_raises(exc))

    async def test_results_pass_through(self) -> None:
        self.assertEqual(await websearch._run(lambda: [{"title": "a"}]), [{"title": "a"}])


if __name__ == "__main__":
    unittest.main()
