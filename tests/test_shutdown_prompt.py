"""Interactive server shutdown: Ctrl+C requires a simple confirmation."""
import builtins
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from app import serve_with_interrupt_prompt


class FakeServer:
    def __init__(self, always_interrupt=False):
        self.calls = 0
        self.always_interrupt = always_interrupt

    def serve_forever(self):
        self.calls += 1
        if self.always_interrupt or self.calls == 1:
            raise KeyboardInterrupt


@pytest.mark.parametrize("answer", ["y", "Y", "yes", ""])
def test_interrupt_accepts_yes_or_blank(answer, monkeypatch):
    server = FakeServer()
    prompts = []
    monkeypatch.setattr(builtins, "input",
                        lambda prompt: prompts.append(prompt) or answer)
    serve_with_interrupt_prompt(server)
    assert server.calls == 1
    assert len(prompts) == 1 and "[Y/n]" in prompts[0]


def test_no_resumes_and_next_interrupt_can_stop(monkeypatch):
    server = FakeServer(always_interrupt=True)
    answers = iter(["n", "y"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))
    serve_with_interrupt_prompt(server)
    assert server.calls == 2


def test_eof_during_prompt_stops_instead_of_trapping_terminal(monkeypatch):
    server = FakeServer()
    def no_input(prompt):
        raise EOFError
    monkeypatch.setattr(builtins, "input", no_input)
    serve_with_interrupt_prompt(server)
    assert server.calls == 1


def test_two_servers_cannot_share_one_live_port():
    # Windows SO_REUSEADDR used to allow two LIVE listeners, not just reuse
    # after close. This test prevents mixed-version HTTP responses.
    import app
    first = app.Server(("127.0.0.1", 0), app.Handler)
    try:
        with pytest.raises(OSError):
            second = app.Server(("127.0.0.1", first.server_address[1]), app.Handler)
            second.server_close()
    finally:
        first.server_close()


def test_static_modules_and_api_are_never_cached():
    """A restart must not combine cached old JS with a newly settled world.

    In particular, pre-0.4.3 scene3d.js turns Astraia's zero-radius startup
    placeholder into a permanent 0.00117x sphere when mixed with a new main.js.
    """
    import threading
    import urllib.request
    import app
    server = app.Server(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        for path in ("/js/scene3d.js", "/js/main.js", "/api/star/status"):
            with urllib.request.urlopen(base + path, timeout=10) as response:
                assert response.headers["Cache-Control"] == "no-store", path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
