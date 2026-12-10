"""After a finished match a game that is slow to exit must be killed, not allowed to fail the whole training run."""
import subprocess

import pytest

from soku_ai import env as E
from soku_ai import protocol as w


class _Sock:
    def sendall(self, data):
        pass

    def shutdown(self, how):
        pass

    def close(self):
        pass


class _Stack:
    closed = 0

    def close(self):
        self.closed += 1


def _env(wait):
    env = E.HeadlessBattleEnv("vscom", worker=24, p1_char=18, p2_char=3)
    env.sock, env.stack = _Sock(), _Stack()
    env.current = w.Frame(9, 0, (w.Fighter(), w.Fighter()), p1_wins=2)
    env.proc = type("P", (), {"wait": staticmethod(wait), "returncode": None})()
    return env


def test_slow_game_exit_is_killed_not_fatal(capsys):
    def wait(timeout):
        raise subprocess.TimeoutExpired(["th123_rl.exe"], timeout)

    env = _env(wait)
    stack = env.stack
    env.close()                                   # no exception
    assert stack.closed == 1 and env.proc is None and env.sock is None
    assert "did not exit within 30 s" in capsys.readouterr().err


def test_unclean_exit_code_still_fails():
    env = _env(lambda timeout: 3)
    stack = env.stack
    with pytest.raises(RuntimeError, match="unclean game exit: 3"):
        env.close()
    assert stack.closed == 1                      # the owner is released either way
    assert _env(lambda timeout: 0).close() is None
