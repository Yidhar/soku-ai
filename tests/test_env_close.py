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


def test_sigkill_after_a_finished_match_is_a_warning(capsys):
    env = _env(lambda timeout: -9)                  # Wine killed the exiting game: every frame is already in
    env.close()
    assert "exited with -9 after its match ended" in capsys.readouterr().err
    env = _env(lambda timeout: -9)
    env.current = w.Frame(9, 0, (w.Fighter(), w.Fighter()), p1_wins=1)      # mid-match: a real failure
    with pytest.raises(RuntimeError, match="unclean game exit: -9"):
        env.close()


def test_sigkill_of_a_match_abandoned_at_shutdown_is_a_warning(capsys):
    # end of a training run (rollout.close_slot): the unfinished match is dropped on purpose - nothing is lost
    env = _env(lambda timeout: -9)
    env.current = w.Frame(9, 0, (w.Fighter(), w.Fighter()), p1_wins=1)
    stack = env.stack
    env.close(abandon=True)
    assert stack.closed == 1 and "abandoned at shutdown" in capsys.readouterr().err
    env = _env(lambda timeout: 3)                   # any other code still fails, abandoned or not
    env.current = w.Frame(9, 0, (w.Fighter(), w.Fighter()), p1_wins=1)
    with pytest.raises(RuntimeError, match="unclean game exit: 3"):
        env.close(abandon=True)


def test_close_slot_abandons_and_the_failure_path_stays_strict(monkeypatch):
    from soku_ai import rollout
    seen = []
    fake = type("E", (), {"close": lambda self, abandon=False: seen.append(abandon)})()
    class _Any:                                   # the sampler's trackers etc. (only reset() is called)
        def __getattr__(self, k):
            return lambda *a, **kw: None

    class _S(rollout.Sampler):
        def __getattr__(self, k):
            return _Any()

    s = _S.__new__(_S)
    s.env, s._clear_standby = fake, lambda: None
    monkeypatch.setattr(rollout, "_get_sampler", lambda: s)
    rollout.close_slot()
    s.env = fake
    s.close()
    assert seen == [True, False]
