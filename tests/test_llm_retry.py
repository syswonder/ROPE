from src import llm_retry


class APIConnectionError(Exception):
    pass


class APIStatusError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code


def test_retry_cooldown_triggers_after_connection_error_threshold(monkeypatch):
    now = [100.0]
    sleeps = []
    messages = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(llm_retry.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(llm_retry.time, "sleep", fake_sleep)
    monkeypatch.setattr(llm_retry, "log_retry", messages.append)

    cooldown = llm_retry.RetryCooldown(
        threshold=2,
        window_seconds=60.0,
        cooldown_seconds=30.0,
    )

    cooldown.record_error(APIConnectionError("connection"), label="test")
    cooldown.record_error(APIConnectionError("connection"), label="test")
    cooldown.wait_if_needed(label="test")

    assert sleeps == [30.0]
    assert any("global cooldown 30.0s" in message for message in messages)
    assert sum("cooling down" in message for message in messages) == 1


def test_retry_cooldown_does_not_extend_while_cooling_down(monkeypatch):
    now = [100.0]
    messages = []

    monkeypatch.setattr(llm_retry.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(llm_retry, "log_retry", messages.append)

    cooldown = llm_retry.RetryCooldown(
        threshold=2,
        window_seconds=60.0,
        cooldown_seconds=30.0,
    )

    cooldown.record_error(APIConnectionError("connection"), label="test")
    cooldown.record_error(APIConnectionError("connection"), label="test")
    cooldown.record_error(APIConnectionError("connection"), label="test")
    cooldown.record_error(APIConnectionError("connection"), label="test")

    assert sum("global cooldown" in message for message in messages) == 1


def test_retry_cooldown_logs_wait_once_per_cooldown(monkeypatch):
    now = [100.0]
    sleeps = []
    messages = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(llm_retry.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(llm_retry.time, "sleep", fake_sleep)
    monkeypatch.setattr(llm_retry, "log_retry", messages.append)

    cooldown = llm_retry.RetryCooldown(
        threshold=2,
        window_seconds=60.0,
        cooldown_seconds=30.0,
    )

    cooldown.record_error(APIConnectionError("connection"), label="test")
    cooldown.record_error(APIConnectionError("connection"), label="test")
    cooldown.wait_if_needed(label="test")
    cooldown.wait_if_needed(label="test")

    assert sum("cooling down" in message for message in messages) == 1


def test_retry_cooldown_ignores_non_connection_errors(monkeypatch):
    sleeps = []

    monkeypatch.setattr(llm_retry.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(llm_retry.time, "sleep", sleeps.append)

    cooldown = llm_retry.RetryCooldown(
        threshold=1,
        window_seconds=60.0,
        cooldown_seconds=30.0,
    )

    cooldown.record_error(ValueError("bad output"), label="test")
    cooldown.wait_if_needed(label="test")

    assert sleeps == []


def test_retry_cooldown_treats_rate_limits_and_server_errors_as_transient(monkeypatch):
    now = [100.0]
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(llm_retry.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(llm_retry.time, "sleep", fake_sleep)
    monkeypatch.setattr(llm_retry, "log_retry", lambda _message: None)

    for status_code in (429, 503):
        cooldown = llm_retry.RetryCooldown(
            threshold=1,
            window_seconds=60.0,
            cooldown_seconds=30.0,
        )
        cooldown.record_error(APIStatusError(status_code), label="test")
        cooldown.wait_if_needed(label="test")

    assert sleeps == [30.0, 30.0]
