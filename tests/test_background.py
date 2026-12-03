import threading

from loralake.core.background import BackgroundQueue


def test_items_are_handled_in_order_on_another_thread() -> None:
    handled: list[tuple[int, bool]] = []
    main_thread = threading.current_thread()
    queue: BackgroundQueue[int] = BackgroundQueue(
        "test", lambda item: handled.append((item, threading.current_thread() is main_thread)))
    for item in range(5):
        queue.put(item)
    queue.wait_until_idle()
    assert handled == [(item, False) for item in range(5)]
    assert not queue.is_busy


def test_keeping_only_the_latest_drops_items_superseded_while_busy() -> None:
    first_started, may_finish = threading.Event(), threading.Event()
    handled: list[str] = []

    def handle(item: str) -> None:
        handled.append(item)
        first_started.set()
        may_finish.wait(timeout=5)

    queue: BackgroundQueue[str] = BackgroundQueue("test", handle, keep_only_latest=True)
    queue.put("first")
    first_started.wait(timeout=5)
    queue.put("superseded")
    queue.put("latest")
    may_finish.set()
    queue.wait_until_idle()
    assert handled == ["first", "latest"]


def test_discarded_items_are_never_handled() -> None:
    started, may_finish = threading.Event(), threading.Event()
    handled: list[str] = []

    def handle(item: str) -> None:
        handled.append(item)
        started.set()
        may_finish.wait(timeout=5)

    queue: BackgroundQueue[str] = BackgroundQueue("test", handle)
    queue.put("running")
    started.wait(timeout=5)
    queue.put("pending")
    queue.discard_pending()
    may_finish.set()
    queue.wait_until_idle()
    assert handled == ["running"]
