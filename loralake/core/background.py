import threading
from collections import deque
from collections.abc import Callable


class BackgroundQueue[Item]:
    def __init__(self, thread_name: str, handle: Callable[[Item], None], keep_only_latest: bool = False) -> None:
        self._thread_name = thread_name
        self._handle = handle
        self._pending: deque[Item] = deque(maxlen=1 if keep_only_latest else None)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._thread is not None

    def put(self, item: Item) -> None:
        with self._lock:
            self._pending.append(item)
            if self._thread is None:
                self._thread = threading.Thread(target=self._drain, name=self._thread_name, daemon=True)
                self._thread.start()

    def discard_pending(self) -> None:
        with self._lock:
            self._pending.clear()

    def wait_until_idle(self) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join()

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._thread = None
                    return
                item = self._pending.popleft()
            self._handle(item)
