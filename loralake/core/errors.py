from enum import IntEnum


class ExitCode(IntEnum):
    OK = 0
    FAILED = 1
    PARTLY_FAILED = 2
    INTERRUPTED = 130


class LoralakeError(Exception):
    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


class CommandError(LoralakeError):
    pass


class Cancelled(Exception):
    pass
