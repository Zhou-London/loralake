from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn
from rich.prompt import Confirm
from rich.text import Text

from .errors import Cancelled, LoralakeError

console = Console()


def print_error(error: LoralakeError) -> None:
    console.print(Text(str(error), style="red"))
    if error.hint:
        console.print(Text(error.hint, style="dim"))


def confirm(prompt: str) -> bool:
    try:
        return Confirm.ask(prompt, console=console)
    except EOFError:
        return False


def confirm_or_cancel(prompt: str, assume_yes: bool) -> None:
    if not assume_yes and not confirm(prompt):
        raise Cancelled


def byte_progress() -> Progress:
    return Progress(TextColumn("[bold]{task.description}"), BarColumn(), DownloadColumn(), TransferSpeedColumn(),
                    TimeRemainingColumn(), console=console)
