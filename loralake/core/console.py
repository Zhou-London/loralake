from collections.abc import Sequence

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.prompt import Confirm
from rich.status import Status
from rich.table import Table
from rich.text import Text

from .errors import Cancelled, LoralakeError

KV_LABEL_WIDTH = 10

console = Console()


def print_error(error: LoralakeError) -> None:
    line = Text()
    line.append("error: ", style="bold red")
    line.append(str(error), style="red")
    console.print(line)
    if error.hint:
        hint(error.hint)


def print_usage_error(message: str) -> None:
    line = Text()
    line.append("error: ", style="bold red")
    line.append(message, style="red")
    console.print(line)


def ok(message: str) -> None:
    console.print(f"[green]✓[/] {message}")


def warn(message: str) -> None:
    console.print(f"[yellow]![/] [yellow]{message}[/]")


def info(message: str) -> None:
    console.print(f"[dim]{message}[/]")


def hint(message: str) -> None:
    console.print(f"[dim]hint: {message}[/]")


def section(title: str) -> None:
    console.print(f"\n[bold]{title}[/]")


def kv(label: str, value: str) -> None:
    console.print(f"[dim]{label:<{KV_LABEL_WIDTH}}[/] {value}")


def kv_table(rows: Sequence[tuple[str, str]]) -> None:
    table = Table(show_header=False, box=None, padding=(0, 2, 0, 0))
    table.add_column(style="dim", no_wrap=True)
    table.add_column(overflow="fold")
    for label, value in rows:
        table.add_row(label, value)
    console.print(table)


def status(message: str) -> Status:
    return console.status(f"[dim]{message}[/]")


def confirm(prompt: str) -> bool:
    try:
        return Confirm.ask(prompt, console=console)
    except EOFError:
        return False


def confirm_or_cancel(prompt: str, assume_yes: bool) -> None:
    if not assume_yes and not confirm(prompt):
        raise Cancelled


def byte_progress() -> Progress:
    return Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    )


def count_progress() -> Progress:
    return Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
    )
