import errno
import json
import mimetypes
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .session import BadRequest, JsonObject, RequestBody, ReviewSession

DEFAULT_PORT = 8765
PORT_ATTEMPTS = 10
HOST = "127.0.0.1"
PAGE_DIR = Path(__file__).resolve().parent.parent / "review_page"
PAGE_FILE = PAGE_DIR / "index.html"
PAGE_DATA_PLACEHOLDER = "__DATA__"
STATIC_ROUTE = "/static/"
IMAGE_ROUTE = "/img/"
THUMBNAIL_ROUTE = "/thumb/"
MASK_ROUTE = "/mask/"
FINAL_IMAGE_ROUTE = "/final-img/"
FINAL_THUMBNAIL_ROUTE = "/final-thumb/"
FINAL_MASK_ROUTE = "/final-mask/"
CACHE_SECONDS = 3600


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, port: int, session: ReviewSession) -> None:
        super().__init__((HOST, port), ReviewRequestHandler)
        self.session = session
        self.actions: dict[str, Callable[[RequestBody], object]] = {
            "/api/act": session.act,
            "/api/history": session.history,
            "/api/confirm": session.confirm,
            "/api/buckets": session.set_buckets,
            "/api/compute-preview": session.compute_preview,
        }
        self.static_files = {
            file.relative_to(PAGE_DIR).as_posix(): file
            for file in PAGE_DIR.rglob("*")
            if file.is_file() and file != PAGE_FILE
        }

    @property
    def port(self) -> int:
        return self.server_port


class ReviewRequestHandler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _send(self, status: int, body: bytes, content_type: str, cacheable: bool = False) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", f"max-age={CACHE_SECONDS}" if cacheable else "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_json(self, status: int, data: JsonObject) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _send_not_found(self) -> None:
        self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def _send_file(self, file: Path | None, cacheable: bool) -> None:
        if file is None or not file.is_file():
            self._send_not_found()
            return
        content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        is_text = content_type.startswith("text/")
        self._send(
            HTTPStatus.OK,
            file.read_bytes(),
            f"{content_type}; charset=utf-8" if is_text else content_type,
            cacheable,
        )

    def _send_page(self) -> None:
        data = json.dumps(self.server.session.page_data(), ensure_ascii=False).replace("</", "<\\/")
        page = PAGE_FILE.read_text(encoding="utf-8").replace(PAGE_DATA_PLACEHOLDER, data)
        self._send(HTTPStatus.OK, page.encode(), "text/html; charset=utf-8")

    def do_GET(self) -> None:
        session = self.server.session
        path = unquote(self.path.split("?", 1)[0])
        if path == "/":
            self._send_page()
        elif path.startswith(IMAGE_ROUTE):
            self._send_file(session.image_path(path.removeprefix(IMAGE_ROUTE)), cacheable=True)
        elif path.startswith(THUMBNAIL_ROUTE):
            self._send_file(session.thumbnail_path(path.removeprefix(THUMBNAIL_ROUTE)), cacheable=True)
        elif path.startswith(MASK_ROUTE):
            self._send_file(session.mask_path(path.removeprefix(MASK_ROUTE)), cacheable=False)
        elif path.startswith(FINAL_IMAGE_ROUTE):
            self._send_file(session.final_image_path(path.removeprefix(FINAL_IMAGE_ROUTE)), cacheable=True)
        elif path.startswith(FINAL_THUMBNAIL_ROUTE):
            self._send_file(session.final_thumbnail_path(path.removeprefix(FINAL_THUMBNAIL_ROUTE)), cacheable=True)
        elif path.startswith(FINAL_MASK_ROUTE):
            self._send_file(session.final_mask_path(path.removeprefix(FINAL_MASK_ROUTE)), cacheable=False)
        elif path.startswith(STATIC_ROUTE):
            self._send_file(self.server.static_files.get(path.removeprefix(STATIC_ROUTE)), cacheable=False)
        else:
            self._send_not_found()

    def do_POST(self) -> None:
        if (action := self.server.actions.get(self.path)) is None:
            self._send_not_found()
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            if not isinstance(body, dict):
                raise BadRequest("body")
            result = action(body)
        except (ValueError, TypeError) as e:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
            return
        except OSError as e:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})
            return
        payload: JsonObject = {"ok": True}
        if isinstance(result, dict):
            payload.update(result)
        self._send_json(HTTPStatus.OK, payload)


def bind_to_first_free_port(first_port: int, session: ReviewSession) -> ReviewServer:
    last_port = first_port + PORT_ATTEMPTS - 1
    for port in range(first_port, last_port + 1):
        try:
            return ReviewServer(port, session)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
    raise OSError(errno.EADDRINUSE, f"ports {first_port}-{last_port} are in use; specify another with --port")
