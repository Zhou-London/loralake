import json
from typing import cast


def parse_json[Shape](text: str | bytes, shape: type[Shape]) -> Shape:
    return cast(Shape, json.loads(text))
