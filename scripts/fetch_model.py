"""Compatibility entry point; external checkpoint downloads are disabled."""
from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="tùy chọn cũ, hiện bị vô hiệu hóa")
    parser.add_argument("--dry-run", action="store_true", help="tùy chọn cũ, hiện bị vô hiệu hóa")
    parser.parse_args(argv)
    parser.error(
        "Tải checkpoint từ mạng đã bị vô hiệu hóa. Hãy tự cung cấp model local; "
        "xem models/README.md để biết đường dẫn và yêu cầu kiểm tra."
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
