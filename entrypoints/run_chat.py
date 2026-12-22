from __future__ import annotations

import io
import sys
from pathlib import Path

# Add project root to sys.path when running from entrypoints/
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from utils.env_loader import load_dotenv_file

load_dotenv_file()

from app.chat_ui.cli import build_chat_arg_parser
from app.chat_ui.paths import get_chat_capture_dir
from app.chat_ui.web_desktop_window import launch_web_desktop
from medical.output_management import _medical_output_directories
from utils.cleanup_utils import cleanup_directories
from utils.entrypoint_checks import chat_preflight_status
from utils.entrypoint_common import run_entrypoint
from utils.icons import ICONS_DIR, create_default_icons


def run_chat_preflight(print_fn=print, auto_fix_icons: bool = False) -> int:
    required_modules, icons_count, medical_status, capture_dir = chat_preflight_status()

    print_fn("OncoVision kiểm tra trước khi mở chat")
    print_fn(f"- Capture dir: {capture_dir}")
    print_fn(f"- Icons: {icons_count} file svg")
    print_fn("- Thư viện bắt buộc: " + ", ".join(f"{name}={ok}" for name, ok in required_modules.items()))
    print_fn(f"- Model medical: config={medical_status.configured_model_path}")
    if medical_status.resolved_model_path is not None:
        print_fn(f"- Model runtime: {medical_status.resolved_model_path}")
    print_fn(f"- Model medical: chi tiết={medical_status.model_message}")
    print_fn("- Modality hỗ trợ: " + ", ".join(medical_status.analyzed_modalities))

    if not all(required_modules.values()):
        print_fn("- Trạng thái: thiếu thư viện bắt buộc, chat chưa sẵn sàng để mở GUI.")
        return 1

    if icons_count < 10:
        if auto_fix_icons:
            print_fn("- Trạng thái: thiếu icon UI, đang tự động tạo icon...")
            ICONS_DIR.mkdir(parents=True, exist_ok=True)
            create_default_icons()
            icons_count = sum(1 for _ in ICONS_DIR.iterdir() if _.is_file() and _.suffix == ".svg")
            print_fn(f"- Trạng thái: đã tạo {icons_count} icon.")
        else:
            print_fn("- Trạng thái: thiếu icon UI, chat chưa sẵn sàng để mở GUI.")
            return 1

    if not medical_status.model_ready:
        print_fn("- Trạng thái: chỉ mở được GUI, chưa có model medical để phân tích.")
        return 2

    print_fn("- Trạng thái: chat UI và luồng medical đã sẵn sàng.")
    return 0


def main() -> int:
    parser = build_chat_arg_parser("OncoVision Chat AI")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Chỉ kiểm tra nhanh thư viện, icon, output và model medical; không mở GUI.",
    )
    parser.add_argument(
        "--auto-fix-icons",
        action="store_true",
        help="Tự động tạo icon nếu thiếu khi kiểm tra.",
    )
    parser.add_argument(
        "--cleanup-output",
        action="store_true",
        help="Xóa file output chat và medical đã tạo.",
    )
    parser.add_argument(
        "--older-than-days",
        type=int,
        default=None,
        help="Chỉ xóa file cũ hơn số ngày này khi dùng với --cleanup-output.",
    )
    args = parser.parse_args()
    if getattr(args, "check_only", False):
        return run_chat_preflight(auto_fix_icons=getattr(args, "auto_fix_icons", False))
    if getattr(args, "auto_fix_icons", False):
        print("Lưu ý: --auto-fix-icons chỉ có tác dụng khi đi kèm --check-only.")
    if getattr(args, "cleanup_output", False):
        output = io.StringIO()
        output.write("=== Chat output ===\n")
        chat_summary = cleanup_directories([get_chat_capture_dir()], older_than_days=args.older_than_days)
        output.write(f"Đã xóa file chat: {chat_summary.removed_files}\n")
        output.write(f"Đã xóa thư mục rỗng: {chat_summary.removed_dirs}\n")
        output.write(f"Dung lượng giải phóng: {chat_summary.freed_bytes} bytes\n")
        output.write("\n=== Medical output ===\n")
        medical_summary = cleanup_directories(_medical_output_directories(), older_than_days=args.older_than_days)
        output.write(f"Đã xóa file medical: {medical_summary.removed_files}\n")
        output.write(f"Đã xóa thư mục rỗng: {medical_summary.removed_dirs}\n")
        output.write(f"Dung lượng giải phóng: {medical_summary.freed_bytes} bytes\n")
        sys.stdout.write(output.getvalue())
        return 0

    return launch_web_desktop(window_title="OncoVision Chat AI")


if __name__ == "__main__":
    raise SystemExit(run_entrypoint(main))
