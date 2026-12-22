# Build OncoVision thành EXE

## Yêu cầu

- Python 3.10–3.13
- Dependency: `uv sync --locked --extra dev --no-install-project`
- Dung lượng đĩa tùy Python/dependency và cache

## Build Desktop Chat App

```powershell
# Cách 1: script
.\scripts\build_exe.ps1

# Cách 2: chạy trực tiếp
python scripts/setup_build.py build_exe
```

Output nằm trong `build/` (tên thư mục phụ thuộc Python/cx_Freeze), gồm `OncoVision.exe`, thư mục `lib/` chứa dependency và các package code (`medical/`, `core/`, `entrypoints/`, `templates/`, `assets/`, `config/`).

## Chạy & kiểm tra EXE

```powershell
# Thay <python-version> bằng phiên bản Python đã dùng để build (ví dụ 3.12 hoặc 3.13)
.\build\exe.win-amd64-<python-version>\OncoVision.exe
```

- Khởi động, đăng nhập bằng tài khoản admin tạo trong bản build, kiểm tra database/output trong thư mục riêng của bản build.
- Web server nội bộ chạy port ngẫu nhiên và tự dừng khi đóng cửa sổ.
- Startup smoke test chỉ kiểm tra giao diện/server, không kiểm tra model hay inference.
- Dùng output/database cô lập; không bundle dữ liệu bệnh nhân thật vào artifact phát hành.
- Build không đóng gói model y khoa hay catalog riêng; không copy model vào thư mục build.

## Lỗi thường gặp

Các lỗi dưới đây liên quan cx_Freeze exclude nhầm module torch mà PyTorch import động lúc runtime. `scripts/setup_build.py` đã xử lý; nếu gặp lại, kiểm tra danh sách `includes`/`excludes` trong file đó.

| Lỗi | Module cần có trong `includes` |
|---|---|
| `No module named 'torch.cuda'` | `torch.cuda` |
| `No module named 'torch.distributed'` | `torch.distributed` |
| `torch.jit has no attribute 'script_if_tracing'` | `torch.jit` |
| `No module named 'torch.fx.experimental._constant_symnode'` | `torch.fx` |
| `cannot import name 'multiprocessing' from partially initialized module 'torch'` | `torch.multiprocessing` |
| `cannot import name 'ao' from partially initialized module 'torch'` | `torch.ao` |
| `No module named 'torch.onnx'` | `torch.onnx` |
| `No module named 'torch._dynamo.polyfills.fx'` | `torch._dynamo.polyfills.fx` |
| `No module named 'html'` | `html` (stdlib) |

Quy tắc chung: không exclude module mà PyTorch/third-party import động lúc runtime. Có thể exclude các module không dùng như `torch.elastic`, `torch.testing`, `torch.utils.tensorboard`.

- **RecursionError với PyTorch**: `scripts/setup_build.py` đã tăng recursion limit lên 5000.
- **Permission denied**: dọn `build/` cũ trước khi build lại.
- **cx_Freeze 8.x**: không dùng spec file, dùng `scripts/setup_build.py`.
- **Python 3.13**: cx_Freeze 8.x hỗ trợ; PyAudio có thể cần compile từ source nếu thiếu wheel.

## Build Web App (Docker)

```bash
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
```

Chi tiết secret, admin đầu tiên, health check và HTTPS xem [docker_deployment.md](docker_deployment.md). Không chạy đồng thời nhiều web container trên cùng SQLite output volume.
