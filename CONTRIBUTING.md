# Contributing to OncoVision

Cảm ơn bạn đã quan tâm đến OncoVision! Đây là hướng dẫn phát triển local cho hệ thống phần mềm; checkpoint và dữ liệu model do chủ dự án tự cung cấp, không chia sẻ công khai.

> Không đưa checkpoint, catalog private, dữ liệu bệnh nhân, output hoặc secrets vào Git/Docker image/dịch vụ ngoài. Quy trình dưới đây không yêu cầu commit hay push.

## Code of Conduct

- Tôn trọng người dùng và cộng đồng
- Kết quả chỉ dùng để hỗ trợ sàng lọc, không thay thế chẩn đoán y khoa
- Báo cáo lỗi và đề xuất cải tiến một cách xây dựng

## Development Setup

Web UI cho trình duyệt chỉ được khởi chạy qua Docker Compose theo [hướng dẫn triển khai](docs/docker_deployment.md). Môi trường Python bên dưới phục vụ test, lint, CLI và phát triển desktop; Chat Desktop có server nhúng loopback riêng khi được mở chủ động, không thuộc dịch vụ Docker.

### 1. Mở working copy được cấp quyền

Lấy source qua kênh riêng do chủ dự án quản lý; không dùng URL/repository công khai làm nơi lưu model hoặc dữ liệu. Mở terminal tại thư mục gốc `OncoVision`.

### 2. Create virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

### 3. Install dependencies
```bash
# Production only
pip install -r requirements/requirements.txt

# Or with development tools (recommended for contributors)
pip install -r requirements/requirements.txt
pip install -r requirements/requirements-dev.txt
```

`requirements/` chứa dependency phần mềm, không phải checkpoint. Cài package có thể liên hệ package index; không chạy script tải model.

### 4. Setup database
```bash
# Initialize database (automatic on first run)
python -c "from medical.storage import MedicalCaseDatabase; MedicalCaseDatabase()"
```

### 5. Run tests
```bash
pytest
# Or with coverage
pytest --cov=medical --cov=app --cov-report=term-missing
```

## Code Style

- **Formatter**: Ruff format (config trong `ruff.toml`/`pyproject.toml`)
- **Linter**: Ruff (config trong `ruff.toml`/`pyproject.toml`)
- **Type checking**: mypy
- **Line length**: 120 characters

Run quality checks:
```bash
# Format
ruff format .

# Lint
ruff check .

# Type check
mypy medical/ app/ core/
```

## Kiểm tra local trước khi bàn giao

1. Xem diff và xác nhận chỉ chứa thay đổi được yêu cầu.
2. Chạy test/lint/type-check phù hợp.
3. Kiểm tra `git status` để bảo đảm checkpoint, catalog private, `.env`, dữ liệu và output không bị thêm vào source.
4. Commit/push là quyết định riêng của chủ dự án; hướng dẫn này không tự thực hiện các thao tác remote.

## Project Structure

```
OncoVision/
├── app/              # Desktop UI (PySide6) & web auth
├── core/             # Camera & model runtime
├── medical/          # Medical pipeline (core logic)
├── utils/            # Common utilities
├── scripts/          # Automation scripts
├── tests/            # Test suite
├── config/           # Configuration files (gồm alembic/ cho migration)
├── models/           # Catalog/hướng dẫn; checkpoint và catalog private chỉ local
├── docs/             # Documentation
└── entrypoints/web_app.py  # Web app entry point
```

## Adding a New Cancer Target

1. Thêm vào `medical/cancer_catalog.py`:
```python
CancerScreeningTarget(
    key="new_cancer",
    label="Tên ung thư",
    description="Mô tả",
    modalities=("CT", "MRI"),
    notes="Ghi chú về checkpoint/modality thực tế",
)
```

2. Đặt checkpoint do chủ dự án cung cấp vào `models/pretrained/cancers/new_cancer/<modality>/` (không Git-track)

3. Cập nhật catalog private local `models/model_catalog.local.json`; không thêm provenance/metadata riêng vào catalog dùng chung

4. Thêm test vào `tests/`

## Running the Application

### Desktop Chat
```bash
python entrypoints/run_chat.py
```

### Web server (Docker Compose)

Làm theo [hướng dẫn Docker](docs/docker_deployment.md) để cấu hình `.env`, chạy Compose và truy cập Web UI. Không khởi chạy `entrypoints/web_app.py` trực tiếp.

### CLI Medical Analysis
```bash
python entrypoints/run_medical.py analyze --image path/to/image.jpg --patient-code BN001 --target brain --modality mri
```

### Menu
```bash
python entrypoints/run_menu.py
```

## Reporting Issues

Khi báo cáo lỗi, hãy cung cấp:
- Mô tả lỗi
- Các bước để tái hiện
- Expected vs actual behavior
- Environment (OS, Python version, GPU)
- Logs nếu có

## License

Theo giấy phép MIT. Xem `LICENSE` để biết chi tiết.
