# Kiểm thử và phạm vi xác minh

## Chạy test suite

Môi trường tái lập được khóa trong `uv.lock`:

```powershell
uv sync --locked --extra dev --no-install-project
uv run --locked --extra dev python -m pytest tests -q
```

Kèm coverage:

```powershell
uv run --locked --extra dev python -m pytest tests -q --cov=app --cov=core --cov=medical --cov=utils --cov=config --cov=scripts --cov=entrypoints --cov-report=term-missing --cov-report=xml
```

CI chạy test, lint, type-check và migration test; coverage được upload làm artifact nhưng chưa đặt ngưỡng tối thiểu vì chưa có baseline đáng tin cậy. Lock hiện được kiểm tra trên CPU; CI không xác nhận CUDA/GPU.

Nếu dùng pip thay vì uv:

```powershell
python -m pip install -r requirements/requirements.lock
```

## Script không thuộc pytest mặc định

`tests/conftest.py` loại có chủ đích một số script exploratory (`tests/test_*.py` cũ) khỏi collection vì chúng là manual checks: nhận tham số không có fixture, đọc dataset/checkpoint local và ghi file vào `output/`. Chỉ chạy chúng sau khi đã chuẩn bị dữ liệu được cấp quyền, cô lập thư mục output và rà hành vi ghi file. `tests/manual/` hiện chưa có test.

## Giới hạn diễn giải

Test pass, smoke test, coverage hay doctor không chứng minh độ chính xác y khoa, an toàn, phê duyệt pháp lý hoặc readiness lâm sàng. Kiểm định lâm sàng phải dùng cohort độc lập, tách theo bệnh nhân, đúng modality và được đơn vị lâm sàng độc lập đánh giá.
