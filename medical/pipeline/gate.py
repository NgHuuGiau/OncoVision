from medical.exceptions import TargetNotAllowedError


def check_allowed(allowed, target_key, modality):
    target = (target_key or "").strip().lower()
    if not target:
        raise TargetNotAllowedError("Chưa chọn nhóm ung thư.")
    if target not in allowed:
        raise TargetNotAllowedError(
            f"Nhóm '{target}' chưa được hỗ trợ. Hiện chỉ hỗ trợ: {', '.join(allowed)}.")
    mods = [str(m).lower() for m in allowed[target]["modalities"]]
    mod = (modality or "").strip().lower()
    if mod and mod not in mods:
        raise TargetNotAllowedError(
            f"Ảnh {mod.upper()} chưa được hỗ trợ cho '{target}'. "
            f"Chỉ hỗ trợ: {', '.join(mods)}.")