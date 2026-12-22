from pathlib import Path

collect_ignore = ["manual"]
_project_root = Path(__file__).resolve().parent.parent
# Legacy exploratory scripts require local datasets/checkpoints, write under output/,
# and expose helper functions with parameters that are not pytest fixtures.
collect_ignore.extend(
    str(_project_root / "tests" / name)
    for name in (
        "test_11_cancer_types.py",
        "test_auto_detect.py",
        "test_edge_cases.py",
        "test_end_to_end_medical.py",
        "test_end_to_end_non_medical.py",
        "test_explicit_target.py",
        "test_modality_detection.py",
    )
)
