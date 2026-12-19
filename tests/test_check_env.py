"""scripts/check_env.py 的单元测试：版本比较、依赖探测与 CLI 输出。"""

from __future__ import annotations

import importlib.util
import io
import json
import pathlib
import re
import sys
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "check_env_script", ROOT / "scripts" / "check_env.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # dataclass + ``from __future__ import annotations`` 需要模块已登记在 sys.modules
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_env = _load_script()


@pytest.mark.parametrize(
    "version,requirement,expected",
    [
        ("1.26.0", ">=1.26", True),
        ("1.25.9", ">=1.26", False),
        ("2.5.5", ">=1.26", True),
        ("1.4.0", ">=0.29.1", True),
        ("0.29.0", ">=0.29.1", False),
        ("1.26", ">=1.26.0", True),
        ("2.0.0rc1", ">=2.0", True),
        ("1.5.0", ">=1.0,<2.0", True),
        ("2.0.0", ">=1.0,<2.0", False),
        ("2.0.0", "==2.0", True),
        ("2.0.1", "!=2.0.1", False),
        ("1.0", "", True),
        ("not-a-version", ">=1.0", None),
        ("1.0", "~=1.0", None),
    ],
)
def test_satisfies(version, requirement, expected):
    assert check_env.satisfies(version, requirement) is expected


@pytest.mark.parametrize(
    "version_info,status",
    [
        ((3, 11, 4), "ok"),
        ((3, 10, 0), "warn"),
        ((3, 12, 9), "warn"),
        ((3, 9, 19), "error"),
        ((3, 13, 0), "error"),
    ],
)
def test_check_python(version_info, status):
    result = check_env.check_python(version_info)
    assert result.name == "python"
    assert result.status == status
    assert result.version == ".".join(str(p) for p in version_info)


def test_check_python_default_reports_current_version():
    result = check_env.check_python()
    assert result.version.startswith(f"{sys.version_info.major}.{sys.version_info.minor}")


def test_check_package_installed_core_ok():
    spec = check_env.PackageSpec("pytest", "pytest", ">=8.0")
    result = check_env.check_package(spec, category="core")
    assert result.status == "ok"
    assert result.version is not None
    assert result.category == "core"


def test_check_package_missing_core_is_missing():
    spec = check_env.PackageSpec(
        "definitely-not-real-pkg-xyz", "definitely_not_real_module_xyz", ">=1.0"
    )
    result = check_env.check_package(spec, category="core")
    assert result.status == "missing"
    assert result.version is None
    assert ">=1.0" in result.detail
    assert result.category == "core"


@pytest.mark.parametrize("category,label", [("optional", "可选"), ("conditional", "条件")])
def test_check_package_missing_non_core_is_info(category, label):
    spec = check_env.PackageSpec(
        "definitely-not-real-pkg-xyz", "definitely_not_real_module_xyz"
    )
    result = check_env.check_package(spec, category=category)
    assert result.status == "info"
    assert label in result.detail


def test_check_package_version_mismatch_core_error_and_optional_warn():
    spec = check_env.PackageSpec("pytest", "pytest", ">=99.0")
    core = check_env.check_package(spec, category="core")
    assert core.status == "error"
    assert "版本不满足要求" in core.detail

    optional = check_env.check_package(spec, category="optional")
    assert optional.status == "warn"
    assert "低于建议" in optional.detail


def test_check_package_import_failure_reported(monkeypatch):
    spec = check_env.PackageSpec("fake-dist", "fake_module", ">=1.0")
    monkeypatch.setattr(check_env, "_distribution_version", lambda name: "1.0.0")

    def boom(module_name):
        raise RuntimeError("broken install")

    monkeypatch.setattr(check_env.importlib, "import_module", boom)
    result = check_env.check_package(spec, category="core", import_check=True)
    assert result.status == "error"
    assert "import 失败" in result.detail
    assert "broken install" in result.detail
    assert result.version == "1.0.0"

    skipped = check_env.check_package(spec, category="core", import_check=False)
    assert skipped.status == "ok"


def test_check_package_version_from_module_when_dist_missing(monkeypatch):
    spec = check_env.PackageSpec("fake-dist", "fake_module", ">=1.0")
    monkeypatch.setattr(check_env, "_distribution_version", lambda name: None)
    monkeypatch.setattr(check_env, "_module_exists", lambda name: True)
    fake_module = SimpleNamespace(__version__="1.2.3")
    monkeypatch.setattr(check_env.importlib, "import_module", lambda name: fake_module)
    result = check_env.check_package(spec, category="core")
    assert result.status == "ok"
    assert result.version == "1.2.3"


def test_check_torch_cuda_without_torch(monkeypatch):
    monkeypatch.setattr(check_env, "_module_exists", lambda name: False)
    monkeypatch.setattr(check_env, "_distribution_version", lambda name: None)
    result = check_env.check_torch_cuda()
    assert result.status == "info"
    assert "未安装" in result.detail


def test_check_torch_cuda_with_fake_torch(monkeypatch):
    class FakeCuda:
        def __init__(self, available):
            self._available = available

        def is_available(self):
            return self._available

        def get_device_name(self, index):
            return "Fake GPU"

    monkeypatch.setattr(check_env, "_module_exists", lambda name: True)
    monkeypatch.setattr(check_env, "_distribution_version", lambda name: "2.5.0")

    gpu_torch = SimpleNamespace(
        cuda=FakeCuda(True), version=SimpleNamespace(cuda="12.6")
    )
    monkeypatch.setattr(check_env.importlib, "import_module", lambda name: gpu_torch)
    result = check_env.check_torch_cuda()
    assert result.status == "ok"
    assert "Fake GPU" in result.detail
    assert result.version == "12.6"

    cpu_torch = SimpleNamespace(
        cuda=FakeCuda(False), version=SimpleNamespace(cuda=None)
    )
    monkeypatch.setattr(check_env.importlib, "import_module", lambda name: cpu_torch)
    result = check_env.check_torch_cuda()
    assert result.status == "info"
    assert "CPU" in result.detail


def test_summarize_counts_and_failure_flag():
    results = [
        check_env.CheckResult("python", "python", "ok", "3.11.0", ""),
        check_env.CheckResult("numpy", "core", "ok", "1.26.0", ""),
        check_env.CheckResult("torch", "core", "missing", None, ""),
        check_env.CheckResult("pandas", "optional", "info", None, ""),
        check_env.CheckResult("python", "python", "warn", "3.12.0", ""),
    ]
    summary = check_env.summarize(results)
    assert summary["ok"] == 2
    assert summary["missing"] == 1
    assert summary["info"] == 1
    assert summary["warn"] == 1
    assert summary["warnings"] == 1
    assert summary["failed"] is True


def _patch_minimal_env(monkeypatch, *, python_status="ok", core=None):
    monkeypatch.setattr(
        check_env,
        "check_python",
        lambda version_info=None: check_env.CheckResult(
            "python", "python", python_status, "3.11.0", "mock"
        ),
    )
    monkeypatch.setattr(
        check_env,
        "check_torch_cuda",
        lambda import_check=True: check_env.CheckResult(
            "torch.cuda", "info", "info", None, "skip"
        ),
    )
    if core is not None:
        monkeypatch.setattr(check_env, "CORE_PACKAGES", core)
    monkeypatch.setattr(check_env, "OPTIONAL_PACKAGES", ())
    monkeypatch.setattr(check_env, "CONDITIONAL_PACKAGES", ())


def test_main_json_success(monkeypatch):
    _patch_minimal_env(
        monkeypatch,
        core=(check_env.PackageSpec("pytest", "pytest", ">=8.0"),),
    )
    stdout = io.StringIO()
    code = check_env.main(["--json"], stdout=stdout)
    payload = json.loads(stdout.getvalue())
    assert code == 0
    assert payload["ok"] is True
    assert payload["summary"]["failed"] is False
    names = [entry["name"] for entry in payload["checks"]]
    assert names == ["python", "pytest", "torch.cuda"]
    assert payload["python"]["version"]


def test_main_json_failure_on_missing_core(monkeypatch):
    _patch_minimal_env(
        monkeypatch,
        core=(
            check_env.PackageSpec(
                "definitely-not-real-pkg-xyz", "definitely_not_real_module_xyz"
            ),
        ),
    )
    stdout = io.StringIO()
    code = check_env.main(["--json"], stdout=stdout)
    payload = json.loads(stdout.getvalue())
    assert code == 1
    assert payload["ok"] is False
    assert payload["summary"]["failed"] is True
    assert payload["summary"]["missing"] == 1


def test_main_strict_treats_warnings_as_failure(monkeypatch):
    _patch_minimal_env(monkeypatch, python_status="warn", core=())

    assert check_env.main(["--json"], stdout=io.StringIO()) == 0
    assert check_env.main(["--json", "--strict"], stdout=io.StringIO()) == 1

    payload_out = io.StringIO()
    code = check_env.main(["--json", "--strict"], stdout=payload_out)
    payload = json.loads(payload_out.getvalue())
    assert code == 1
    assert payload["ok"] is False
    assert payload["summary"]["warn"] == 1


def test_main_text_output(monkeypatch):
    _patch_minimal_env(
        monkeypatch,
        core=(check_env.PackageSpec("pytest", "pytest", ">=8.0"),),
    )
    stdout = io.StringIO()
    code = check_env.main([], stdout=stdout)
    text = stdout.getvalue()
    assert code == 0
    assert "[OK" in text
    assert "汇总:" in text
    assert "结论: 通过" in text


def test_requirements_txt_matches_core_packages():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    active = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", line)
        assert match is not None, line
        active[match.group(1)] = match.group(2).strip()

    expected = {spec.distribution: spec.requirement for spec in check_env.CORE_PACKAGES}
    assert len(active) == 8
    assert set(active) == set(expected)
    for distribution, requirement in active.items():
        assert requirement.startswith("=="), (distribution, requirement)
        version = requirement[2:].strip()
        assert check_env.satisfies(version, expected[distribution]) is True, (
            distribution, version, expected[distribution]
        )
