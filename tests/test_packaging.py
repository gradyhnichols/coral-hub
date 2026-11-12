"""Checks on the files that are not Python: the service unit, the watchdog, licensing, packaging."""
import os
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def text(p):
    return (ROOT / p).read_text(encoding="utf-8")


def test_service_unit_is_hardened():
    u = text("deploy/coral-hub.service")
    for line in ("User=coral", "Group=coral", "UMask=0007", "NoNewPrivileges=yes", "ProtectSystem=strict",
                 "ProtectHome=read-only", "PrivateTmp=yes"):
        assert re.search(r"^" + re.escape(line) + r"$", u, re.M), line
    rw = re.search(r"^ReadWritePaths=(.*)$", u, re.M).group(1)
    assert "/run/coral" in rw and "/var/lib/coral" in rw


def test_watchdog_status_is_symlink_safe():
    w = text("watchdog/coral-watchdog.sh")
    assert "mktemp" in w and "mv -fT" in w
    assert '> "$ST.tmp"' not in w  # no predictable temp name


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="needs bash and POSIX modes")
def test_watchdog_status_skips_a_shared_directory(tmp_path):
    fn = re.search(r"^status\(\)\{.*?; \}$", text("watchdog/coral-watchdog.sh"), re.M | re.S).group(0)
    for mode, written in ((0o755, True), (0o777, False), (0o775, False)):
        d = tmp_path / ("d%o" % mode)
        d.mkdir()
        os.chmod(d, mode)
        st = d / "status"
        subprocess.run(["bash", "-c", fn + '\nstatus "ok"'], env={**os.environ, "ST": str(st)}, check=True)
        assert st.exists() == written, oct(mode)
        assert [p.name for p in d.iterdir() if p.name.startswith(".watchdog.")] == []


def test_smoke_test_sends_its_variant_inline():
    s = text("tests/smoke.py")
    assert "/tmp/" not in s and "image_b64" in s


def test_get_models_uses_coral_python():
    s = text("scripts/get-models.sh")
    assert "CORAL_PYTHON" in s
    assert not re.search(r"^\s*python3 ", s, re.M)


def test_no_crlf_in_unix_files():
    for p in list((ROOT / "scripts").glob("*.sh")) + list((ROOT / "watchdog").glob("*")) + list((ROOT / "deploy").glob("*")):
        assert b"\r\n" not in p.read_bytes(), p


def test_license_metadata_and_notices():
    tomllib = pytest.importorskip("tomllib")       # Python 3.11+; the package itself supports 3.10
    py = tomllib.loads(text("pyproject.toml"))
    assert py["project"]["license"] == "MIT"
    assert set(py["project"]["license-files"]) >= {"LICENSE", "THIRD_PARTY_NOTICES"}
    n = text("THIRD_PARTY_NOTICES")
    assert "Copyright (c) 2025 Dan Brown" in n
    assert "Permission is hereby granted, free of charge" in n
    assert "THIRD_PARTY_NOTICES" in text("coral_hub/models.py")


def test_proxmox_docs_use_660():
    d = text("docs/PROXMOX-LXC.md")
    assert "CORAL_SOCK_MODE=660" in d and "CORAL_SOCK_MODE=666" not in d
