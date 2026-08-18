from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

from scripts import recovery_gate as GATE
from scripts import recovery_observer as OBSERVER


HELPER = r'''#!/usr/bin/env python3
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def running(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except (OSError, ProcessLookupError):
        return False
    close = text.rfind(")")
    fields = text[close + 2:].split() if close >= 0 else []
    return bool(fields) and fields[0] != "Z"


def child():
    stop = False
    def terminate(_sig, _frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, terminate)
    while not stop:
        time.sleep(0.01)


def health(pid_file):
    try:
        pid = int(Path(pid_file).read_text().strip())
    except (OSError, ValueError):
        return 1
    return 0 if running(pid) else 1


def supervisor(pid_file, restart):
    stop = False
    current = None
    def terminate(_sig, _frame):
        nonlocal stop
        stop = True
        if current is not None and current.poll() is None:
            current.terminate()
    signal.signal(signal.SIGTERM, terminate)
    while not stop:
        current = subprocess.Popen([sys.executable, __file__, "child"])
        Path(pid_file).write_text(f"{current.pid}\n")
        current.wait()
        if not restart:
            while not stop:
                time.sleep(0.01)
            break
    if current is not None and current.poll() is None:
        current.terminate()
        current.wait(timeout=1)


if sys.argv[1] == "child":
    child()
elif sys.argv[1] == "health":
    raise SystemExit(health(sys.argv[2]))
elif sys.argv[1] == "supervisor":
    supervisor(sys.argv[2], sys.argv[3] == "restart")
else:
    raise SystemExit(2)
'''


def physical_platform(_config: object) -> dict[str, object]:
    return {
        "gpu_vendor": "NVIDIA Corporation",
        "gpu_model": "NVIDIA RTX A5000",
        "gpu_uuid": "GPU-test-physical-observation",
        "driver_version": "550.163.01",
        "operating_system": "Linux test-host",
        "hypervisor": "QEMU 10.1.5 / KVM",
        "physical_gpu_observed": True,
    }


class RecoveryObserverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.helper = self.root / "process_lab.py"
        self.helper.write_text(textwrap.dedent(HELPER), encoding="utf-8")

    def config(self, *, restart_b: bool = True) -> dict[str, object]:
        vms = []
        for vm_id, restart in (("vm-a", True), ("vm-b", restart_b)):
            pid_file = self.root / f"{vm_id}.pid"
            vms.append(
                {
                    "vm_id": vm_id,
                    "supervisor_argv": [
                        sys.executable,
                        str(self.helper),
                        "supervisor",
                        str(pid_file),
                        "restart" if restart else "no-restart",
                    ],
                    "health_argv": [
                        sys.executable,
                        str(self.helper),
                        "health",
                        str(pid_file),
                    ],
                    "device_pid_file": str(pid_file),
                }
            )
        return {
            "schema": 1,
            "run_id": "measured-recovery-run",
            "nvidia_smi_binary": "/usr/bin/nvidia-smi",
            "qemu_binary": "/opt/qemu/bin/qemu-system-x86_64",
            "gpu_index": 0,
            "vms": vms,
            "fault_catalog": [
                {
                    "fault_id": "kill-a",
                    "target_vm": "vm-a",
                    "fault_type": "device-process-kill",
                    "expected_contained": True,
                },
                {
                    "fault_id": "kill-b",
                    "target_vm": "vm-b",
                    "fault_type": "device-process-kill",
                    "expected_contained": True,
                },
            ],
        }

    def test_two_real_supervisors_restart_children_and_gate_accepts_campaign(self) -> None:
        document = OBSERVER.run_campaign(
            self.config(),
            timeout=3.0,
            poll=0.01,
            platform_collector=physical_platform,
        )

        verdict = GATE.evaluate(document)
        self.assertEqual("PASS", verdict.status, verdict.reasons)
        self.assertEqual(1.0, verdict.metrics["summary"]["detection_rate"])
        self.assertEqual(
            2,
            verdict.metrics["summary"]["contained_faults_automatically_recovered"],
        )
        for observation in document["observations"]:
            self.assertTrue(observation["detected"])
            self.assertTrue(observation["automatically_recovered"])
            self.assertEqual([observation["target_vm"]], observation["affected_vms"])
            self.assertLess(observation["injection_ns"], observation["detection_ns"])
            self.assertLess(observation["detection_ns"], observation["recovery_ns"])

    def test_absent_restart_is_explicit_error_and_emits_no_campaign(self) -> None:
        with self.assertRaisesRegex(
            OBSERVER.ObserverError,
            "automatic restart mechanism unavailable for vm-b",
        ):
            OBSERVER.run_campaign(
                self.config(restart_b=False),
                timeout=0.6,
                poll=0.01,
                platform_collector=physical_platform,
            )

    def test_refuses_pid_not_owned_by_launched_supervisor(self) -> None:
        config = self.config()
        first = config["vms"][0]
        assert isinstance(first, dict)
        first["supervisor_argv"] = [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; import os,time; "
                f"Path({first['device_pid_file']!r}).write_text(str(os.getppid())); "
                "time.sleep(2)"
            ),
        ]
        with self.assertRaisesRegex(OBSERVER.ObserverError, "refuses unsafe PID"):
            OBSERVER.run_campaign(
                config,
                timeout=0.5,
                poll=0.01,
                platform_collector=physical_platform,
            )

    def test_catalog_must_cover_both_vms_with_supported_physical_fault(self) -> None:
        config = self.config()
        catalog = config["fault_catalog"]
        assert isinstance(catalog, list)
        catalog.pop()
        with self.assertRaisesRegex(OBSERVER.ObserverError, "one process-kill fault per VM"):
            OBSERVER.run_campaign(
                config,
                timeout=0.5,
                poll=0.01,
                platform_collector=physical_platform,
            )

    def test_cli_missing_supervisor_exits_nonzero_without_stdout(self) -> None:
        config = self.config()
        first = config["vms"][0]
        assert isinstance(first, dict)
        first["supervisor_argv"] = [str(self.root / "missing-supervisor")]
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")

        # Keep this test independent of host hardware: main's platform check is a
        # separate fail-closed precondition, while run_campaign above exercises the
        # exact missing-supervisor diagnostic after a measured platform is supplied.
        with unittest.mock.patch.object(
            OBSERVER, "collect_physical_platform", side_effect=lambda value: physical_platform(value)
        ):
            stdout = subprocess.PIPE
            stderr = subprocess.PIPE
            with unittest.mock.patch.object(sys, "stdout") as captured_out, unittest.mock.patch.object(
                sys, "stderr"
            ) as captured_err:
                status = OBSERVER.main(
                    ["--config", str(config_path), "--timeout", "0.5", "--poll", "0.01"]
                )
            captured_out.write.assert_not_called()
            self.assertEqual(2, status)
            diagnostic = "".join(call.args[0] for call in captured_err.write.call_args_list if call.args)
            self.assertIn("physical two-VM supervisor is unavailable", diagnostic)


if __name__ == "__main__":
    unittest.main()
