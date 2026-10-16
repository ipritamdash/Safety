import math
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from specdec_robustness.gdn_reference import recurrent_step


def step(q, k, v, state, **kwargs):
    return recurrent_step(
        *(np.array(x, dtype=np.float64) for x in (q, k, v, state)),
        a=0,
        b=kwargs.pop("b", 0),
        a_log=0,
        dt_bias=0,
        scale=1,
        normalize=kwargs.pop("normalize", False),
        **kwargs,
    )


@pytest.mark.parametrize("b", [-0.5, 0, 0.5])
def test_onehot_known_answer(b):
    out, state = step([1, 0], [1, 0], [1, 1], [[0, 0], [0, 0]], b=b)
    expected = 1 / (1 + math.exp(-b))
    np.testing.assert_allclose(out, [expected, expected], atol=0, rtol=1e-15)
    np.testing.assert_allclose(state, [[expected, 0], [expected, 0]], atol=0, rtol=1e-15)


def test_decay_and_delta_have_known_answer_and_do_not_mutate_input():
    # decay=1/2, beta=1/2: decayed state [1,2], residual=3-1=2.
    initial = np.array([[2.0, 4.0]])
    out, state = step([1, 1], [1, 0], [3], initial)
    np.testing.assert_array_equal(initial, [[2, 4]])
    np.testing.assert_array_equal(state, [[2, 2]])
    np.testing.assert_array_equal(out, [4])


def test_normalization_uses_epsilon():
    out, _ = step([2], [3], [4], [[0]], normalize=True)
    expected = 0.5 * 4 * 3 / math.sqrt(9 + 1e-6) * 2 / math.sqrt(4 + 1e-6)
    np.testing.assert_allclose(out, [expected], rtol=1e-15)


def test_rounded_beta_is_an_explicit_alternate_reference():
    out, _ = step([1], [1], [1], [[0]], b=0.5, rounded_beta=0.62109375)
    np.testing.assert_array_equal(out, [0.62109375])


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_input_is_rejected(value):
    with pytest.raises(ValueError, match="finite"):
        step([1], [1], [value], [[0]])


def test_wrong_state_shape_is_rejected():
    with pytest.raises(ValueError, match="state shape"):
        step([1, 2], [1, 2], [1], [[0]])


def test_launcher_plan_cannot_spend_and_dispatch_requires_approval(capsys):
    ns = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    assert ns["worker"] is None
    assert ns["plan"]()["compute_started"] is False
    assert ns["plan"]()["work_deadline_seconds"] < ns["plan"]()["platform_timeout_seconds"]
    assert ns["plan"]()["platform_timeout_seconds"] <= 900
    assert ns["plan"]()["retries"] == 0
    with pytest.raises(ValueError, match="approve-spend"):
        ns["modal_main"]()
    with pytest.raises(ValueError, match="approve-spend"):
        ns["execute"]({}, False)


def test_uploaded_files_include_transitive_cpu_imports(tmp_path, capsys):
    ns = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    for name in ns["FILES"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(name).read_bytes())
    code = """
import runpy, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / 'src'))
runpy.run_path(str(root / 'scripts/gdn_kernel_probe.py'), run_name='probe_import_only')
for name, module in sys.modules.items():
    if name.startswith('specdec_robustness'):
        assert Path(module.__file__).is_relative_to(root), name
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=10)


def test_comparison_rejects_nonfinite_and_wrong_shape():
    ns = runpy.run_path("scripts/gdn_kernel_probe.py", run_name="probe_import_only")
    with pytest.raises(ValueError, match="nonfinite"):
        ns["difference"]([1, float("nan")], [1, 2])
    with pytest.raises(ValueError, match="shape mismatch"):
        ns["difference"]([1], [1, 2])
    assert ns["difference"]([1, 2], [1, 3])["unequal"] == 1


def test_norm_probe_option_is_validated_before_spend(capsys):
    ns = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    assert "scripts/norm_kernel_probe.py" in ns["FILES"]
    assert "scripts/norm_replay_probe.py" in ns["FILES"]
    with pytest.raises(ValueError, match="--probe accepts"):
        ns["modal_main"](True, probe="other")
    with pytest.raises(ValueError, match="only gdn takes a control"):
        ns["modal_main"](True, align_beta_control="x", probe="norm")


def test_norm_probe_imports_without_torch():
    code = (
        "import runpy, sys\n"
        "runpy.run_path('scripts/norm_kernel_probe.py', run_name='probe_import_only')\n"
        "runpy.run_path('scripts/norm_replay_probe.py', run_name='probe_import_only')\n"
        "assert 'torch' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)


def test_cutoff_worker_has_separate_bound_and_refuses_other_suites(capsys):
    ns = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    assert ns["plan"](probe="native-cutoff")["work_deadline_seconds"] == 120
    assert ns["plan"](probe="native-cutoff")["platform_timeout_seconds"] == 240
    assert ns["plan"](probe="sampling-transform")["work_deadline_seconds"] == 600
    assert ns["plan"](probe="sampling-transform")["platform_timeout_seconds"] == 900
    with pytest.raises(ValueError, match="only accepts native-cutoff"):
        ns["execute_short"]({"probe": "sampling-transform"}, True)
    with pytest.raises(ValueError, match="only gdn takes a control"):
        ns["modal_main"](True, align_beta_control="x", probe="native-cutoff")
