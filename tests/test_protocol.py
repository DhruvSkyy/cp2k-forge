"""Scientific gate and restart regression tests without model downloads."""

import copy
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from cp2k_forge.config import Config, LoopConfig
from cp2k_forge.manifest import Manifest
from cp2k_forge.protocol import (
    accepted_record,
    bind_campaign,
    convergence,
    frame_identity,
    paired_bootstrap,
)
from cp2k_forge.validate import stability_metrics


def record(index, rmse, valid=True):
    return {
        "index": index,
        "model_path": f"model{index}",
        "valid_for_promotion": valid,
        "validation": {
            "fixed_test": {
                "force_rmse_mev_ang": rmse,
                "frame_ids": ["a", "b"],
                "frame_sq": [3 * (rmse / 1000) ** 2] * 2,
                "frame_n": [3, 3],
            },
            "dimer": {"ok": True},
            "stability": {"ok": True},
        },
    }


def test_paired_bootstrap_constant_gain_and_strict_boundary():
    a, b = (
        record(i, rmse)["validation"]["fixed_test"] for i, rmse in [(1, 52), (2, 51)]
    )
    result = paired_bootstrap(a, b, replicates=100)
    assert result["ci68"] == pytest.approx([1, 1])
    assert result["within_threshold"]
    assert result == paired_bootstrap(a, b, replicates=100)
    assert not paired_bootstrap(a, b, replicates=100, threshold=result["ci68"][1])[
        "within_threshold"
    ]


@pytest.mark.parametrize("change", ["order", "labels", "counts", "nan", "empty"])
def test_invalid_comparisons_rejected(change):
    a = record(1, 52)["validation"]["fixed_test"]
    b = copy.deepcopy(a)
    if change == "order":
        b["frame_ids"].reverse()
    if change == "labels":
        b["frame_ids"][0] = "changed"
    if change == "counts":
        b["frame_n"][0] = 6
    if change == "nan":
        b["frame_sq"][0] = np.nan
    if change == "empty":
        b["frame_ids"] = []
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, replicates=10)


def test_promotion_is_against_incumbent_and_fails_closed():
    records = [record(1, 55), record(2, 54), record(3, 54.5)]
    assert accepted_record(records)["index"] == 2
    for key in ("dimer", "stability", "fixed_test"):
        broken = copy.deepcopy(records)
        broken[1]["validation"][key] = None
        assert accepted_record(broken)["index"] == 3
    records[1]["valid_for_promotion"] = False
    assert accepted_record(records)["index"] == 3


def test_convergence_keeps_underfilled_predecessor_but_never_deploys_it():
    loop = LoopConfig(protocol="thesis", bootstrap_replicates=100)
    records = [record(1, 54), record(2, 53, False), record(3, 52)]
    assert convergence(records, loop)
    records[-1]["valid_for_promotion"] = False
    assert not convergence(records, loop)
    records[-1]["valid_for_promotion"] = True
    records[1]["validation"]["stability"]["ok"] = False
    assert not convergence(records, loop)
    records[1]["validation"]["stability"]["ok"] = True
    records[1]["index"] = 7
    assert not convergence(records, loop)


def test_regression_cannot_converge_even_when_gain_is_small():
    loop = LoopConfig(protocol="thesis", bootstrap_replicates=10)
    assert not convergence([record(1, 50), record(2, 51), record(3, 52)], loop)


def test_empty_and_nonfinite_trajectories_fail():
    assert not stability_metrics([])["ok"]
    atoms = Atoms("OH", positions=[[0, 0, 0], [np.nan, 0, 0]])
    assert not stability_metrics([atoms])["ok"]


def test_frozen_labels_and_manifest_resume(tmp_path):
    cfg = Config.from_yaml(Path(__file__).parents[1] / "configs/water.yaml")
    cfg.loop.protocol = "thesis"
    cfg.validate_cfg.dimer_oh_floor_ev = -1.2
    cfg.validate_cfg.fixed_test_xyz = str(tmp_path / "test.xyz")
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]], cell=[10] * 3, pbc=True)
    atoms.info["REF_energy"] = -1.0
    atoms.arrays["REF_forces"] = np.zeros((2, 3))
    write(cfg.validate_cfg.fixed_test_xyz, [atoms], format="extxyz")
    cfg.validate()
    manifest = Manifest.load_or_init(tmp_path / "manifest.json", "config.yaml")
    bind_campaign(cfg, manifest, tmp_path)
    manifest.state["passes"] = [record(1, 54), record(2, 53), record(3, 52)]
    manifest.state["current_pass"] = 3
    manifest.set_stage("validate")
    resumed = Manifest.load_or_init(manifest.path, "config.yaml")
    bind_campaign(cfg, resumed, tmp_path)
    assert resumed.check_convergence(cfg.loop) == "plateau"
    assert resumed.state["accepted_model_path"] == "model3"
    old = frame_identity(atoms, "REF_energy", "REF_forces")
    atoms.arrays["REF_forces"][0, 0] = 1.0
    assert old != frame_identity(atoms, "REF_energy", "REF_forces")
    write(cfg.validate_cfg.fixed_test_xyz, [atoms], format="extxyz")
    with pytest.raises(ValueError, match="changed"):
        bind_campaign(cfg, resumed, tmp_path)


def test_dimer_floor_is_relative_to_three_angstroms(monkeypatch):
    import sys
    from types import ModuleType
    from ase.calculators.calculator import Calculator, all_changes
    from cp2k_forge.protocol import dimer_screen

    class PairCalculator(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": -100 + atoms.get_distance(0, 1)}

    fake = ModuleType("mace.calculators")
    fake.MACECalculator = lambda **kwargs: PairCalculator()
    monkeypatch.setitem(sys.modules, "mace.calculators", fake)
    result = dimer_screen("unused", -1.0)
    assert result["ok"]
    assert result["curves_ev"]["OH"]["2.0"] == -1.0
    assert result["curves_ev"]["OO"]["3.0"] == 0.0
    assert not dimer_screen("unused", -0.99)["ok"]


def test_resumed_validation_does_not_train_again(tmp_path, monkeypatch):
    from cp2k_forge import cli

    cfg = Config.from_yaml(Path(__file__).parents[1] / "configs/smoke.yaml")
    cfg.validate_cfg.enabled = False
    manifest = Manifest.load_or_init(tmp_path / "manifest.json", "smoke.yaml")
    manifest.record_train_result("already-trained.model", 4, 40.0)
    manifest.set_stage("validate")

    def unexpected(*args, **kwargs):
        pytest.fail("resuming validation must not rerun training")

    monkeypatch.setattr(cli.train, "train_from_scratch", unexpected)
    cli._run_pass(cfg, manifest, tmp_path, None)
    assert manifest.current_pass == 2


def test_label_resume_recovers_dataset_append_before_manifest_save(
    tmp_path, monkeypatch
):
    from cp2k_forge import dataset, label

    cfg = Config.from_yaml(Path(__file__).parents[1] / "configs/smoke.yaml")
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]])
    atoms.info["REF_energy"] = -1.0
    atoms.arrays["REF_forces"] = np.zeros((2, 3))
    dataset.append_frames(tmp_path / "dataset.xyz", [atoms])
    manifest = Manifest.load_or_init(tmp_path / "manifest.json", "smoke.yaml")
    identity = dataset.structure_hash(atoms)
    manifest.pass_record()["pending_dft"] = [identity]

    def unexpected(*args, **kwargs):
        pytest.fail("completed labels must not be recomputed")

    monkeypatch.setattr(label, "label_one", unexpected)
    assert label.label_frames([atoms], cfg, tmp_path, manifest) == 0
    assert manifest.pass_record()["done_dft"] == [identity]


@pytest.mark.parametrize("forces", [[[0, 0, 0]], [[0, 0, 0], [float("nan"), 0, 0]]])
def test_invalid_labels_are_not_attached(forces):
    from cp2k_forge.label import attach_labels

    atoms = Atoms("OH")
    with pytest.raises(ValueError, match="finite"):
        attach_labels(
            atoms,
            {"energy_ev": 0, "forces": forces, "stress": None},
            "REF_energy",
            "REF_forces",
            "REF_stress",
        )
    assert "REF_energy" not in atoms.info


def test_unconverged_cp2k_log_is_rejected(tmp_path):
    from cp2k_forge.cp2k_io import parse_singlepoint_output

    fixture = Path(__file__).parent / "data/singlepoint_h2.out.ref"
    log = tmp_path / "failed.out"
    log.write_text(fixture.read_text() + "\nSCF run NOT converged\n")
    with pytest.raises(ValueError, match="unconverged SCF"):
        parse_singlepoint_output(log)


def test_nonorthorhombic_seed_is_rejected(tmp_path):
    from cp2k_forge.seed import load_seed

    cfg = Config.from_yaml(Path(__file__).parents[1] / "configs/smoke.yaml")
    atoms = Atoms(
        "OH", positions=[[0, 0, 0], [1, 0, 0]], cell=[10, 10, 10, 90, 90, 60], pbc=True
    )
    write(tmp_path / "seed.xyz", atoms, format="extxyz")
    cfg.system.seed_xyz = str(tmp_path / "seed.xyz")
    cfg.system.cell_abc = [10, 10, 10]
    with pytest.raises(ValueError, match="orthorhombic"):
        load_seed(cfg)


def test_fps_never_selects_same_frame_twice_when_descriptors_tie():
    from cp2k_forge.subsample import farthest_point_sample

    descriptors = np.zeros((5, 3))
    assert len(set(farthest_point_sample(descriptors, 4))) == 4
    assert (
        len(
            set(
                farthest_point_sample(descriptors, 4, seed_descriptors=np.zeros((2, 3)))
            )
        )
        == 4
    )
    assert farthest_point_sample(descriptors, 0) == []


def test_bootstrap_pools_components_instead_of_averaging_frame_rmse():
    previous = {
        "frame_ids": ["a", "b", "c"],
        "frame_n": [3, 6, 9],
        "frame_sq": [0.03, 0.6, 0.9],
    }
    current = {**previous, "frame_sq": [0.01, 0.4, 0.6]}
    result = paired_bootstrap(previous, current, replicates=1, seed=7)
    indices = np.random.default_rng(7).integers(0, 3, 3)
    counts = np.array(previous["frame_n"])[indices].sum()
    expected = (
        np.sqrt(np.array(previous["frame_sq"])[indices].sum() / counts)
        - np.sqrt(np.array(current["frame_sq"])[indices].sum() / counts)
    ) * 1000
    assert result["ci68"] == pytest.approx([expected, expected])


def test_training_split_respects_configured_label_keys(tmp_path):
    from cp2k_forge.dataset import split_train_valid

    frames = []
    for i in range(4):
        a = Atoms("OH", positions=[[0, 0, 0], [1 + i / 10, 0, 0]])
        a.info["custom_energy"] = -1.0
        a.arrays["custom_forces"] = np.zeros((2, 3))
        frames.append(a)
    path = tmp_path / "custom.xyz"
    write(path, frames, format="extxyz")
    training, validation = split_train_valid(
        path, 0.25, energy_key="custom_energy", forces_key="custom_forces"
    )
    assert len(training) == 3 and len(validation) == 1


def test_malformed_frozen_force_shape_rejected():
    atoms = Atoms("OH")
    atoms.info["REF_energy"] = -1.0
    atoms.arrays["REF_forces"] = np.zeros(2)
    with pytest.raises(ValueError, match="force vector"):
        frame_identity(atoms, "REF_energy", "REF_forces")
