"""Thesis-specified validation, independent of the historical campaign audit."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict

import numpy as np


def frame_identity(atoms, energy_key, forces_key):
    """Fingerprint geometry and reference labels, including ordering and boundary conditions."""
    forces = np.asarray(atoms.arrays[forces_key], dtype=float)
    if (
        len(atoms) == 0
        or forces.shape != (len(atoms), 3)
        or not np.isfinite(forces).all()
    ):
        raise ValueError("reference frames require one finite force vector per atom")
    payload = [
        atoms.numbers.tolist(),
        atoms.positions.tolist(),
        atoms.cell.array.tolist(),
        atoms.pbc.tolist(),
        float(atoms.info[energy_key]),
        np.asarray(atoms.arrays[forces_key]).tolist(),
    ]
    return hashlib.sha256(json.dumps(payload, allow_nan=False).encode()).hexdigest()


def paired_bootstrap(previous, current, replicates=10000, seed=20260802, threshold=2.0):
    """Resample identical frames jointly; pool squared errors over force components."""
    ids = previous.get("frame_ids", [])
    if not ids or ids != current.get("frame_ids") or len(set(ids)) != len(ids):
        raise ValueError(
            "paired bootstrap requires identical unique ordered validation frames"
        )
    a, b = (np.asarray(x["frame_sq"], dtype=float) for x in (previous, current))
    na, nb = (np.asarray(x["frame_n"], dtype=float) for x in (previous, current))
    if any(x.shape != (len(ids),) for x in (a, b, na, nb)):
        raise ValueError("invalid per-frame force statistics")
    if (
        not all(np.isfinite(x).all() for x in (a, b, na, nb))
        or np.any(a < 0)
        or np.any(b < 0)
    ):
        raise ValueError("force statistics must be finite and nonnegative")
    if not np.array_equal(na, nb) or np.any(na <= 0):
        raise ValueError("paired frames must have identical positive component counts")
    if replicates < 1 or seed < 0 or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("invalid bootstrap parameters")
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates)
    for i in range(replicates):
        indices = rng.integers(0, len(ids), len(ids))
        denominator = na[indices].sum()
        deltas[i] = (
            np.sqrt(a[indices].sum() / denominator)
            - np.sqrt(b[indices].sum() / denominator)
        ) * 1000
    ci = np.percentile(deltas, [16, 84]).tolist()
    return {
        "delta_mev_ang": float(
            (np.sqrt(a.sum() / na.sum()) - np.sqrt(b.sum() / nb.sum())) * 1000
        ),
        "ci68": ci,
        "within_threshold": ci[1] < threshold,
        "replicates": replicates,
        "seed": seed,
        "threshold_mev_ang": threshold,
    }


def dimer_screen(model_path, floor_ev):
    """O-H and O-O curves in a 20 Å periodic box, relative to their 3 Å energies."""
    from ase import Atoms
    from mace.calculators import MACECalculator

    calc = MACECalculator(
        model_paths=str(model_path), device="cpu", default_dtype="float64"
    )
    distances = [0.3, 0.5, 0.7, 0.957, 1.3, 1.6, 2.0, 2.5, 3.0]
    curves = {}
    for symbols in ("OH", "OO"):
        energies = []
        for distance in distances:
            atoms = Atoms(
                symbols,
                positions=[[0, 0, 0], [distance, 0, 0]],
                cell=[20] * 3,
                pbc=True,
            )
            atoms.calc = calc
            energies.append(float(atoms.get_potential_energy()))
        if not np.isfinite(energies).all():
            raise ValueError("non-finite dimer energy")
        curves[symbols] = {
            str(r): e - energies[-1] for r, e in zip(distances, energies)
        }
    return {
        "ok": curves["OH"]["2.0"] >= floor_ev,
        "floor_ev": floor_ev,
        "reference_distance_ang": 3.0,
        "curves_ev": curves,
    }


def quality_ok(record):
    validation = record.get("validation") or {}
    test = validation.get("fixed_test") or {}
    value = test.get("force_rmse_mev_ang")
    return (
        isinstance(value, (int, float))
        and (validation.get("stability") or {}).get("ok") is True
        and (validation.get("dimer") or {}).get("ok") is True
        and bool(test.get("frame_ids"))
        and math.isfinite(value)
    )


def accepted_record(records):
    """Return the best eligible candidate in pass order; missing checks fail closed."""
    incumbent = None
    for record in sorted(records, key=lambda r: r["index"]):
        if (
            not record.get("valid_for_promotion")
            or not record.get("model_path")
            or not quality_ok(record)
        ):
            continue
        test = record["validation"]["fixed_test"]
        if incumbent:
            prior = incumbent["validation"]["fixed_test"]
            if test.get("frame_ids") != prior.get("frame_ids"):
                continue
            if test["force_rmse_mev_ang"] >= prior["force_rmse_mev_ang"]:
                continue
        incumbent = record
    return incumbent


def convergence(records, loop):
    """Require consecutive adjacent stable pairs and an eligible final candidate."""
    records = sorted(records, key=lambda r: r["index"])
    counter = 0
    for previous, current in zip(records, records[1:]):
        current.pop("paired_bootstrap", None)
        if current["index"] != previous["index"] + 1 or not all(
            quality_ok(r) for r in (previous, current)
        ):
            counter = 0
            continue
        try:
            result = paired_bootstrap(
                previous["validation"]["fixed_test"],
                current["validation"]["fixed_test"],
                loop.bootstrap_replicates,
                loop.bootstrap_seed,
                loop.plateau_mev_ang,
            )
        except (ValueError, KeyError):
            counter = 0
            continue
        counter = counter + 1 if result["within_threshold"] else 0
        result["consecutive_pairs"] = counter
        current["paired_bootstrap"] = result
    accepted = accepted_record(records)
    return bool(
        records
        and accepted is not None
        and accepted["index"] == records[-1]["index"]
        and counter >= loop.bootstrap_consecutive_passes
    )


def bind_campaign(cfg, manifest, workdir):
    """Freeze scientific settings and reference labels before the first thesis pass."""
    from . import dataset

    existing = manifest.state.get("thesis_protocol")
    if cfg.loop.protocol != "thesis":
        if existing:
            raise ValueError("cannot change the protocol of a thesis campaign")
        return
    path = cfg.resolve_path(cfg.validate_cfg.fixed_test_xyz)
    frames = dataset.read_frames(path)
    if not frames or any(
        not dataset.has_labels(a, cfg.train.energy_key, cfg.train.forces_key)
        for a in frames
    ):
        raise ValueError(
            "thesis protocol requires a complete DFT-labelled frozen test set"
        )
    ids = [
        frame_identity(a, cfg.train.energy_key, cfg.train.forces_key) for a in frames
    ]
    if len(set(ids)) != len(ids) or len(
        {dataset.structure_hash(a) for a in frames}
    ) != len(frames):
        raise ValueError("frozen test set contains duplicate frames")
    settings = {
        name: asdict(getattr(cfg, name))
        for name in (
            "system",
            "dft",
            "generator",
            "explore",
            "subsample",
            "train",
            "validate_cfg",
        )
    }
    settings["loop"] = asdict(cfg.loop)
    for key in ("max_passes", "max_wall_hours"):
        settings["loop"].pop(key)
    signature = {"settings": settings, "frame_ids": ids}
    if existing and existing != signature:
        raise ValueError(
            "thesis settings or frozen test labels changed; start a new workdir"
        )
    if not existing and manifest.state["passes"]:
        raise ValueError("select the thesis protocol in a new campaign workdir")
    overlap = {dataset.structure_hash(a) for a in frames} & dataset.existing_hashes(
        workdir / "dataset.xyz"
    )
    if overlap:
        raise ValueError("frozen validation frames overlap the training dataset")
    if not existing:
        manifest.state["thesis_protocol"] = signature
        manifest.save()
