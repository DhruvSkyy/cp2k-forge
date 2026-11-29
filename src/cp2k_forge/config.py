"""Campaign configuration: load and validate the YAML that drives a pipeline run.

The config is intentionally explicit and flat-ish so a non-expert can edit one file
(`configs/water_tmd.yaml`) and change DFT level, the explore T/density grid, the
target model size, and the convergence tolerances without touching code.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SystemConfig:
    name: str
    seed_xyz: str
    elements: list[str]
    cell_abc: list[float]


@dataclass
class DFTConfig:
    functional: str = "revPBE"
    vdw: str = "dftd3"

    dispersion_ref: str = "revPBE"
    d3_damping: str = "zero"

    cutoff_ry: float = 400.0
    rel_cutoff_ry: float = 50.0
    basis_set: str = "TZV2P-MOLOPT-GTH"
    potential: str = "GTH-PBE"
    eps_scf: float = 1.0e-6
    max_scf: int = 20

    mode: str = "gga"
    hf_fraction: float = 0.25
    hfx_cutoff_radius_ang: float = 6.0

    eps_schwarz: float = 1.0e-6
    hfx_max_memory_mb: int = 2400
    admm_basis: str = "cpFIT3"
    admm_basis_overrides: dict = field(default_factory=dict)

    admm_purification: str = "MO_DIAG"
    admm_exch_correction_func: str = "PBEX"

    charge: int = 0

    uks: bool = False

    cp2k_bin: str = "cp2k.psmp"
    cp2k_ranks: int = 4
    label_workers: int = 1

    backend: str = "cp2k"
    mock_model: str = "mace-mp-0"
    mock_device: str = "cpu"


@dataclass
class GeneratorConfig:
    model: str = "mace-mp-0"
    dispersion: bool = True
    device: str = "cpu"
    engine: str = "ase"

    enable_cueq: bool = False


@dataclass
class ExploreConfig:
    temperatures_k: list[float] = field(default_factory=lambda: [250, 270, 290, 310])
    density_scales: list[float] = field(default_factory=lambda: [0.95, 1.0, 1.05])
    md_workers: int = 1

    pressures_bar: list[float] | None = None

    warm_start_cells: bool = False
    warm_equilibration_steps: int | None = None

    ensemble: str = "NPT"

    steps: int = 10000

    timestep_fs: float = 0.5
    sample_every: int = 50

    equilibration_steps: int = 200

    pressure_bar: float = 1.0
    compressibility_au: float = 4.57e-5
    friction: float = 0.01
    deuterium_masses: bool = False

    density_min_gcc: float = 0.6
    density_max_gcc: float = 1.3
    clamp_patience: int = 5

    sample_mode: str = "decorrelation"
    decorrelation_observable: str = "hbond"
    target_uncorrelated: int = 100
    min_sample_every_fs: float = 1000.0

    on_undersample: str = "warn"

    n_replicas: int = 1
    velocity_seed_base: int = 0

    barostat: str = "berendsen"
    nvt_thermostat: str = "langevin"
    tdamp_fs: float = 100.0
    pdamp_fs: float = 1000.0


@dataclass
class SubsampleConfig:
    n_per_pass: int = 200
    n_first_pass: int | None = None

    method: str = "fps"
    min_frames: int = 50
    enabled: bool = True

    dataset_aware: bool = False
    selection_seed: int = 0


@dataclass
class TrainConfig:
    mace_run_train_bin: str = "mace_run_train"
    device: str = "cpu"
    seed: int = 1

    num_channels: int = 64
    max_ell: int = 2
    r_max: float = 5.0
    num_interactions: int = 2
    batch_size: int = 5
    max_num_epochs: int = 200
    valid_fraction: float = 0.1
    stress_weight: float = 0.0

    energy_key: str = "REF_energy"
    forces_key: str = "REF_forces"
    stress_key: str = "REF_stress"

    pair_repulsion: bool = False
    pair_repulsion_until_pass: int = 0

    e0s_mode: str = "average"
    e0s_file: str | None = None

    lr: float = 0.01
    ema: bool = True
    ema_decay: float = 0.99
    swa: bool = False
    start_swa: int | None = None
    swa_energy_weight: float = 1000.0
    patience: int | None = None
    eval_interval: int | None = None

    warm_start: bool = False
    warm_lr: float | None = None
    cold_epochs: int | None = None

    enable_cueq: bool = False


@dataclass
class LoopConfig:
    protocol: str = "legacy"
    plateau_mev_ang: float = 2.0
    bootstrap_replicates: int = 10000
    bootstrap_seed: int = 20260802
    bootstrap_consecutive_passes: int = 2
    max_passes: int = 5
    force_rmse_tol_mev_ang: float = 40.0
    density_tol_gcc: float = 0.005
    min_rel_improvement_force: float = 0.0

    force_score_converged_pct: float | None = None
    rdf_converged_pct: float | None = None
    vdos_converged_pct: float | None = None
    density_anchor_gcc: float | None = None
    density_anchor_tol_gcc: float | None = None
    consecutive_passes: int = 1

    promote_min_force_pct: float = 0.0
    promote_density_window_gcc: list[float] = field(
        default_factory=lambda: [0.87, 1.10]
    )

    max_wall_hours: float | None = None


@dataclass
class ValidateConfig:
    """AML-style accuracy scorecard (Schran et al. 2021) run after each training pass.

    Produces percentage scores for force RMSE, RDF match and VDOS match, plus density,
    for the current model (and, optionally, the previous-iteration model so progress is
    visible pass-to-pass). RDF/VDOS scoring needs a reference trajectory/spectrum; when
    the reference paths are unset the corresponding score is skipped with a note.
    """

    dimer_oh_floor_ev: float | None = None
    enabled: bool = True
    n_dft_spotcheck: int = 10
    spotcheck_md_steps: int = 2000

    spotcheck_temperature_k: float = 300.0
    validate_previous_model: bool = True

    fixed_test_xyz: str | None = None

    testset_mode: str = "fixed"
    testset_increment: int = 5
    testset_pool_xyz: str | None = None

    nvt_cell_abc: list[float] | None = None
    rdf_ref_xyz: str | None = None
    vdos_ref_npy: str | None = None
    rdf_pairs: list = field(
        default_factory=lambda: [["O", "O"], ["O", "H"], ["H", "H"]]
    )
    rdf_r_max: float = 6.0
    rdf_nbins: int = 120
    vdos_enabled: bool = False

    vdos_md_steps: int = 20000
    vdos_temperature_k: float = 300.0
    vdos_rdf_stride: int = 100

    density_probe_steps: int = 2000
    density_probe_temperature_k: float | None = None

    density_ref_gcc: float | None = None
    goo_peak_r_ref: float | None = None
    goo_peak_h_ref: float | None = None

    stability_min_oo_ang: float = 2.0
    stability_min_oh_ang: float = 0.7

    stability_min_any_ang: float = 0.5

    published_reference: dict | None = None


@dataclass
class ShowcaseConfig:
    temperatures_k: list[float] = field(
        default_factory=lambda: [250, 260, 270, 277, 285, 295, 310, 320]
    )
    pressure_bar: float = 1.0
    steps: int = 100000
    equilibration_steps: int = 20000
    timestep_fs: float = 0.5

    barostat: str = "mtk"


@dataclass
class Config:
    system: SystemConfig
    dft: DFTConfig = field(default_factory=DFTConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    explore: ExploreConfig = field(default_factory=ExploreConfig)
    subsample: SubsampleConfig = field(default_factory=SubsampleConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    validate_cfg: ValidateConfig = field(default_factory=ValidateConfig)
    showcase: ShowcaseConfig = field(default_factory=ShowcaseConfig)
    workdir: str = "runs/water_tmd"

    config_dir: str | None = None

    def resolve_path(self, path: str | Path) -> Path:
        """Resolve a user-supplied input path from the config.

        Absolute paths pass through. Relative paths anchor at the directory of the
        loaded YAML (falling back to the cwd for an in-memory config).
        """
        p = Path(path)
        if p.is_absolute():
            return p
        base = Path(self.config_dir) if self.config_dir else Path.cwd()
        return (base / p).resolve()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        import yaml

        raw = yaml.safe_load(Path(path).read_text())
        if not isinstance(raw, dict) or "system" not in raw:
            raise ValueError(
                f"{path}: config must be a mapping with a 'system' section"
            )

        def build(dc_type, section: dict[str, Any]):
            known = {f.name for f in dataclasses.fields(dc_type)}
            unknown = set(section) - known
            if unknown:
                raise ValueError(f"{dc_type.__name__}: unknown keys {sorted(unknown)}")
            return dc_type(**section)

        cfg = cls(
            system=build(SystemConfig, raw["system"]),
            dft=build(DFTConfig, raw.get("dft", {})),
            generator=build(GeneratorConfig, raw.get("generator", {})),
            explore=build(ExploreConfig, raw.get("explore", {})),
            subsample=build(SubsampleConfig, raw.get("subsample", {})),
            train=build(TrainConfig, raw.get("train", {})),
            loop=build(LoopConfig, raw.get("loop", {})),
            validate_cfg=build(ValidateConfig, raw.get("validate", {})),
            showcase=build(ShowcaseConfig, raw.get("showcase", {})),
            workdir=raw.get("workdir", "runs/water_tmd"),
            config_dir=str(Path(path).resolve().parent),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        import math

        if self.loop.protocol not in ("legacy", "thesis"):
            raise ValueError("loop.protocol must be legacy or thesis")
        if self.loop.protocol == "thesis":
            v = self.validate_cfg
            if not v.enabled or not v.fixed_test_xyz or v.testset_mode != "fixed":
                raise ValueError(
                    "thesis protocol requires enabled validation and a frozen fixed_test_xyz"
                )
            if self.dft.backend != "cp2k":
                raise ValueError("thesis protocol requires real CP2K labels")
            if v.dimer_oh_floor_ev is None or not math.isfinite(v.dimer_oh_floor_ev):
                raise ValueError(
                    "thesis protocol requires an explicit finite dimer_oh_floor_ev"
                )
            if not {"H", "O"}.issubset(self.system.elements):
                raise ValueError("the thesis O-H dimer protocol requires H and O")
            if v.spotcheck_md_steps < 1:
                raise ValueError("thesis protocol requires own-model stability MD")
            if self.loop.bootstrap_replicates < 1 or self.loop.bootstrap_seed < 0:
                raise ValueError("invalid bootstrap replicates or seed")
            if self.loop.bootstrap_consecutive_passes < 2:
                raise ValueError(
                    "thesis protocol requires at least two consecutive comparisons"
                )
            if (
                not math.isfinite(self.loop.plateau_mev_ang)
                or self.loop.plateau_mev_ang <= 0
            ):
                raise ValueError("plateau_mev_ang must be finite and positive")

        for owner in (self.generator, self.train):
            if str(owner.device).lower() == "gpu":
                owner.device = "cuda"
        if len(self.system.cell_abc) != 3:
            raise ValueError(
                "system.cell_abc must have three entries (orthorhombic box)"
            )
        if not self.explore.temperatures_k:
            raise ValueError("explore.temperatures_k must be non-empty")
        if self.subsample.n_per_pass < self.subsample.min_frames:
            raise ValueError("subsample.n_per_pass must be >= subsample.min_frames")
        if (
            self.subsample.n_first_pass is not None
            and self.subsample.n_first_pass < self.subsample.min_frames
        ):
            raise ValueError("subsample.n_first_pass must be >= subsample.min_frames")
        if self.explore.ensemble.upper() not in ("NVT", "NPT"):
            raise ValueError("explore.ensemble must be 'NVT' or 'NPT'")
        if self.explore.sample_mode not in ("decorrelation", "fixed"):
            raise ValueError("explore.sample_mode must be 'decorrelation' or 'fixed'")
        if self.explore.on_undersample not in ("warn", "fail"):
            raise ValueError("explore.on_undersample must be 'warn' or 'fail'")
        if self.explore.n_replicas < 1:
            raise ValueError("explore.n_replicas must be >= 1")
        for owner, name in ((self.explore, "explore"), (self.showcase, "showcase")):
            if owner.barostat not in ("berendsen", "mtk"):
                raise ValueError(f"{name}.barostat must be 'berendsen' or 'mtk'")
        if (
            self.explore.sample_mode == "decorrelation"
            and self.explore.decorrelation_observable == "hbond"
            and "O" not in self.system.elements
        ):
            raise ValueError(
                "explore.decorrelation_observable 'hbond' needs O in system.elements; "
                "use 'energy' (or 'density' for NPT) for this system"
            )
        if self.explore.nvt_thermostat not in ("langevin", "bussi"):
            raise ValueError("explore.nvt_thermostat must be 'langevin' or 'bussi'")
        if self.subsample.method not in ("fps", "direct", "random", "none"):
            raise ValueError(
                "subsample.method must be 'fps', 'direct', 'random' or 'none'"
            )
        if self.dft.backend not in ("cp2k", "mock_foundation"):
            raise ValueError("dft.backend must be 'cp2k' or 'mock_foundation'")
        if self.dft.mode not in ("gga", "hybrid"):
            raise ValueError("dft.mode must be 'gga' or 'hybrid'")
        if self.dft.vdw not in ("dftd3", "none"):
            raise ValueError("dft.vdw must be 'dftd3' or 'none'")
        if self.dft.mode == "hybrid":

            half_min_cell = min(self.system.cell_abc) / 2.0
            if self.dft.hfx_cutoff_radius_ang >= half_min_cell:
                raise ValueError(
                    f"dft.hfx_cutoff_radius_ang={self.dft.hfx_cutoff_radius_ang} must "
                    f"be < min(system.cell_abc)/2 = {half_min_cell:.3f} A "
                    "(truncated Coulomb)"
                )
            if not (0.0 < self.dft.hf_fraction <= 1.0):
                raise ValueError("dft.hf_fraction must be in (0, 1]")

            ex = self.explore
            if ex.ensemble.upper() == "NPT" and ex.density_max_gcc:

                l_seed = min(self.system.cell_abc)
                l_at_max = l_seed / ex.density_max_gcc ** (1.0 / 3.0)
                if l_at_max <= 2.0 * self.dft.hfx_cutoff_radius_ang + 0.2:
                    raise ValueError(
                        f"explore.density_max_gcc={ex.density_max_gcc} lets NPT cells "
                        f"shrink to ~{l_at_max:.2f} A < 2 x hfx_cutoff_radius + margin "
                        f"({2 * self.dft.hfx_cutoff_radius_ang + 0.2:.2f} A): such "
                        "frames cannot be labelled with this truncated-Coulomb radius. "
                        "Lower density_max_gcc or hfx_cutoff_radius_ang."
                    )
        if self.generator.engine not in ("ase", "cp2k-backend", "symmetrix"):
            raise ValueError(
                "generator.engine must be 'ase' (default) or 'cp2k-backend' (needs the MACE "
                f"backend build); got {self.generator.engine!r}"
            )
        if self.train.e0s_mode not in ("average", "isolated", "file"):
            raise ValueError("train.e0s_mode must be 'average', 'isolated' or 'file'")
        if self.train.e0s_mode == "file" and not self.train.e0s_file:
            raise ValueError("train.e0s_mode='file' requires train.e0s_file")
        if len(self.loop.promote_density_window_gcc) != 2:
            raise ValueError("loop.promote_density_window_gcc must be [lo, hi]")
        if not self.generator.dispersion:

            print(
                "NOTE: generator.dispersion is off; verify dispersion treatment for your sampler."
            )

        ex = self.explore
        if ex.sample_mode == "decorrelation":
            frame_dt_fs = ex.timestep_fs * ex.sample_every
            interval_frames_floor = max(
                1, math.ceil(ex.min_sample_every_fs / frame_dt_fs)
            )
            steps_required = ex.equilibration_steps + ex.sample_every * (
                1 + (ex.target_uncorrelated - 1) * interval_frames_floor
            )
            if ex.steps < steps_required:
                msg = (
                    f"explore.steps={ex.steps} cannot yield "
                    f"target_uncorrelated={ex.target_uncorrelated} frames/cell at the "
                    f"{ex.min_sample_every_fs:.0f} fs floor: needs >= {steps_required} "
                    f"steps ({ex.equilibration_steps} equilibration + "
                    f"{ex.target_uncorrelated} frames spaced "
                    f"{interval_frames_floor * frame_dt_fs:.0f} fs)"
                )
                if ex.on_undersample == "fail":
                    raise ValueError(msg)
                print(f"WARNING: {msg}")
