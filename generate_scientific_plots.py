"""Generate synthetic scientific plots and metadata for ML training."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class AxisInfo:
    label: str
    unit: str

    @property
    def full_label(self) -> str:
        return f"{self.label} ({self.unit})"


@dataclass
class TierScenario:
    name: str
    x_axis: AxisInfo
    y_axis: AxisInfo
    base_function: Callable[[np.ndarray, Dict[str, float]], np.ndarray]
    parameter_sampler: Callable[[], Dict[str, float]]
    x_generator: Callable[[], np.ndarray]
    plot_style: str


@dataclass
class Tier2Scenario:
    name: str
    x_axis: AxisInfo
    y_axis: AxisInfo
    series_builders: Sequence[Callable[[], "SeriesDefinition"]]


@dataclass
class SeriesDefinition:
    label: str
    style: Dict[str, str]
    base_function: Callable[[np.ndarray, Dict[str, float]], np.ndarray]
    parameter_sampler: Callable[[], Dict[str, float]]
    x_generator: Callable[[], np.ndarray]


NOISE_RANGE = (0.05, 0.1)  # 5-10%
OUTLIER_PROBABILITY = 0.3
OUTLIER_SCALE = (2.5, 4.0)


def _linear(x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    return params["m"] * x + params["b"]


def _exponential_decay(x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    return params["a"] * np.exp(-x / params["tau"]) + params.get("c", 0.0)


def _gaussian(x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    return params["a"] * np.exp(-((x - params["mu"]) ** 2) / (2 * params["sigma"] ** 2)) + params.get("c", 0.0)


def _sigmoid(x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    return params["L"] / (1 + np.exp(-params["k"] * (x - params["x0"])) )


def _power_law(x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    return params["a"] * np.power(x, params["b"])


def _generate_noisy_series(
    x: np.ndarray, base_y: np.ndarray, rng: random.Random, noise_scale: Tuple[float, float]
) -> Tuple[np.ndarray, float]:
    noise_fraction = rng.uniform(*noise_scale)
    noise = rng.normalvariate(0, 1)
    # create Gaussian noise with per-point scaling
    noisy_y = base_y + rng.gauss(0, noise_fraction) * np.maximum(np.abs(base_y), np.mean(np.abs(base_y)) + 1e-6)
    # we want per-point noise, better using numpy random with seed - use rng for reproducibility
    np_rng = np.random.default_rng(rng.randint(0, 2**32 - 1))
    std = noise_fraction * np.maximum(np.abs(base_y), np.mean(np.abs(base_y)) + 1e-6)
    noisy_y = base_y + np_rng.normal(scale=std)
    return noisy_y, noise_fraction


def _inject_outliers(y: np.ndarray, rng: random.Random) -> List[int]:
    if rng.random() > OUTLIER_PROBABILITY:
        return []
    num_outliers = rng.randint(1, max(1, len(y) // 6))
    indices = rng.sample(range(len(y)), num_outliers)
    for idx in indices:
        scale = rng.uniform(*OUTLIER_SCALE)
        sign = rng.choice([-1, 1])
        y[idx] = y[idx] + sign * scale * (np.std(y) + 1e-6)
    return indices


def _ensure_sorted(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    return x[order], y[order]


def create_tier1_scenarios(rng: random.Random) -> List[TierScenario]:
    def uniform_points(low: float, high: float, count_range: Tuple[int, int]) -> Callable[[], np.ndarray]:
        def _generator() -> np.ndarray:
            count = rng.randint(*count_range)
            return np.linspace(low, high, count)

        return _generator

    scenarios = [
        TierScenario(
            name="Temperature vs Resistivity",
            x_axis=AxisInfo("Temperature", "K"),
            y_axis=AxisInfo("Resistivity", "Ω·cm"),
            base_function=_exponential_decay,
            parameter_sampler=lambda: {"a": rng.uniform(0.1, 5.0), "tau": rng.uniform(100, 500), "c": rng.uniform(0.1, 1.0)},
            x_generator=uniform_points(80, 800, (7, 15)),
            plot_style=rng.choice(["line", "scatter"]),
        ),
        TierScenario(
            name="pH vs Absorbance",
            x_axis=AxisInfo("pH", ""),
            y_axis=AxisInfo("Absorbance", "a.u."),
            base_function=_gaussian,
            parameter_sampler=lambda: {
                "a": rng.uniform(0.5, 1.5),
                "mu": rng.uniform(4, 10),
                "sigma": rng.uniform(0.5, 2.0),
                "c": rng.uniform(0.0, 0.2),
            },
            x_generator=uniform_points(1, 13, (8, 12)),
            plot_style=rng.choice(["line", "scatter"]),
        ),
        TierScenario(
            name="Time vs Voltage",
            x_axis=AxisInfo("Time", "s"),
            y_axis=AxisInfo("Voltage", "V"),
            base_function=_sigmoid,
            parameter_sampler=lambda: {
                "L": rng.uniform(3.0, 12.0),
                "k": rng.uniform(0.1, 1.0),
                "x0": rng.uniform(2.0, 8.0),
            },
            x_generator=uniform_points(0, 20, (6, 15)),
            plot_style=rng.choice(["line", "scatter"]),
        ),
        TierScenario(
            name="Stress vs Strain",
            x_axis=AxisInfo("Strain", "mm/mm"),
            y_axis=AxisInfo("Stress", "MPa"),
            base_function=_linear,
            parameter_sampler=lambda: {"m": rng.uniform(100, 4000), "b": rng.uniform(-20, 20)},
            x_generator=uniform_points(0.0, 0.05, (5, 10)),
            plot_style=rng.choice(["line", "scatter"]),
        ),
        TierScenario(
            name="Concentration vs Reaction Rate",
            x_axis=AxisInfo("Concentration", "mol/L"),
            y_axis=AxisInfo("Reaction Rate", "mol/s"),
            base_function=_power_law,
            parameter_sampler=lambda: {"a": rng.uniform(0.01, 0.5), "b": rng.uniform(0.5, 1.5)},
            x_generator=uniform_points(0.01, 1.0, (6, 14)),
            plot_style=rng.choice(["line", "scatter"]),
        ),
    ]
    return scenarios


def create_tier2_scenarios(rng: random.Random) -> List[Tier2Scenario]:
    def stress_series(label: str, youngs_modulus: float, offset: float) -> SeriesDefinition:
        return SeriesDefinition(
            label=label,
            style={"linestyle": rng.choice(["-", "--", ":"]), "marker": rng.choice(["o", "s", "^", "D"])},
            base_function=_linear,
            parameter_sampler=lambda: {"m": youngs_modulus, "b": offset},
            x_generator=lambda: np.linspace(0.0, 0.06, rng.randint(8, 15)),
        )

    def reaction_rate_series(label: str) -> SeriesDefinition:
        return SeriesDefinition(
            label=label,
            style={"linestyle": rng.choice(["-", "--", "-"]), "marker": rng.choice(["o", "s", "^", "d"])},
            base_function=_sigmoid,
            parameter_sampler=lambda: {
                "L": rng.uniform(0.3, 1.5),
                "k": rng.uniform(2.0, 6.0),
                "x0": rng.uniform(0.1, 0.6),
            },
            x_generator=lambda: np.linspace(0.0, 1.0, rng.randint(6, 12)),
        )

    def absorbance_series(label: str) -> SeriesDefinition:
        return SeriesDefinition(
            label=label,
            style={"linestyle": rng.choice(["-", "--", ":"]), "marker": rng.choice(["o", "s", "^", "v"])},
            base_function=_exponential_decay,
            parameter_sampler=lambda: {
                "a": rng.uniform(0.5, 2.0),
                "tau": rng.uniform(50, 250),
                "c": rng.uniform(0.0, 0.3),
            },
            x_generator=lambda: np.linspace(0, 600, rng.randint(8, 16)),
        )

    scenarios = [
        Tier2Scenario(
            name="Stress vs Strain Comparison",
            x_axis=AxisInfo("Strain", "mm/mm"),
            y_axis=AxisInfo("Stress", "MPa"),
            series_builders=[
                lambda: stress_series("Annealed 700°C", rng.uniform(800, 2000), rng.uniform(-10, 10)),
                lambda: stress_series("As-rolled", rng.uniform(600, 1500), rng.uniform(-15, 15)),
                lambda: stress_series("Quenched", rng.uniform(1200, 3000), rng.uniform(-5, 5)),
            ],
        ),
        Tier2Scenario(
            name="Reaction Rate vs Concentration",
            x_axis=AxisInfo("Concentration", "mol/L"),
            y_axis=AxisInfo("Reaction Rate", "mol/s"),
            series_builders=[
                lambda: reaction_rate_series("Catalyst A"),
                lambda: reaction_rate_series("Catalyst B"),
                lambda: reaction_rate_series("Catalyst C"),
            ],
        ),
        Tier2Scenario(
            name="Absorbance vs Time",
            x_axis=AxisInfo("Time", "s"),
            y_axis=AxisInfo("Absorbance", "a.u."),
            series_builders=[
                lambda: absorbance_series("Catalyst X"),
                lambda: absorbance_series("Catalyst Y"),
            ],
        ),
        Tier2Scenario(
            name="Temperature vs Resistivity Multi-sample",
            x_axis=AxisInfo("Temperature", "°C"),
            y_axis=AxisInfo("Resistivity", "Ω·cm"),
            series_builders=[
                lambda: SeriesDefinition(
                    label="Sample A",
                    style={"linestyle": "-", "marker": rng.choice(["o", "s", "^"])},
                    base_function=_exponential_decay,
                    parameter_sampler=lambda: {"a": rng.uniform(0.5, 2.0), "tau": rng.uniform(150, 400), "c": rng.uniform(0.05, 0.3)},
                    x_generator=lambda: np.linspace(25, 900, rng.randint(8, 14)),
                ),
                lambda: SeriesDefinition(
                    label="Sample B",
                    style={"linestyle": "--", "marker": rng.choice(["d", "v", "^"])},
                    base_function=_exponential_decay,
                    parameter_sampler=lambda: {"a": rng.uniform(0.4, 1.5), "tau": rng.uniform(120, 350), "c": rng.uniform(0.1, 0.4)},
                    x_generator=lambda: np.linspace(25, 900, rng.randint(8, 14)),
                ),
            ],
        ),
    ]
    return scenarios


def _format_metadata_path(base_name: str, output_dir: Path, index: int) -> Tuple[Path, Path]:
    png_path = output_dir / f"{base_name}_{index:04d}.png"
    json_path = output_dir / f"{base_name}_{index:04d}.json"
    return png_path, json_path


def generate_tier1_plot(
    scenario: TierScenario,
    output_dir: Path,
    index: int,
    rng: random.Random,
) -> None:
    x = scenario.x_generator()
    params = scenario.parameter_sampler()
    base_y = scenario.base_function(x, params)
    noisy_y, noise_fraction = _generate_noisy_series(x, base_y, rng, NOISE_RANGE)
    outlier_indices = _inject_outliers(noisy_y, rng)
    x, noisy_y = _ensure_sorted(x, noisy_y)

    fig, ax = plt.subplots(figsize=(6, 4))
    if scenario.plot_style == "line":
        ax.plot(x, noisy_y, marker=rng.choice(["o", "s", "^", "d"]), linestyle="-", linewidth=2)
    else:
        ax.scatter(x, noisy_y, marker=rng.choice(["o", "s", "^", "d"]), s=60)

    ax.set_xlabel(scenario.x_axis.full_label)
    ax.set_ylabel(scenario.y_axis.full_label)
    ax.set_title(scenario.name)
    ax.grid(True, linestyle=":", linewidth=0.5)
    fig.tight_layout()

    png_path, json_path = _format_metadata_path("tier1", output_dir, index)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    metadata = {
        "tier": 1,
        "scenario": scenario.name,
        "x_label": scenario.x_axis.full_label,
        "y_label": scenario.y_axis.full_label,
        "parameters": params,
        "noise_fraction": noise_fraction,
        "outlier_indices": outlier_indices,
        "data": {"x": x.tolist(), "y": noisy_y.tolist()},
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def generate_tier2_plot(
    scenario: Tier2Scenario,
    output_dir: Path,
    index: int,
    rng: random.Random,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    series_metadata = []

    series_count = rng.randint(2, min(4, len(scenario.series_builders)))
    selected_builders = rng.sample(list(scenario.series_builders), series_count)

    for builder in selected_builders:
        definition = builder()
        x = definition.x_generator()
        params = definition.parameter_sampler()
        base_y = definition.base_function(x, params)
        noisy_y, noise_fraction = _generate_noisy_series(x, base_y, rng, NOISE_RANGE)
        outlier_indices = _inject_outliers(noisy_y, rng)
        x, noisy_y = _ensure_sorted(x, noisy_y)
        ax.plot(
            x,
            noisy_y,
            label=definition.label,
            linewidth=2,
            **definition.style,
        )
        series_metadata.append(
            {
                "label": definition.label,
                "parameters": params,
                "style": definition.style,
                "noise_fraction": noise_fraction,
                "outlier_indices": outlier_indices,
                "data": {"x": x.tolist(), "y": noisy_y.tolist()},
            }
        )

    ax.set_xlabel(scenario.x_axis.full_label)
    ax.set_ylabel(scenario.y_axis.full_label)
    ax.set_title(scenario.name)
    ax.legend()
    ax.grid(True, linestyle=":", linewidth=0.5)
    fig.tight_layout()

    png_path, json_path = _format_metadata_path("tier2", output_dir, index)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    metadata = {
        "tier": 2,
        "scenario": scenario.name,
        "x_label": scenario.x_axis.full_label,
        "y_label": scenario.y_axis.full_label,
        "series": series_metadata,
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic scientific plots and metadata.")
    parser.add_argument("output", type=Path, help="Directory where plots and metadata will be saved.")
    parser.add_argument("--tier1", type=int, default=20, help="Number of tier 1 plots to generate.")
    parser.add_argument("--tier2", type=int, default=20, help="Number of tier 2 plots to generate.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    tier1_scenarios = create_tier1_scenarios(rng)
    tier2_scenarios = create_tier2_scenarios(rng)

    for i in range(args.tier1):
        scenario = rng.choice(tier1_scenarios)
        generate_tier1_plot(scenario, output_dir, i + 1, rng)

    for i in range(args.tier2):
        scenario = rng.choice(tier2_scenarios)
        generate_tier2_plot(scenario, output_dir, i + 1, rng)


if __name__ == "__main__":
    main()
