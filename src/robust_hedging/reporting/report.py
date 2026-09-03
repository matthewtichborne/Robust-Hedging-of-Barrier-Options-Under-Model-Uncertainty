"""Build publication assets without rerunning or modifying the frozen experiment."""

# Ruff's E501 check is intentionally disabled for literal SVG and LaTeX templates.
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

Metric = dict[str, Any]

STRATEGY_LABELS = {
    "no_hedge": "No hedge",
    "vanilla_black_scholes_delta": "Vanilla BS delta",
    "continuous_black_scholes_barrier_delta": "Continuous BS barrier delta",
    "frozen_ridge_minimum_variance": "Ridge minimum variance",
    "fixed_nominal_neural": "Nominal neural",
    "confirmation_selected_robust_neural": "Robust neural",
}

STRATEGY_ORDER = tuple(STRATEGY_LABELS)

CATEGORY_LABELS = {
    "nominal_heston": "Nominal Heston",
    "heston_interpolation": "Heston interpolation",
    "heston_corners": "Heston corners",
    "heston_single_boundary_extrapolation": "Heston extrapolation",
    "bates_low_intensity": "Bates low intensity",
    "bates_high_intensity": "Bates high intensity",
    "bates_negative_jump": "Bates negative jump",
    "bates_symmetric_control": "Bates symmetric control",
    "regime_persistent_high": "Persistent-high regime",
    "regime_late_transition": "Late-transition regime",
}

PRIMARY_CONTEXT = (
    "Final; 24 held-out environments; 3 independent seeds and 60,000 paths per "
    "environment; 5-bp one-way cost; 63 rebalances; barrier 120; hedge-only loss "
    "centred by each shared payoff sample."
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(rows: list[Metric], field: str) -> float:
    return sum(float(row[field]) for row in rows) / len(rows)


def _primary(rows: list[Metric]) -> list[Metric]:
    return [
        row
        for row in rows
        if row["barrier"] == 120.0 and row["rebalance_steps"] == 63 and row["cost_rate"] == 0.0005
    ]


def _subset(
    rows: list[Metric],
    *,
    strategy: str | None = None,
    category: str | None = None,
    environment_id: str | None = None,
) -> list[Metric]:
    return [
        row
        for row in rows
        if (strategy is None or row["strategy"] == strategy)
        and (category is None or row["category"] == category)
        and (environment_id is None or row["environment_id"] == environment_id)
    ]


def _escape_latex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
    }
    return "".join(replacements.get(char, char) for char in value)


def _validate_frozen_inputs(root: Path, metrics: list[Metric], headline: list[Metric]) -> None:
    if len(metrics) != 3456:
        raise ValueError(f"expected 3,456 frozen metric rows, found {len(metrics):,}")
    if len(headline) != len(STRATEGY_ORDER):
        raise ValueError("frozen headline strategy count changed")
    if {row["strategy"] for row in headline} != set(STRATEGY_ORDER):
        raise ValueError("frozen headline strategy schema changed")
    primary = _primary(metrics)
    if len(primary) != 144 or len({row["environment_id"] for row in primary}) != 24:
        raise ValueError("primary final slice no longer has 6 strategies by 24 environments")
    audit = _read_json(root / "reports/final/final_access.json")
    for filename in ("metrics.json", "paired_comparisons.json", "headline.json"):
        path = root / "reports/final" / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != audit["output_sha256"][filename]:
            raise ValueError(f"frozen artifact hash mismatch: {filename}")


def _latex_table(headers: list[str], rows: list[list[str]], widths: str) -> str:
    head = " & ".join(headers) + r" \\ \midrule"
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return (
        f"\\begin{{tabular}}{{{widths}}}\n\\toprule\n{head}\n{body}\n\\bottomrule\n\\end{{tabular}}"
    )


def _table_block(label: str, caption: str, context: str, tabular: str) -> str:
    return (
        "\\begin{table}[H]\n\\centering\n"
        "\\captionsetup{font=small,skip=4pt}\n"
        f"\\caption{{{caption}}}\n\\label{{tab:{label}}}\n"
        "\\begingroup\n\\small\n"
        "\\renewcommand{\\arraystretch}{1.12}\n"
        "\\setlength{\\tabcolsep}{5pt}\n"
        f"\\begin{{adjustbox}}{{max width=\\linewidth,center}}\n{tabular}\n"
        "\\end{adjustbox}\n\\par\\smallskip\n"
        f"\\parbox{{0.96\\linewidth}}{{\\footnotesize \\textit{{Context:}} {context}}}\n"
        "\\endgroup\n"
        "\\end{table}\n"
    )


def _build_latex_tables(metrics: list[Metric], headline: list[Metric]) -> str:
    primary = _primary(metrics)
    context = _escape_latex(PRIMARY_CONTEXT)
    blocks: list[str] = []

    validation_rows = [
        ["GBM exact lognormal", "100,000 / 1", "21", "Call error -0.951 SE; pass"],
        ["Barrier BS oracle", "30,000 / 1", "63", r"Price diff. $8.88\times10^{-15}$; pass"],
        ["Heston QE-M", "30,000 / 1", "21/63/252", "Martingale and Fourier checks; pass"],
        ["Bates QE-M+jumps", "30,000 / 1", "63", "Poisson, martingale, Fourier checks; pass"],
        ["Regime switching", "30,000 / 1", "63", "Transitions, occupancy, martingale; pass"],
    ]
    blocks.append(
        _table_block(
            "validation",
            "Generator parameters and validation evidence.",
            "Development validation; rows state paths/seeds and steps. Cost and premium are not applicable to generator tests. Full tolerances and seeded outputs are in the validation summary.",
            _latex_table(
                ["Component", "Paths/seeds", "Steps", "Evidence"], validation_rows, "llll"
            ),
        )
    )

    definitions = [
        ["No hedge", "0", "Zero stock position"],
        ["Vanilla BS delta", "0", "Analytic European delta, $\\sigma=20\\%$"],
        ["Barrier BS delta", "0", "Continuous up-and-out delta, $\\sigma=20\\%$"],
        ["Ridge minimum variance", "189", "63 date-specific linear coefficients"],
        ["Nominal neural", "1,377", "Two 32-unit SiLU layers; variance observed"],
        ["Robust neural", "1,377", "Equal architecture; latent variance; $\\beta=2$"],
    ]
    blocks.append(
        _table_block(
            "strategies",
            "Strategy definitions and parameter counts.",
            context,
            _latex_table(["Strategy", "Parameters", "Definition"], definitions, "lrl"),
        )
    )

    nominal_rows = []
    for strategy in STRATEGY_ORDER:
        row = _subset(primary, strategy=strategy, environment_id="nominal_heston_01")[0]
        nominal_rows.append(
            [
                STRATEGY_LABELS[strategy],
                f"{row['cvar_95']:.4f}",
                f"{row['centered_error_rmse']:.4f}",
                f"{row['mean_turnover']:.4f}",
            ]
        )
    blocks.append(
        _table_block(
            "nominal",
            "Nominal-environment performance.",
            context,
            _latex_table(["Strategy", "CVaR95", "RMSE", "Turnover"], nominal_rows, "lrrr"),
        )
    )

    heston_categories = (
        "heston_interpolation",
        "heston_corners",
        "heston_single_boundary_extrapolation",
    )
    heston_rows = []
    for strategy in STRATEGY_ORDER:
        heston_rows.append(
            [STRATEGY_LABELS[strategy]]
            + [
                f"{_mean(_subset(primary, strategy=strategy, category=category), 'cvar_95'):.4f}"
                for category in heston_categories
            ]
        )
    blocks.append(
        _table_block(
            "heston",
            "Held-out Heston mean CVaR95 by category.",
            context,
            _latex_table(
                ["Strategy", "Interpolation", "Corners", "Extrapolation"], heston_rows, "lrrr"
            ),
        )
    )

    bates_categories = tuple(key for key in CATEGORY_LABELS if key.startswith("bates_"))
    regime_categories = tuple(key for key in CATEGORY_LABELS if key.startswith("regime_"))
    stress_rows = []
    for strategy in STRATEGY_ORDER:
        bates = [
            row
            for row in _subset(primary, strategy=strategy)
            if row["category"] in bates_categories
        ]
        regime = [
            row
            for row in _subset(primary, strategy=strategy)
            if row["category"] in regime_categories
        ]
        stress_rows.append(
            [
                STRATEGY_LABELS[strategy],
                f"{_mean(bates, 'cvar_95'):.4f}",
                f"{_mean(regime, 'cvar_95'):.4f}",
            ]
        )
    blocks.append(
        _table_block(
            "stresses",
            "Unseen Bates and regime-switching mean CVaR95.",
            context,
            _latex_table(["Strategy", "Bates", "Regime"], stress_rows, "lrr"),
        )
    )

    headline_by_strategy = {row["strategy"]: row for row in headline}
    worst_rows = []
    for strategy in STRATEGY_ORDER:
        row = headline_by_strategy[strategy]
        worst_rows.append(
            [
                STRATEGY_LABELS[strategy],
                f"{row['mean_environment_cvar_95']:.4f}",
                f"{row['worst_environment_cvar_95']:.4f}",
                f"[{row['worst_environment_ci_lower']:.4f}, {row['worst_environment_ci_upper']:.4f}]",
            ]
        )
    blocks.append(
        _table_block(
            "worst",
            "Mean and worst-environment CVaR95 with cluster intervals.",
            context
            + " Worst intervals propagate the environment maximum over 2,000 seed-cluster bootstrap resamples.",
            _latex_table(["Strategy", "Mean", "Worst", "Worst 95\\% CI"], worst_rows, "lrrl"),
        )
    )

    cost_rows = []
    for strategy in STRATEGY_ORDER:
        rows = _subset(primary, strategy=strategy)
        cost_rows.append(
            [
                STRATEGY_LABELS[strategy],
                f"{_mean(rows, 'mean_turnover'):.4f}",
                f"{_mean(rows, 'mean_transaction_cost'):.4f}",
            ]
        )
    blocks.append(
        _table_block(
            "costs",
            "Transaction costs and turnover.",
            context,
            _latex_table(["Strategy", "Mean turnover", "Mean cost"], cost_rows, "lrr"),
        )
    )

    robustness_rows = []
    for barrier in (115.0, 120.0, 130.0):
        for steps in (21, 63):
            fields = []
            for strategy in ("fixed_nominal_neural", "confirmation_selected_robust_neural"):
                rows = [
                    row
                    for row in metrics
                    if row["barrier"] == barrier
                    and row["rebalance_steps"] == steps
                    and row["cost_rate"] == 0.0005
                    and row["strategy"] == strategy
                ]
                fields.append(f"{_mean(rows, 'cvar_95'):.4f}")
            robustness_rows.append([f"{barrier:.0f}", str(steps), *fields])
    blocks.append(
        _table_block(
            "contracts",
            "Robustness by monitoring frequency and barrier specification.",
            "Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; hedge-only loss centred by each shared payoff sample. Monitoring frequency and barrier are shown by row.",
            _latex_table(["Barrier", "Rebalances", "Nominal", "Robust"], robustness_rows, "rrrr"),
        )
    )
    return "\n".join(blocks)


def _build_frontier_figure(headline: list[Metric]) -> str:
    colors = ["gray", "blue", "teal", "orange", "purple", "red"]
    plots = []
    for color, strategy in zip(colors, STRATEGY_ORDER, strict=True):
        row = next(item for item in headline if item["strategy"] == strategy)
        label = _escape_latex(STRATEGY_LABELS[strategy])
        plots.append(
            f"\\addplot+[only marks, mark=*, mark size=2.7pt, {color}] coordinates {{({row['mean_environment_cvar_95']:.6f},{row['worst_environment_cvar_95']:.6f})}};\n"
            f"\\addlegendentry{{{label}}}"
        )
    return (
        """\\begin{tikzpicture}
\\begin{axis}[
  width=0.94\\linewidth,height=7.0cm,
  xlabel={Mean environment CVaR95},ylabel={Worst environment CVaR95},
  xmin=6.8,xmax=12.6,ymin=9.5,ymax=22.0,
  grid=major,legend style={font=\\scriptsize,at={(0.5,-0.24)},anchor=north,legend columns=2}
]
"""
        + "\n".join(plots)
        + "\n\\end{axis}\n\\end{tikzpicture}\n"
    )


def _build_category_figure(metrics: list[Metric]) -> str:
    primary = _primary(metrics)
    coords_nominal = []
    coords_robust = []
    symbols = []
    for index, category in enumerate(CATEGORY_LABELS):
        symbols.append(_escape_latex(CATEGORY_LABELS[category]))
        coords_nominal.append(
            f"({_mean(_subset(primary, strategy='fixed_nominal_neural', category=category), 'cvar_95'):.6f},{index})"
        )
        coords_robust.append(
            f"({_mean(_subset(primary, strategy='confirmation_selected_robust_neural', category=category), 'cvar_95'):.6f},{index})"
        )
    labels = ",".join("{" + value + "}" for value in symbols)
    return f"""\\begin{{tikzpicture}}
\\begin{{axis}}[
  xbar,bar width=4pt,width=0.78\\linewidth,height=8.3cm,
  xlabel={{Mean CVaR95}},xmin=4.5,xmax=12.0,
  ytick={{0,...,9}},yticklabels={{{labels}}},
  yticklabel style={{font=\\scriptsize}},grid=major,
  legend style={{font=\\small,at={{(0.98,0.98)}},anchor=north east,legend columns=1}}
]
\\addplot+[fill=purple!65] coordinates {{{" ".join(coords_nominal)}}};
\\addlegendentry{{Nominal neural}}
\\addplot+[fill=red!65] coordinates {{{" ".join(coords_robust)}}};
\\addlegendentry{{Robust neural}}
\\end{{axis}}
\\end{{tikzpicture}}
"""


def _build_cost_figure(metrics: list[Metric]) -> str:
    series = []
    for color, strategy in (
        ("purple", "fixed_nominal_neural"),
        ("red", "confirmation_selected_robust_neural"),
    ):
        points = []
        for cost in (0.0, 0.0001, 0.0005, 0.001):
            rows = [
                row
                for row in metrics
                if row["barrier"] == 120.0
                and row["rebalance_steps"] == 63
                and row["cost_rate"] == cost
                and row["strategy"] == strategy
            ]
            points.append(f"({_mean(rows, 'mean_turnover'):.6f},{_mean(rows, 'cvar_95'):.6f})")
        series.append(
            f"\\addplot+[mark=*,thick,{color}] coordinates {{{' '.join(points)}}};\n"
            f"\\addlegendentry{{{_escape_latex(STRATEGY_LABELS[strategy])}}}"
        )
    return (
        """\\begin{tikzpicture}
\\begin{axis}[
  width=0.9\\linewidth,height=6.5cm,
  xlabel={Mean turnover},ylabel={Mean environment CVaR95},
  grid=major,legend style={font=\\small,at={(0.5,-0.2)},anchor=north,legend columns=2}
]
"""
        + "\n".join(series)
        + "\n\\end{axis}\n\\end{tikzpicture}\n"
    )


def _architecture_svg() -> str:
    boxes = [
        (45, 165, 190, 90, "Frozen design", "question, metrics, seeds"),
        (280, 55, 190, 90, "Validated models", "GBM, Heston, Bates, regime"),
        (280, 275, 190, 90, "Self-financing ledger", "costs, liquidation, P&amp;L"),
        (515, 55, 190, 90, "Frozen strategies", "classical, ridge, neural"),
        (515, 275, 190, 90, "Final stress manifest", "24 untouched environments"),
        (750, 165, 190, 90, "Paired evaluation", "common paths, 3 seeds"),
        (985, 165, 170, 90, "Evidence", "CVaR, CIs, report"),
    ]
    rects = []
    for x, y, width, height, title, subtitle in boxes:
        rects.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="12" class="box"/>'
            f'<text x="{x + width / 2}" y="{y + 37}" class="title">{title}</text>'
            f'<text x="{x + width / 2}" y="{y + 62}" class="sub">{subtitle}</text>'
        )
    arrows = [
        (235, 190, 280, 100),
        (235, 230, 280, 320),
        (470, 100, 515, 100),
        (470, 320, 515, 320),
        (705, 100, 750, 190),
        (705, 320, 750, 230),
        (940, 210, 985, 210),
    ]
    lines = [
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="arrow"/>'
        for x1, y1, x2, y2 in arrows
    ]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="420" viewBox="0 0 1200 420" role="img" aria-labelledby="title desc">
<title id="title">Robust barrier hedging research architecture</title>
<desc id="desc">Frozen research design flows through validated simulation and self-financing accounting into frozen strategies and an untouched stress manifest, followed by paired evaluation and evidence.</desc>
<defs><marker id="head" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto"><polygon points="0 0,10 3.5,0 7" fill="#52606d"/></marker></defs>
<style>.box{{fill:#f5f7fa;stroke:#186faf;stroke-width:2}}.title{{font:600 17px system-ui,sans-serif;text-anchor:middle;fill:#102a43}}.sub{{font:14px system-ui,sans-serif;text-anchor:middle;fill:#486581}}.arrow{{stroke:#52606d;stroke-width:2;marker-end:url(#head)}}</style>
<rect width="1200" height="420" fill="white"/>{"".join(lines)}{"".join(rects)}</svg>"""


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
        + ["| " + " | ".join(row) + " |" for row in rows]
    )


def _build_result_tables_markdown(metrics: list[Metric], headline: list[Metric]) -> str:
    primary = _primary(metrics)
    lines = [
        "# Final result tables",
        "",
        "Generated deterministically from the immutable Phase 11 JSON artifacts. Lower CVaR is better.",
        "",
    ]
    table_sections: list[tuple[str, str, list[str], list[list[str]]]] = []
    table_sections.append(
        (
            "1. Generator parameters and validation results",
            "Development validation; path/seed counts and steps appear by row. Costs and premiums are not applicable.",
            ["Component", "Paths / seeds", "Steps", "Evidence"],
            [
                ["GBM exact lognormal", "100,000 / 1", "21", "Call error -0.951 SE; pass"],
                ["Barrier BS oracle", "30,000 / 1", "63", "Price difference 8.88e-15; pass"],
                ["Heston QE-M", "30,000 / 1", "21/63/252", "Martingale and Fourier checks; pass"],
                [
                    "Bates QE-M plus jumps",
                    "30,000 / 1",
                    "63",
                    "Poisson, martingale, Fourier checks; pass",
                ],
                [
                    "Regime switching",
                    "30,000 / 1",
                    "63",
                    "Transitions, occupancy, martingale; pass",
                ],
            ],
        )
    )
    table_sections.append(
        (
            "2. Strategy definitions and parameter counts",
            PRIMARY_CONTEXT,
            ["Strategy", "Parameters", "Definition"],
            [
                ["No hedge", "0", "Zero stock position"],
                ["Vanilla BS delta", "0", "Analytic European delta, sigma 20%"],
                ["Barrier BS delta", "0", "Continuous up-and-out delta, sigma 20%"],
                ["Ridge minimum variance", "189", "63 date-specific linear coefficients"],
                ["Nominal neural", "1,377", "Two 32-unit SiLU layers; variance observed"],
                ["Robust neural", "1,377", "Equal architecture; latent variance; beta 2"],
            ],
        )
    )
    nominal = []
    for strategy in STRATEGY_ORDER:
        row = _subset(primary, strategy=strategy, environment_id="nominal_heston_01")[0]
        nominal.append(
            [
                STRATEGY_LABELS[strategy],
                f"{row['cvar_95']:.4f}",
                f"{row['centered_error_rmse']:.4f}",
                f"{row['mean_turnover']:.4f}",
            ]
        )
    table_sections.append(
        (
            "3. Nominal-environment performance",
            PRIMARY_CONTEXT,
            ["Strategy", "CVaR95", "RMSE", "Turnover"],
            nominal,
        )
    )
    heston = []
    for strategy in STRATEGY_ORDER:
        heston.append(
            [STRATEGY_LABELS[strategy]]
            + [
                f"{_mean(_subset(primary, strategy=strategy, category=c), 'cvar_95'):.4f}"
                for c in (
                    "heston_interpolation",
                    "heston_corners",
                    "heston_single_boundary_extrapolation",
                )
            ]
        )
    table_sections.append(
        (
            "4. Held-out Heston performance",
            PRIMARY_CONTEXT,
            ["Strategy", "Interpolation", "Corners", "Extrapolation"],
            heston,
        )
    )
    bates_categories = tuple(key for key in CATEGORY_LABELS if key.startswith("bates_"))
    regime_categories = tuple(key for key in CATEGORY_LABELS if key.startswith("regime_"))
    stresses = []
    for strategy in STRATEGY_ORDER:
        rows = _subset(primary, strategy=strategy)
        stresses.append(
            [
                STRATEGY_LABELS[strategy],
                f"{_mean([r for r in rows if r['category'] in bates_categories], 'cvar_95'):.4f}",
                f"{_mean([r for r in rows if r['category'] in regime_categories], 'cvar_95'):.4f}",
            ]
        )
    table_sections.append(
        (
            "5. Bates and regime-switching performance",
            PRIMARY_CONTEXT,
            ["Strategy", "Bates mean CVaR95", "Regime mean CVaR95"],
            stresses,
        )
    )
    by_strategy = {row["strategy"]: row for row in headline}
    worst = [
        [
            STRATEGY_LABELS[s],
            f"{by_strategy[s]['mean_environment_cvar_95']:.4f}",
            f"{by_strategy[s]['worst_environment_cvar_95']:.4f}",
            f"[{by_strategy[s]['worst_environment_ci_lower']:.4f}, {by_strategy[s]['worst_environment_ci_upper']:.4f}]",
        ]
        for s in STRATEGY_ORDER
    ]
    table_sections.append(
        (
            "6. Worst-environment CVaR with confidence intervals",
            PRIMARY_CONTEXT + " CIs use 2,000 path-seed-cluster bootstrap resamples.",
            ["Strategy", "Mean CVaR95", "Worst CVaR95", "Worst 95% CI"],
            worst,
        )
    )
    costs = [
        [
            STRATEGY_LABELS[s],
            f"{_mean(_subset(primary, strategy=s), 'mean_turnover'):.4f}",
            f"{_mean(_subset(primary, strategy=s), 'mean_transaction_cost'):.4f}",
        ]
        for s in STRATEGY_ORDER
    ]
    table_sections.append(
        (
            "7. Transaction costs and turnover",
            PRIMARY_CONTEXT,
            ["Strategy", "Mean turnover", "Mean cost"],
            costs,
        )
    )
    robustness = []
    for barrier in (115.0, 120.0, 130.0):
        for steps in (21, 63):
            values = []
            for strategy in ("fixed_nominal_neural", "confirmation_selected_robust_neural"):
                rows = [
                    r
                    for r in metrics
                    if r["barrier"] == barrier
                    and r["rebalance_steps"] == steps
                    and r["cost_rate"] == 0.0005
                    and r["strategy"] == strategy
                ]
                values.append(f"{_mean(rows, 'cvar_95'):.4f}")
            robustness.append([f"{barrier:.0f}", str(steps), *values])
    contract_context = "Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; hedge-only loss centred by each shared payoff sample."
    table_sections.append(
        (
            "8. Robustness by monitoring frequency and contract specification",
            contract_context,
            ["Barrier", "Rebalances", "Nominal CVaR95", "Robust CVaR95"],
            robustness,
        )
    )
    for title, context, headers, markdown_rows in table_sections:
        lines.extend(
            [
                f"## {title}",
                "",
                f"Context: {context}",
                "",
                _markdown_table(headers, markdown_rows),
                "",
            ]
        )
    lines.extend(
        [
            "The immutable source artifacts are `reports/final/metrics.json`, `reports/final/headline.json`, and `reports/final/paired_comparisons.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def build_report(root: Path, *, compile_pdf: bool = True) -> dict[str, str]:
    """Generate report inputs from frozen results and optionally compile the paper."""
    root = root.resolve()
    metrics = _read_json(root / "reports/final/metrics.json")
    headline = _read_json(root / "reports/final/headline.json")
    _validate_frozen_inputs(root, metrics, headline)

    outputs = {
        "tables": root / "paper/tables/core_tables.tex",
        "frontier": root / "paper/figures/final_frontier.tex",
        "categories": root / "paper/figures/model_family.tex",
        "costs": root / "paper/figures/cost_turnover.tex",
        "architecture": root / "docs/architecture.svg",
        "result_tables": root / "docs/final_result_tables.md",
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    outputs["tables"].write_text(_build_latex_tables(metrics, headline), encoding="utf-8")
    outputs["frontier"].write_text(_build_frontier_figure(headline), encoding="utf-8")
    outputs["categories"].write_text(_build_category_figure(metrics), encoding="utf-8")
    outputs["costs"].write_text(_build_cost_figure(metrics), encoding="utf-8")
    outputs["architecture"].write_text(_architecture_svg(), encoding="utf-8")
    outputs["result_tables"].write_text(
        _build_result_tables_markdown(metrics, headline), encoding="utf-8"
    )

    if compile_pdf:
        output_dir = root / "output/pdf"
        output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-outdir=../output/pdf",
                "main.tex",
            ],
            cwd=root / "paper",
            check=True,
        )
        source_pdf = output_dir / "main.pdf"
        final_pdf = output_dir / "robust_barrier_hedging_report.pdf"
        source_pdf.replace(final_pdf)
        for suffix in ("aux", "bbl", "blg", "fdb_latexmk", "fls", "log", "out", "toc"):
            candidate = output_dir / f"main.{suffix}"
            candidate.unlink(missing_ok=True)
        outputs["pdf"] = final_pdf
    return {name: str(path.relative_to(root)) for name, path in outputs.items()}
