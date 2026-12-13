from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .frequency_optimization import ABSORPTION_MARKERS_GHZ, OptimizationResult, TypicalSurface


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": False,
        }
    )


def _safe_number(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def _save_figure(fig, figures_dir: Path, stem: str, dpi: int, pdf: PdfPages) -> None:
    fig.tight_layout()
    fig.savefig(figures_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(figures_dir / f"{stem}.svg", bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _mark_frequency_guides(ax, result: OptimizationResult, *, annotate: bool = False) -> None:
    config = result.config.plots
    if config.mark_absorption_peaks:
        for frequency, label in ABSORPTION_MARKERS_GHZ:
            if result.frequency_ghz[0] <= frequency <= result.frequency_ghz[-1]:
                ax.axvline(frequency, color="#7F3C8D", linestyle=":", linewidth=0.9, alpha=0.8)
                if annotate:
                    ax.text(
                        frequency,
                        0.98,
                        label,
                        transform=ax.get_xaxis_transform(),
                        rotation=90,
                        va="top",
                        ha="right",
                        fontsize=7,
                        color="#65306F",
                    )
    if config.mark_fog_boundary_ghz and result.frequency_ghz[0] < 200.0 < result.frequency_ghz[-1]:
        ax.axvline(200.0, color="#D62728", linestyle="--", linewidth=1.0, alpha=0.9)
        if annotate:
            ax.text(
                200.0,
                0.98,
                "P.840-9 标准范围上限 200 GHz",
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="right",
                fontsize=7,
                color="#B51F1F",
            )


def _heatmaps(result: OptimizationResult, figures_dir: Path, pdf: PdfPages) -> None:
    config = result.config.plots
    x = result.diameter_m
    y = result.distance_km
    for scenario_index, (scenario_id, scenario_name) in enumerate(
        zip(result.scenario_ids, result.scenario_names)
    ):
        for error_index, error_value in enumerate(result.pointing_errors_deg):
            suffix = f"{scenario_id}_pointing_{_safe_number(float(error_value))}deg"
            best = result.best_frequency_ghz[scenario_index, error_index]
            boundary = result.boundary_optimum_mask[scenario_index, error_index]

            fig, ax = plt.subplots(figsize=(9.2, 6.2))
            mesh = ax.pcolormesh(
                x,
                y,
                best,
                shading="auto",
                cmap="turbo",
                vmin=float(result.frequency_ghz[0]),
                vmax=float(result.frequency_ghz[-1]),
            )
            indices = np.argwhere(boundary)
            if len(indices):
                stride = max(1, int(np.ceil(len(indices) / 3000)))
                shown = indices[::stride]
                ax.scatter(
                    x[shown[:, 1]],
                    y[shown[:, 0]],
                    s=7,
                    marker="x",
                    color="black",
                    linewidths=0.45,
                    label="全局最优位于扫描边界",
                )
                ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
            ax.set_xlabel("两端相同天线口径 D (m)")
            ax.set_ylabel("距离 d (km)")
            ax.set_title(f"距离—口径—最佳频率：{scenario_name}，单端指向误差 {error_value:g}°")
            colorbar = fig.colorbar(mesh, ax=ax)
            colorbar.set_label("最佳频率 $f_{opt}$ (GHz)")
            _save_figure(fig, figures_dir, f"best_frequency_{suffix}", config.png_dpi, pdf)

            fig, ax = plt.subplots(figsize=(9.2, 6.2))
            mesh = ax.pcolormesh(x, y, result.minimum_equivalent_loss_db[scenario_index, error_index], shading="auto", cmap="viridis")
            ax.set_xlabel("两端相同天线口径 D (m)")
            ax.set_ylabel("距离 d (km)")
            ax.set_title(f"距离—口径—最低等效损耗：{scenario_name}，单端指向误差 {error_value:g}°")
            colorbar = fig.colorbar(mesh, ax=ax)
            colorbar.set_label("最低传播—天线等效损耗 (dB)")
            _save_figure(fig, figures_dir, f"minimum_loss_{suffix}", config.png_dpi, pdf)


def _surface_3d(result: OptimizationResult, surface: TypicalSurface, figures_dir: Path, pdf: PdfPages) -> None:
    config = result.config.plots
    frequency_stride = max(1, int(np.ceil(len(surface.frequency_ghz) / 240)))
    distance_stride = max(1, int(np.ceil(len(surface.distance_km) / 120)))
    f = surface.frequency_ghz[::frequency_stride]
    d = surface.distance_km[::distance_stride]
    z = surface.equivalent_loss_db[::frequency_stride, ::distance_stride].T
    grid_f, grid_d = np.meshgrid(f, d)
    visual_ceiling = float(np.nanpercentile(surface.equivalent_loss_db, 99.5))
    visual_floor = float(np.nanmin(surface.equivalent_loss_db))

    fig = plt.figure(figsize=(11.5, 7.4))
    ax = fig.add_subplot(111, projection="3d")
    plotted = ax.plot_surface(
        grid_f,
        grid_d,
        z,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        rcount=min(len(d), 120),
        ccount=min(len(f), 240),
    )
    if np.nanmax(z) > visual_ceiling and visual_ceiling > visual_floor:
        ax.set_zlim(visual_floor, visual_ceiling)
        clipping_note = "（显示上限取全数据 P99.5；完整数值见 NPZ）"
    else:
        clipping_note = ""
    ax.set_xlabel("频率 f (GHz)", labelpad=8)
    ax.set_ylabel("距离 d (km)", labelpad=8)
    ax.set_zlabel("传播—天线等效损耗 (dB)", labelpad=8)
    ax.set_title(
        f"频率—距离—等效损耗三维曲面：{surface.scenario_name}\n"
        f"D={surface.diameter_m:g} m，单端指向误差={surface.pointing_error_deg:g}° {clipping_note}"
    )
    fig.colorbar(plotted, ax=ax, shrink=0.68, pad=0.1, label="等效损耗 (dB)")
    _save_figure(fig, figures_dir, f"surface_3d_{surface.scenario_id}", config.png_dpi, pdf)


def _contour(result: OptimizationResult, surface: TypicalSurface, figures_dir: Path, pdf: PdfPages) -> None:
    config = result.config.plots
    low = float(np.nanpercentile(surface.equivalent_loss_db, 0.5))
    high = float(np.nanpercentile(surface.equivalent_loss_db, 99.0))
    if high <= low:
        high = low + 1.0
    levels = np.linspace(low, high, 55)
    fig, ax = plt.subplots(figsize=(10.8, 6.6))
    contour = ax.contourf(
        surface.frequency_ghz,
        surface.distance_km,
        surface.equivalent_loss_db.T,
        levels=levels,
        cmap="viridis",
        extend="both",
    )
    ax.set_xlabel("频率 f (GHz)")
    ax.set_ylabel("距离 d (km)")
    ax.set_title(
        f"频率—距离等效损耗等高线：{surface.scenario_name}\n"
        f"D={surface.diameter_m:g} m，单端指向误差={surface.pointing_error_deg:g}°；色阶按 P0.5–P99 显示"
    )
    colorbar = fig.colorbar(contour, ax=ax)
    colorbar.set_label("传播—天线等效损耗 (dB)")
    _mark_frequency_guides(ax, result, annotate=True)
    _save_figure(fig, figures_dir, f"contour_{surface.scenario_id}", config.png_dpi, pdf)


def _component_plot(result: OptimizationResult, surface: TypicalSurface, figures_dir: Path, pdf: PdfPages) -> None:
    config = result.config.plots
    distance_index = int(np.argmin(np.abs(surface.distance_km - config.component_distance_km)))
    distance_value = float(surface.distance_km[distance_index])
    f = surface.frequency_ghz
    equivalent = surface.equivalent_loss_db[:, distance_index]
    fspl = surface.fspl_db[:, distance_index]
    gain_net = -2.0 * surface.gain_per_end_dbi
    pointing_net = 2.0 * surface.pointing_loss_per_end_db
    gas = surface.gas_loss_db[:, distance_index]
    rain = surface.rain_loss_db[:, distance_index]
    fog = surface.fog_loss_db[:, distance_index]

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(11.2, 8.0), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
    ax_top.plot(f, equivalent, color="#111111", linewidth=1.6, label="$L_{eq}$")
    ax_top.plot(f, fspl, color="#1F77B4", linewidth=1.0, label="FSPL")
    ax_top.plot(f, gain_net, color="#2CA02C", linewidth=1.0, label="$-G_{Tx}-G_{Rx}$")
    ax_top.set_ylabel("大分量/最终值 (dB)")
    ax_top.grid(True, alpha=0.22)
    ax_top.legend(loc="best", ncol=3, fontsize=8)

    ax_bottom.plot(f, gas, color="#9467BD", linewidth=1.1, label="气体吸收")
    ax_bottom.plot(f, rain, color="#17BECF", linewidth=1.1, label="雨衰")
    ax_bottom.plot(f, fog, color="#8C564B", linewidth=1.1, label="雾衰")
    ax_bottom.plot(f, pointing_net, color="#FF7F0E", linewidth=1.1, label="$L_{point,Tx}+L_{point,Rx}$")
    ax_bottom.set_xlabel("频率 f (GHz)")
    ax_bottom.set_ylabel("传播/指向分量 (dB)")
    ax_bottom.grid(True, alpha=0.22)
    ax_bottom.legend(loc="best", ncol=4, fontsize=8)
    _mark_frequency_guides(ax_top, result, annotate=True)
    _mark_frequency_guides(ax_bottom, result, annotate=False)
    fig.suptitle(
        f"典型切片损耗分量：{surface.scenario_name}，d={distance_value:g} km，"
        f"D={surface.diameter_m:g} m，单端指向误差={surface.pointing_error_deg:g}°\n"
        "两端天线增益按负贡献、两端指向损耗按正贡献绘制"
    )
    _save_figure(fig, figures_dir, f"components_{surface.scenario_id}", config.png_dpi, pdf)


def _coverage_plots(result: OptimizationResult, figures_dir: Path, pdf: PdfPages) -> None:
    config = result.config.plots
    diameter_index = int(np.argmin(np.abs(result.diameter_m - config.representative_diameter_m)))
    error_index = int(np.argmin(np.abs(result.pointing_errors_deg - config.representative_pointing_error_deg)))
    diameter_value = float(result.diameter_m[diameter_index])
    error_value = float(result.pointing_errors_deg[error_index])
    for requested_distance in config.coverage_distances_km:
        distance_index = int(np.argmin(np.abs(result.distance_km - requested_distance)))
        distance_value = float(result.distance_km[distance_index])
        counts = result.coverage_count[error_index, distance_index, diameter_index]
        maximum = int(np.max(counts))
        fig, ax = plt.subplots(figsize=(11.0, 5.6))
        ax.step(result.frequency_ghz, counts, where="mid", color="#1F77B4", linewidth=1.2)
        ax.fill_between(result.frequency_ghz, 0, counts, step="mid", color="#1F77B4", alpha=0.22)
        if maximum:
            ax.axhline(maximum, color="#D62728", linestyle="--", linewidth=0.9, label=f"最大覆盖数={maximum}")
            ax.legend(loc="upper right", fontsize=8)
        ax.set_ylim(-0.15, len(result.scenario_ids) + 0.55)
        ax.set_yticks(range(0, len(result.scenario_ids) + 1))
        ax.set_xlabel("频率 f (GHz)")
        ax.set_ylabel("候选谷区覆盖的气象场景数")
        ax.set_title(
            f"跨场景前 {result.config.top_n} 个谷区覆盖：d={distance_value:g} km，"
            f"D={diameter_value:g} m，单端指向误差={error_value:g}°"
        )
        ax.grid(True, axis="y", alpha=0.25)
        _mark_frequency_guides(ax, result, annotate=True)
        _save_figure(
            fig,
            figures_dir,
            f"coverage_d{_safe_number(distance_value)}km_D{_safe_number(diameter_value)}m_e{_safe_number(error_value)}deg",
            config.png_dpi,
            pdf,
        )


def export_optimization_plots(result: OptimizationResult, figures_dir: Path) -> Path:
    figures_dir = figures_dir.resolve()
    figures_dir.mkdir(parents=True, exist_ok=False)
    _configure_matplotlib()
    pdf_path = figures_dir / "frequency_optimization_all_figures.pdf"
    with PdfPages(pdf_path) as pdf:
        _heatmaps(result, figures_dir, pdf)
        for scenario_id in result.config.plots.representative_scenario_ids:
            surface = result.typical_surfaces.get(scenario_id)
            if surface is None:
                continue
            _surface_3d(result, surface, figures_dir, pdf)
            _contour(result, surface, figures_dir, pdf)
            _component_plot(result, surface, figures_dir, pdf)
        _coverage_plots(result, figures_dir, pdf)
    return pdf_path
