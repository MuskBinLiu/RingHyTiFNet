"""ID-free statistical figures. No participant tables or signal exports."""

from pathlib import Path
import numpy as np
from statistics_core import require


def plot_analysis(folder, name, data, report, private, font):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from statistics import NormalDist

    font = Path(font).resolve(strict=True)
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    require(family == "Times New Roman", "Exact Times New Roman font required; no silent fallback")
    style = {
        "font.family": family,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    }
    methods = list(report["methods"])
    predictions = private["first_seed_predictions"]
    output = []

    def save(fig, suffix, caption):
        for extension in ("png", "pdf", "svg"):
            path = Path(folder) / f"{name}_{suffix}.{extension}"
            require(not path.exists(), "Refuse figure overwrite")
            fig.savefig(path, dpi=300, facecolor="white")
            output.append(path.name)
        plt.close(fig)
        output.append({"caption": caption, "basename": f"{name}_{suffix}"})

    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
        colors = ["#0072B2", "#000000", "#D55E00", "#009E73", "#CC79A7", "#6A4C93"]
        lines = ["-", "--", "-.", ":", (0, (5, 2, 1, 2)), (0, (2, 2))]
        for method, color, line in zip(methods, colors, lines):
            for j, ax in enumerate(axes):
                values = np.sort(private["person_mae"][method][:, j])
                ax.step(
                    values,
                    np.arange(1, len(values) + 1) / len(values),
                    where="post",
                    color=color,
                    linestyle=line,
                    label=method,
                    linewidth=1.5,
                )
        for j, ax in enumerate(axes):
            ax.set(
                xlabel="Per-participant MAE (mmHg)",
                ylabel="Cumulative participant fraction",
                title=("SBP", "DBP")[j],
                xlim=(0, None),
                ylim=(0, 1.01),
            )
            ax.grid(alpha=0.18)
        axes[1].legend(loc="lower right")
        save(
            fig,
            "participant_mae_ecdf",
            "Empirical distribution of per-participant MAE. Predictions are averaged within each analysis unit, absolute errors are averaged within participant, then losses across all five target-training seeds. Every participant has equal weight; no prediction ensemble. IDs are omitted.",
        )

        # A prespecified first target seed provides visual points, never a chosen best seed.
        fig, axes = plt.subplots(
            len(methods), 2, figsize=(7.2, 2.3 * len(methods)), layout="constrained"
        )
        combined = np.concatenate([p - data["truth"] for p in predictions.values()], axis=0)
        y_min, y_max = combined.min(axis=0), combined.max(axis=0)
        pair_means = np.concatenate([(p + data["truth"]) / 2 for p in predictions.values()], axis=0)
        x_min, x_max = pair_means.min(axis=0), pair_means.max(axis=0)
        for method in methods:
            for j, bp in enumerate(("sbp", "dbp")):
                ba = report["per_seed"][0][method][bp]["repeated_measure_loa"]
                y_min[j] = min(y_min[j], ba["ci95"]["lower_loa"][0])
                y_max[j] = max(y_max[j], ba["ci95"]["upper_loa"][1])
        for i, method in enumerate(methods):
            for j, ax in enumerate(axes[i]):
                x = (predictions[method][:, j] + data["truth"][:, j]) / 2
                e = predictions[method][:, j] - data["truth"][:, j]
                # Hexagons are counts of analysis units; no hidden outlier filtering.
                artist = ax.hexbin(x, e, gridsize=35, mincnt=1, cmap="cividis", linewidths=0)
                ba = report["per_seed"][0][method][("sbp", "dbp")[j]]["repeated_measure_loa"]
                for key, line in (("bias", "-"), ("lower_loa", "--"), ("upper_loa", "--")):
                    ax.axhline(ba[key], color="#B24700", linestyle=line, linewidth=1.1)
                    ax.axhspan(*ba["ci95"][key], color="#B24700", alpha=0.10)
                low, high = y_min[j], y_max[j]
                span = max(high - low, 1)
                ax.set(
                    ylim=(low - 0.03 * span, high + 0.03 * span),
                    xlim=(x_min[j] - 1, x_max[j] + 1),
                    xlabel="Mean of prediction and reference (mmHg)",
                    ylabel="Prediction − reference (mmHg)",
                    title=f"{method}, {('SBP', 'DBP')[j]}: bias {ba['bias']:.2f}\nLoA [{ba['lower_loa']:.2f}, {ba['upper_loa']:.2f}]",
                )
                fig.colorbar(artist, ax=ax, label="Analysis units", fraction=0.04, pad=0.02)
        save(
            fig,
            "repeated_measures_bland_altman",
            "Repeated-measures Bland–Altman displays for target seed 20261126, selected by the protocol before this analysis. Each hexagon counts candidate means (Static) or nonoverlapping nominal30s block means (Dynamic); prediction-minus-reference differences are shown. Solid bias and dashed LoA use unequal-repeat-count ANOVA; shaded bands are whole-participant percentile bootstrap95% CIs,2000 draws. All five seeds are reported in JSON. LoA assume an adequate random-participant variance model; shaded CIs do not eliminate serial dependence or heteroscedasticity limitations. All observations are retained within plotted limits.",
        )

        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6), layout="constrained")
        for j in range(2):
            e = predictions["PDAF"][:, j] - data["truth"][:, j]
            ordered = np.sort(e)
            q = np.asarray([NormalDist().inv_cdf(p) for p in (np.arange(len(e)) + 0.5) / len(e)])
            axes[0, j].plot(q, ordered, ".", color="#0072B2", markersize=2)
            axes[0, j].set(
                xlabel="Standard-normal quantile",
                ylabel="Signed error (mmHg)",
                title=("SBP", "DBP")[j] + " PDAF quantiles",
            )
            levels, sd = [], []
            for person in np.unique(data["subject_id"]):
                ix = np.flatnonzero(data["subject_id"] == person)
                if len(ix) >= 2:
                    levels.append(
                        float(((predictions["PDAF"][ix, j] + data["truth"][ix, j]) / 2).mean())
                    )
                    sd.append(float(e[ix].std(ddof=1)))
            axes[1, j].plot(
                levels, sd, "o", markerfacecolor="none", markeredgecolor="#0072B2", markersize=3
            )
            axes[1, j].set(
                xlabel="Participant mean of measurement pair (mmHg)",
                ylabel="Within-participant error SD (mmHg)",
                ylim=(0, None),
            )
        save(
            fig,
            "loa_diagnostics",
            "Descriptive PDAF diagnostics for target seed20261126: signed-error normal quantiles and within-participant error SD against mean measurement level. Participants with fewer than two analysis units have no within-person SD and are counted separately in JSON. These plots diagnose, rather than prove, normality or constant variance. Per-person serial-correlation distributions and pooled centered adjacent correlation are reported for every seed and method in JSON.",
        )
    return {
        "font_family": family,
        "font_file_name": font.name,
        "files_and_captions": output,
        "dpi": 300,
        "publication_layout_status": "General revision figures; venue-specific final sizing pending integration",
        "privacy": "No subject IDs, raw waveforms, timestamps or keyed participant tables exported",
    }
