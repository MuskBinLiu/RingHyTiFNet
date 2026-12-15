"""Generate isolated manuscript inputs only from completed anonymous aggregates."""

import argparse
import json
from pathlib import Path

ORDER = ["FULL", "SCRATCH_FULL", "SCRATCH_RESNET", "SCRATCH_TCN", "NO_FREQ", "NO_DIFF"]
LABEL = {
    "FULL": "Full model",
    "SCRATCH_FULL": "Full model",
    "SCRATCH_RESNET": "ResNet wrapper",
    "SCRATCH_TCN": "TCN wrapper",
    "NO_FREQ": "Without frequency module",
    "NO_DIFF": "Without explicit difference",
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def mean_sd(value):
    return f"{value['mean']:.3f} $\\pm$ {value['sd']:.3f}"


def method_label(method):
    if method == "carry":
        return "Carry-forward"
    if method.startswith("FULL_"):
        return "Full: " + method[5:]
    for configuration, short in [
        ("SCRATCH_FULL", "SF"),
        ("SCRATCH_RESNET", "SR"),
        ("SCRATCH_TCN", "ST"),
        ("NO_FREQ", "NF"),
        ("NO_DIFF", "ND"),
    ]:
        if method.startswith(configuration + "_"):
            stage = method[len(configuration) + 1 :]
            return (
                short
                + ": "
                + {
                    "INITIAL": "initial",
                    "INITIAL_F": "initial+F",
                    "POOLED": "pooled",
                    "POOLED_F": "pooled+F",
                    "BC": "BC",
                }[stage]
            )
    raise ValueError("Unmapped method label")


def paired(data, left, right):
    values = data["candidate_prediction_mean_analysis"]["paired_differences"]
    key = left + "_minus_" + right
    reverse = key not in values
    pair = values[right + "_minus_" + left] if reverse else values[key]
    result = []
    for bp in ("sbp", "dbp"):
        item = pair[bp]["participant_balanced_candidate_mean"]
        point = -item["difference"] if reverse else item["difference"]
        low, high = [-v for v in item["ci95"][::-1]] if reverse else item["ci95"]
        result.append(f"{point:+.3f} (95\\% CI {low:+.3f} to {high:+.3f})")
    return " / ".join(result)


def render(summary, seeds):
    need(
        summary["status"] == "completed"
        and summary["configuration_fold_seed_runs"] == 125
        and summary["prior_full_runs"] == 25
        and summary["inputs"]["input_files_unchanged"],
        "Final full-grid audit required",
    )
    need(
        len(seeds) == 5 and [s["seed"] for s in seeds] == list(range(20261126, 20261131)),
        "All five seed summaries required",
    )
    need(
        all(
            s["status"] == "five_fold_oof_complete"
            and s["participants"] == 184
            and s["windows"] == 4368
            and s["contract_sha256"] == summary["contract_sha256"]
            for s in seeds
        ),
        "Seed gate mismatch",
    )
    main = [
        r"% Generated from the complete audited125-run architecture comparison. Do not hand-edit numbers.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exploratory fixed-budget architecture and initialization controls. Participant-balanced reconstructed-candidate MAE (mmHg), mean $\pm$ sample SD across five target-training seeds. Predictions were averaged within each candidate before errors were calculated. All rows use184 participants and663 reconstructed candidates; candidate identities are not verified original cuff IDs.}",
        r"\label{tab:revision_architecture_main}",
        r"\begin{tabular}{llrr}",
        r"\hline",
        r"Model & Initialization & SBP & DBP \\",
        r"\hline",
    ]
    for configuration in ORDER:
        method = "FULL_PDAF" if configuration == "FULL" else configuration + "_POOLED_F"
        values = summary["candidate_prediction_mean_analysis"]["methods"][method]
        init = "Random" if configuration.startswith("SCRATCH_") else "Fixed source"
        main.append(
            f"{LABEL[configuration]} & {init} & "
            + " & ".join(
                mean_sd(values[bp]["participant_balanced_candidate_mean_mae_across_seeds"])
                for bp in ("sbp", "dbp")
            )
            + r" \\"
        )
    main += [
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
        "We conducted retrospective exploratory controls after the original full-model reanalysis. The five configurations each completed five participant folds and five target-training seeds. Source-initialized ablations retained the exact compatible weights from one fixed full-model source checkpoint and repeated target-domain and individual adaptation; they were not independently pretrained reduced architectures. The scratch controls began with random weights and used the same target calibration-label budget and fixed optimization recipe. The archived ResNet and TCN backbones were adapted to a shared paired-reference wrapper; they are representative fixed-budget controls rather than separately optimized reproductions of published models.",
        "",
        "For participant-balanced candidate MAE, removing the frequency module changed SBP / DBP error relative to the full source-initialized model by "
        + paired(summary, "NO_FREQ_POOLED_F", "FULL_PDAF")
        + " mmHg. Removing the explicit difference module changed error by "
        + paired(summary, "NO_DIFF_POOLED_F", "FULL_PDAF")
        + " mmHg.",
        "",
        "Random initialization of the full architecture, compared with the fixed source initialization, changed error by "
        + paired(summary, "SCRATCH_FULL_POOLED_F", "FULL_PDAF")
        + " mmHg. The scratch ResNet and TCN wrappers, relative to the scratch full architecture, changed error by "
        + paired(summary, "SCRATCH_RESNET_POOLED_F", "SCRATCH_FULL_POOLED_F")
        + " and "
        + paired(summary, "SCRATCH_TCN_POOLED_F", "SCRATCH_FULL_POOLED_F")
        + " mmHg, respectively.",
        "",
        "All differences are left-model MAE minus comparator MAE, so negative values favor the left model. Confidence intervals use2,000 paired whole-participant bootstrap resamples of the mean absolute losses across target seeds, without averaging predictions into an ensemble. They are conditional on these fitted models, the fixed source checkpoint and reconstructed candidate groups, and are not adjusted for multiple comparisons. Complete stage-level window and candidate results, seed-specific estimates and training-selection summaries are provided in the supplementary material.",
    ]
    sup = [
        r"% Requires the longtable package in the parent document.",
        r"\subsection*{Complete architecture and initialization controls}",
        "All125 new configuration--fold--seed runs and25 reused full-model runs passed completion, prediction-key, manifest, source and code-provenance checks before test prediction values were read. State and selection consistency was audited for initial and selected pooled states and both personal-overlay stages, including epoch0 eligibility, strict improvement, early stopping, frozen buffers and exact personal parameter masks. This audit did not repeat forward predictions, retrain the models or replay every optimization gradient.",
        "",
        "Table abbreviations: SF, scratch full architecture; SR, scratch ResNet wrapper; ST, scratch TCN wrapper; NF, source-initialized model without frequency module; ND, source-initialized model without explicit difference module. Full P/PF/PDA/PDAF/BC correspond to INITIAL/INITIAL-F/POOLED/POOLED-F/BC for the new controls.",
        "",
        r"\begingroup\small\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{lrrrr}",
        r"\caption{Complete31-method OOF MAE results, mean $\pm$ sample SD over five target seeds. Window and candidate metrics both average within participant before averaging participants. Candidate metrics average predictions before errors.}\\",
        r"\hline Method & Window SBP & Window DBP & Candidate SBP & Candidate DBP \\ \hline",
        r"\endfirsthead",
        r"\hline Method & Window SBP & Window DBP & Candidate SBP & Candidate DBP \\ \hline",
        r"\endhead",
    ]
    for method in summary["methods"]:
        windows = summary["methods"][method]
        candidates = summary["candidate_prediction_mean_analysis"]["methods"][method]
        cells = [mean_sd(windows[bp]["subject_balanced_mae_across_seeds"]) for bp in ("sbp", "dbp")]
        cells += [
            mean_sd(candidates[bp]["participant_balanced_candidate_mean_mae_across_seeds"])
            for bp in ("sbp", "dbp")
        ]
        sup.append(method_label(method) + " & " + " & ".join(cells) + r" \\")
    sup += [
        r"\hline",
        r"\end{longtable}",
        "",
        r"\begin{longtable}{lrrrrr}",
        r"\caption{Seed-specific participant-balanced candidate MAE (SBP / DBP, mmHg) for every stage. Column labels are target-training seeds; source pretraining was not repeated.}\\",
        r"\hline Method &20261126&20261127&20261128&20261129&20261130\\\hline",
        r"\endfirsthead",
        r"\hline Method &20261126&20261127&20261128&20261129&20261130\\\hline",
        r"\endhead",
    ]
    for method in summary["methods"]:
        cells = []
        for seed in seeds:
            e = seed["candidate_prediction_mean_analysis"]["methods"][method]
            cells.append(
                " / ".join(
                    f"{e[bp]['participant_balanced_candidate_mean_mae']:.3f}"
                    for bp in ("sbp", "dbp")
                )
            )
        sup.append(method_label(method) + " & " + " & ".join(cells) + r" \\")
    sup += [
        r"\hline",
        r"\end{longtable}",
        "",
        r"\begin{longtable}{llrrrr}",
        r"\caption{Actual training-selection summaries. Epochs are median[min,max]; personal counts pool920 participant--seed fits per configuration/stage, not920 independent people.}\\",
        r"\hline Configuration &Stage&Epochs run&Selected epoch&Epoch0 selected&At cap\\\hline",
        r"\endfirsthead",
        r"\hline Configuration &Stage&Epochs run&Selected epoch&Epoch0 selected&At cap\\\hline",
        r"\endhead",
    ]

    def span(value):
        return f"{value['median']:g}[{value['min']},{value['max']}]"

    for configuration, audit in summary["training_audit"].items():
        sup.append(
            r"\texttt{\detokenize{"
            + configuration
            + "}} & Pooled & "
            + f"{span(audit['pooled_epochs_run'])} & {span(audit['pooled_best_epoch'])} & {audit['pooled_epoch0_selected']}/25 & {audit['pooled_at_cap']}/25"
            + r" \\"
        )
        for stage, e in audit["personal"].items():
            sup.append(
                r"\texttt{\detokenize{"
                + configuration
                + "}} & "
                + r"\texttt{\detokenize{"
                + stage
                + "}} & "
                + f"{span(e['epochs_run'])} & {span(e['best_epoch'])} & {e['epoch0_selected']}/920 & {e['at_cap']}/920"
                + r" \\"
            )
    sup += [
        r"\hline",
        r"\end{longtable}",
        r"\endgroup",
        "",
        "The full anonymous JSON retains unit-weighted metrics, the separate window-absolute-error-before-group-averaging secondary metric, every planned paired contrast and its confidence interval, same/other reference-finger and posture subsets, and the unchanged within-participant correlation, direction and absolute-BP-change strata. These descriptive subgroups overlap and are not evidence of causal posture or finger effects. Source-lineage and reconstructed-cuff limitations remain unchanged.",
    ]
    # Readability-only spacing in generated prose/captions.
    clean = (
        lambda text: text.replace("All125", "All 125")
        .replace("and25", "and 25")
        .replace("use184", "use 184")
        .replace("and663", "and 663")
        .replace("use2,000", "use 2,000")
        .replace("Complete31", "Complete 31")
        .replace("pool920", "pool 920")
        .replace("not920", "not 920")
    )
    return clean("\n".join(main) + "\n"), clean("\n".join(sup) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    read = lambda path: json.loads(path.read_text(encoding="utf-8-sig"))
    data = read(args.aggregate_dir / "aggregate_summary.json")
    seeds = [read(args.aggregate_dir / f"seed_{s}_summary.json") for s in range(20261126, 20261131)]
    main_text, supplement = render(data, seeds)
    need(not args.out_dir.exists(), "Refuse to overwrite manuscript snippets")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for name, text in [
        ("architecture_results.tex", main_text),
        ("architecture_supplement.tex", supplement),
    ]:
        with (args.out_dir / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    print(
        json.dumps(
            {
                "status": "passed",
                "outputs": ["architecture_results.tex", "architecture_supplement.tex"],
            }
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"Study command stopped ({type(exc).__name__}). Check the protected paths and protocol inputs."
        ) from None
