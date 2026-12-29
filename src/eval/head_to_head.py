"""Generate 2027 Golden Globes forecasts and three-way head-to-head comparison artifacts.

FIREWALL GUARANTEE:
Read-only baselines (`Swarm v1.2.0`, `Kalshi`, `Polymarket`) are joined ONLY inside
this post-prediction reporting module — strictly AFTER Models 1 & 2 have been trained
on <= 2026 historical data and have generated their 2027 probabilities.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.build_features import FEATURE_DESCRIPTIONS


SHORT_FEATURE_LABELS: dict[str, str] = {
    "film_total_gg_noms": "Total GG noms",
    "film_has_director_nod": "Director nod",
    "film_has_screenplay_nod": "Screenplay nod",
    "film_missing_dir_and_sp": "Missing Dir+Screenplay",
    "film_has_picture_nod": "Picture nod",
    "film_acting_noms_count": "Acting noms count",
    "film_is_non_english_nod": "Non-English nod",
    "person_double_nom_flag": "Double-nominated person",
    "person_other_acting_or_dir_nom_flag": "Other Act/Dir nod (vote split)",
    "num_nominees_in_race": "Race size",
    "film_noms_race_rank": "Noms rank in race",
    "film_noms_race_share": "Noms share in race",
    "film_noms_race_zscore": "Noms z-score vs field",
    "film_noms_minus_race_max": "Gap to top-nom film",
    "is_sole_noms_leader": "Sole noms leader",
    "film_has_picture_nod_vs_race_avg": "Picture nod vs rivals",
    "picture_x_missing_dir_and_sp": "Picture missing Dir+SP",
    "acting_x_has_picture_nod": "Acting w/ Picture nod",
    "fest_in_competition": "Cannes/Venice/Berlin Comp",
    "fest_top_prize_won": "Palme/Lion/Bear winner",
    "fest_major_jury_prize_won": "Major fest Jury Prize",
    "fest_director_prize_won": "Fest Best Director win",
    "fest_acting_prize_won": "Fest Acting prize win",
    "fest_any_prize_won": "Any fest prize win",
    "fest_prize_relative_to_race": "Fest prize vs rivals",
    "critics_big3_exact_win_count": "Big-3 Critics exact wins",
    "critics_big3_any_exact_win": "Won NYFCC/LAFCA/NBR",
    "critics_big3_film_win_count": "Film Big-3 Best Film wins",
    "critics_lafca_runner_up": "LAFCA runner-up",
    "nbr_top_ten_flag": "NBR Top 10 Film",
    "cca_nom_same_role": "Critics' Choice nod",
    "cca_film_pic_nom": "CCA Picture nod",
    "critics_exact_wins_vs_race_avg": "Big-3 Critics wins vs field",
    "cca_nom_vs_race_avg": "CCA nod vs field",
    "rt_score_race_zscore": "RT Tomatometer vs field",
    "rt_score_minus_race_max": "RT gap to race leader",
    "film_duration_zscore_race": "Runtime vs field",
    "is_q4_release": "Q4 release (Oct–Dec)",
    "is_english_language": "English-language film",
    "is_us_production": "US production",
    "is_major_prestige_distributor": "Major prestige distributor",
    "prior_gg_noms_count": "Prior GG noms",
    "prior_gg_wins_count": "Prior GG wins",
    "has_prior_gg_win": "Prior GG winner",
    "years_since_last_gg_win_capped": "Years since GG win",
    "won_gg_recently_3yr": "Recent GG win (<=3yr)",
    "is_overdue_veteran": "Overdue veteran (3+ noms, 0 wins)",
    "is_post_hfpa_era": "Post-HFPA era",
    "post_hfpa_x_non_english": "Post-HFPA Non-English",
}


def format_driver(driver: dict[str, Any]) -> str:
    """Format a single nominee ML driver in compact plain English."""
    feat = driver["feature"]
    label = SHORT_FEATURE_LABELS.get(feat, feat)
    val = driver["value"]
    contrib = driver["contribution"]
    sign = "+" if contrib >= 0 else ""

    if abs(val - round(val)) < 1e-6 and feat not in {
        "film_noms_race_share",
        "film_noms_race_zscore",
        "film_has_picture_nod_vs_race_avg",
        "fest_prize_relative_to_race",
        "years_since_last_gg_win_capped",
    }:
        val_str = str(int(round(val)))
    else:
        val_str = f"{val:.2f}"
    return f"{sign}{contrib:.2f} {label} ({val_str})"


def build_2027_head_to_head(
    pred_2027_df: pd.DataFrame,
    baselines_2027_df: pd.DataFrame,
    primary_model_key: str,
    drivers_by_row_id: dict[int, list[dict[str, Any]]],
    cv_summary: dict[str, Any],
    model_weights_df: pd.DataFrame,
    gbm_importances_df: pd.DataFrame,
    audit_dict: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Combine 2027 ML predictions with read-only baselines and build JSON + Markdown outputs."""
    merged = pred_2027_df.merge(
        baselines_2027_df[
            [
                "row_id",
                "baseline_nominee_id",
                "baseline_name",
                "swarm_v1_2_pct",
                "swarm_v1_2_vote_share_pct",
                "kalshi_pct",
                "kalshi_norm_pct",
                "polymarket_pct",
            ]
        ],
        on="row_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(pred_2027_df):
        raise ValueError(
            f"Head-to-head join mismatch: {len(merged)} vs {len(pred_2027_df)} rows"
        )

    primary_col = f"prob_{primary_model_key}"
    cat_order = [c["id"] for c in config["categories"]]
    cat_display_map = {c["id"]: c["display_name"] for c in config["categories"]}

    categories_payload: list[dict[str, Any]] = []
    all_disagreements: list[dict[str, Any]] = []

    for cid in cat_order:
        sub = merged[merged["category_id"] == cid].copy()
        sub = sub.sort_values(primary_col, ascending=False)

        nominees_list: list[dict[str, Any]] = []
        for _, r in sub.iterrows():
            rid = int(r["row_id"])
            ml_pct = round(100.0 * float(r[primary_col]), 1)
            lr_pct = round(100.0 * float(r["prob_model_1_logistic"]), 1)
            gbm_pct = round(100.0 * float(r["prob_model_2_lightgbm"]), 1)
            swarm_pct = round(float(r["swarm_v1_2_pct"]), 1)
            kalshi_pct = round(float(r["kalshi_pct"]), 1) if pd.notna(r["kalshi_pct"]) else None
            kalshi_norm_pct = (
                round(float(r["kalshi_norm_pct"]), 1) if pd.notna(r["kalshi_norm_pct"]) else None
            )
            poly_pct = (
                round(float(r["polymarket_pct"]), 1) if pd.notna(r["polymarket_pct"]) else None
            )

            delta_kalshi = round(ml_pct - kalshi_pct, 1) if kalshi_pct is not None else None
            delta_swarm = round(ml_pct - swarm_pct, 1)

            # Biggest disagreement for this nominee across Kalshi & Swarm
            diffs = []
            if delta_kalshi is not None:
                diffs.append(("vs Kalshi", delta_kalshi))
            diffs.append(("vs Swarm", delta_swarm))
            if poly_pct is not None:
                diffs.append(("vs Poly", round(ml_pct - poly_pct, 1)))
            biggest_label, biggest_val = max(diffs, key=lambda t: abs(t[1]))

            drivers = drivers_by_row_id.get(rid, [])
            drivers_text = [format_driver(d) for d in drivers]

            nom_entry = {
                "row_id": rid,
                "baseline_nominee_id": str(r["baseline_nominee_id"]),
                "nominee": str(r["baseline_name"]),
                "film": str(r["film"]),
                "imdb": str(r["imdb"]),
                "ml_primary_pct": ml_pct,
                "model_1_logistic_pct": lr_pct,
                "model_2_lightgbm_pct": gbm_pct,
                "swarm_v1_2_pct": swarm_pct,
                "kalshi_pct": kalshi_pct,
                "kalshi_vig_free_pct": kalshi_norm_pct,
                "polymarket_pct": poly_pct,
                "delta_ml_vs_kalshi_pp": delta_kalshi,
                "delta_ml_vs_swarm_pp": delta_swarm,
                "biggest_disagreement": f"{biggest_val:+.1f} pp ({biggest_label})",
                "top_3_ml_drivers": drivers,
                "top_3_ml_drivers_text": drivers_text,
            }
            nominees_list.append(nom_entry)

            all_disagreements.append(
                {
                    "category_id": cid,
                    "category_display": cat_display_map[cid],
                    "nominee": str(r["baseline_name"]),
                    "film": str(r["film"]),
                    "ml_primary_pct": ml_pct,
                    "swarm_v1_2_pct": swarm_pct,
                    "kalshi_pct": kalshi_pct,
                    "polymarket_pct": poly_pct,
                    "delta_ml_vs_kalshi_pp": delta_kalshi,
                    "delta_ml_vs_swarm_pp": delta_swarm,
                    "max_abs_disagreement_pp": max(
                        abs(delta_kalshi or 0.0), abs(delta_swarm)
                    ),
                    "top_3_ml_drivers_text": drivers_text,
                }
            )

        categories_payload.append(
            {
                "category_id": cid,
                "category_display": cat_display_map[cid],
                "ml_leader": nominees_list[0]["nominee"],
                "ml_leader_pct": nominees_list[0]["ml_primary_pct"],
                "swarm_leader": max(nominees_list, key=lambda x: x["swarm_v1_2_pct"])["nominee"],
                "kalshi_leader": max(nominees_list, key=lambda x: x["kalshi_pct"] or -1)["nominee"],
                "nominees": nominees_list,
            }
        )

    # Global top disagreements sorted by largest gap vs Kalshi / Swarm
    top_disagreements = sorted(
        all_disagreements,
        key=lambda d: d["max_abs_disagreement_pp"],
        reverse=True,
    )[:10]

    # Compute summary distance metrics between 2027 ML predictions and Kalshi / Swarm
    ml_vec = merged[primary_col].to_numpy(dtype=float) * 100.0
    kalshi_vec = merged["kalshi_pct"].to_numpy(dtype=float)
    kalshi_norm_vec = merged["kalshi_norm_pct"].to_numpy(dtype=float)
    swarm_vec = merged["swarm_v1_2_pct"].to_numpy(dtype=float)

    alignment_summary = {
        "mae_ml_vs_kalshi_pp": round(float(np.mean(np.abs(ml_vec - kalshi_vec))), 2),
        "mae_ml_vs_kalshi_vig_free_pp": round(
            float(np.mean(np.abs(ml_vec - kalshi_norm_vec))), 2
        ),
        "mae_ml_vs_swarm_pp": round(float(np.mean(np.abs(ml_vec - swarm_vec))), 2),
        "leader_agreement_ml_vs_kalshi": sum(
            1 for c in categories_payload if c["ml_leader"] == c["kalshi_leader"]
        ),
        "leader_agreement_ml_vs_swarm": sum(
            1 for c in categories_payload if c["ml_leader"] == c["swarm_leader"]
        ),
        "total_categories": len(categories_payload),
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "event": config["event"],
        "primary_ml_model_key": primary_model_key,
        "primary_ml_model_name": cv_summary["model_labels"][primary_model_key],
        "zero_leakage_firewall": {
            "baselines_used_as_features": False,
            "same_season_bafta_or_oscars_used": False,
            "validation_scheme": "strict_expanding_window_time_series_cv",
            "training_years_for_2027_forecast": "1957-2026 (prior career history from 1944-2026)",
        },
        "ingest_audit": audit_dict,
        "backtest_summary": cv_summary,
        "head_to_head_2027_summary": alignment_summary,
        "top_2027_disagreements": top_disagreements,
        "categories": categories_payload,
        "model_1_top_weights": model_weights_df.head(15).to_dict(orient="records"),
        "model_2_top_importances": gbm_importances_df.head(15).to_dict(orient="records"),
        "feature_descriptions": FEATURE_DESCRIPTIONS,
    }

    md = _render_head_to_head_markdown(payload)
    return payload, md


def _render_head_to_head_markdown(payload: dict[str, Any]) -> str:
    """Render a clean, readable Markdown head-to-head report."""
    ev = payload["event"]
    primary_key = payload["primary_ml_model_key"]
    primary_name = payload["primary_ml_model_name"]
    cv = payload["backtest_summary"]
    h2h = payload["head_to_head_2027_summary"]

    lines: list[str] = [
        f"# 84th Golden Globes (2027) — Classical ML vs. LLM Swarm (`v1.2.0`) vs. Prediction Markets",
        "",
        f"- **Ceremony:** {ev['name']} ({ev['ceremony_date']}; KPMG ballot lock {ev['ballot_lock_date']})",
        f"- **Primary ML Model (selected by out-of-sample CV Log Loss):** `{primary_name}`",
        "- **Zero-Leakage Firewall:** Trained strictly on 1957–2026 Golden Globes film history, pre-Globes Cannes/Venice/Berlin festivals, **Tier 1** pre-Jan 2 December critics' precursors (NYFCC, LAFCA, NBR winners + Critics' Choice *nominations only*), and **Tier 2** release-locked Wikidata metadata & Rotten Tomatoes scores. Zero BAFTA/Oscar same-season features; zero CCA winners; zero Swarm/Kalshi/Polymarket inputs.",
        "- **Note on Market Quotes:** Raw Kalshi YES prices sum to ~104%–112% per category due to spread/vig (matching `golden-globes-2027-swarm`'s benchmark convention); Polymarket shows `—` where no verified direct quote existed on the Dec 24, 2026 snapshot.",
        "",
        "---",
        "",
        "## 1. Historical Out-of-Sample Backtest Scorecard",
        "",
        "Every ceremony from **2010 to 2026** (17 ceremonies, 119 races) was predicted **strictly out-of-sample** by training only on ceremonies `< Y` (including inner-CV regularization & Softmax temperature tuning).",
        "",
        "### Full Modern Window (2010–2026, 119 races)",
        "",
        "| Model | Race Log Loss (↓) | Nominee Brier (↓) | Race Brier (↓) | Top-1 Accuracy (↑) | ECE (↓) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for mkey, label in cv["model_labels"].items():
        m = cv["overall_2010_2026"][mkey]
        star = " ★" if mkey == primary_key else ""
        lines.append(
            f"| {label}{star} | {m['log_loss_race']:.4f} | {m['brier_nominee']:.5f} | "
            f"{m['brier_race']:.4f} | {m['top1_accuracy']*100:.1f}% | {m['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Post-HFPA Expanded Electorate Slice (2024–2026, 21 races)",
            "",
            "| Model | Race Log Loss (↓) | Nominee Brier (↓) | Race Brier (↓) | Top-1 Accuracy (↑) | ECE (↓) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for mkey, label in cv["model_labels"].items():
        m = cv["post_hfpa_2024_2026"][mkey]
        star = " ★" if mkey == primary_key else ""
        lines.append(
            f"| {label}{star} | {m['log_loss_race']:.4f} | {m['brier_nominee']:.5f} | "
            f"{m['brier_race']:.4f} | {m['top1_accuracy']*100:.1f}% | {m['ece']:.4f} |"
        )

    # Calibration table for primary model
    lines.extend(
        [
            "",
            f"### Calibration Check — {primary_name} (2010–2026 Out-of-Sample)",
            "",
            "| Predicted Win % Bucket | Nominees | Mean Predicted % | Actual Win % | Calibration Gap (Actual − Pred) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for b in cv["overall_2010_2026"][primary_key]["calibration_bins"]:
        if b["count"] == 0:
            lines.append(f"| {b['bucket']} | 0 | — | — | — |")
        else:
            lines.append(
                f"| {b['bucket']} | {b['count']} | {b['mean_pred_pct']:.1f}% | "
                f"{b['actual_win_pct']:.1f}% | {b['gap_pp']:+.1f} pp |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. 2027 Three-Way Alignment Overview",
            "",
            f"- **Top-1 Leader Agreement (ML vs. Kalshi):** **{h2h['leader_agreement_ml_vs_kalshi']} / {h2h['total_categories']}** categories",
            f"- **Top-1 Leader Agreement (ML vs. Swarm `v1.2.0`):** **{h2h['leader_agreement_ml_vs_swarm']} / {h2h['total_categories']}** categories",
            f"- **Mean Absolute Difference (ML vs. Kalshi raw / vig-free):** {h2h['mae_ml_vs_kalshi_pp']:.2f} pp / {h2h['mae_ml_vs_kalshi_vig_free_pp']:.2f} pp",
            f"- **Mean Absolute Difference (ML vs. Swarm `v1.2.0`):** {h2h['mae_ml_vs_swarm_pp']:.2f} pp",
            "",
            "---",
            "",
            "## 3. Category-by-Category 2027 Head-to-Head Forecast",
            "",
        ]
    )

    for cat in payload["categories"]:
        lines.append(f"### {cat['category_display']}")
        lines.append("")
        lines.append(
            f"**Leaders:** ML = **{cat['ml_leader']}** ({cat['ml_leader_pct']:.1f}%) | "
            f"Swarm v1.2.0 = **{cat['swarm_leader']}** | Kalshi = **{cat['kalshi_leader']}**"
        )
        lines.append("")
        lines.append(
            "| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |"
        )
        lines.append("|---|---|---:|---|---:|---:|---:|---|---|")

        for n in cat["nominees"]:
            k_str = f"{n['kalshi_pct']:.1f}%" if n["kalshi_pct"] is not None else "—"
            p_str = f"{n['polymarket_pct']:.1f}%" if n["polymarket_pct"] is not None else "—"
            drivers_str = "; ".join(n["top_3_ml_drivers_text"])
            lines.append(
                f"| **{n['nominee']}** | {n['film']} | **{n['ml_primary_pct']:.1f}%** | "
                f"{n['model_1_logistic_pct']:.1f}% / {n['model_2_lightgbm_pct']:.1f}% | "
                f"{n['swarm_v1_2_pct']:.1f}% | {k_str} | {p_str} | "
                f"{n['biggest_disagreement']} | {drivers_str} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 4. Largest 2027 Disagreements (ML vs. Swarm `v1.2.0` & Kalshi)",
            "",
            "| Rank | Category | Nominee (Film) | ML % | Swarm % | Kalshi % | ML − Kalshi | ML − Swarm | Top ML Drivers |",
            "|---:|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, d in enumerate(payload["top_2027_disagreements"][:8], start=1):
        k_str = f"{d['kalshi_pct']:.1f}%" if d["kalshi_pct"] is not None else "—"
        dk_str = f"{d['delta_ml_vs_kalshi_pp']:+.1f} pp" if d["delta_ml_vs_kalshi_pp"] is not None else "—"
        ds_str = f"{d['delta_ml_vs_swarm_pp']:+.1f} pp"
        drv = "; ".join(d["top_3_ml_drivers_text"])
        lines.append(
            f"| {idx} | {d['category_display']} | **{d['nominee']}** ({d['film']}) | "
            f"{d['ml_primary_pct']:.1f}% | {d['swarm_v1_2_pct']:.1f}% | {k_str} | "
            f"{dk_str} | {ds_str} | {drv} |"
        )
    lines.append("")

    return "\n".join(lines)


def save_outputs(
    payload: dict[str, Any],
    markdown_report: str,
    outputs_dir: str | Path = "outputs",
) -> tuple[Path, Path]:
    """Write `globes_2027_ml_predictions.json` and `GLOBES_2027_HEAD_TO_HEAD.md`."""
    out = Path(outputs_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "globes_2027_ml_predictions.json"
    md_path = out / "GLOBES_2027_HEAD_TO_HEAD.md"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(markdown_report, encoding="utf-8")
    return json_path, md_path
