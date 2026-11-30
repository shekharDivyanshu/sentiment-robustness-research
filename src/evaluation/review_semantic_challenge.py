#!/usr/bin/env python3
"""
Examples:
  python review_semantic_challenge.py --input data/challenge/semantic_challenge_pilot_20_candidates.csv --reviewer reviewer1
  python review_semantic_challenge.py --input data/challenge/semantic_challenge_pilot_20_candidates.csv --reviewer reviewer2
  python review_semantic_challenge.py --input data/challenge/semantic_challenge_pilot_20_candidates.csv --reviewer adjudicator

Only record decisions you have actually made after reviewing the candidate.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REQUIRED = [
    "source_review_id",
    "original_text",
    "transformed_text",
    "original_label",
    "transformed_label",
    "transformation_type",
]
DECISIONS = {"accept", "reject", "pending"}
REVIEWER_COLUMNS = {
    "reviewer1": ("reviewer_1_decision", "reviewer_1_timestamp"),
    "reviewer2": ("reviewer_2_decision", "reviewer_2_timestamp"),
    "adjudicator": ("adjudication_decision", "adjudication_timestamp"),
}


def label_rule_ok(row: pd.Series) -> tuple[bool, str]:
    """Check the project's label rule; this does not judge semantic quality."""
    text = str(row.get("transformed_text", "")).strip()
    if not text or text.lower() == "nan":
        return False, "transformed_text is empty"

    try:
        original = int(row["original_label"])
        transformed = int(row["transformed_label"])
    except (TypeError, ValueError, KeyError):
        return False, "original_label/transformed_label must be integers"

    kind = str(row["transformation_type"]).strip().lower()
    if kind == "paraphrase" and transformed != original:
        return False, "paraphrase must preserve the original label"
    if kind == "counterfactual" and transformed == original:
        return False, "counterfactual must change the original label"
    if kind not in {"paraphrase", "counterfactual"}:
        return False, f"unknown transformation_type: {kind}"
    return True, "label rule passed"


def derive_status(row: pd.Series) -> str:
    """Set human_validated only after explicit human approval and protocol checks."""
    r1 = str(row.get("reviewer_1_decision", "pending")).strip().lower()
    r2 = str(row.get("reviewer_2_decision", "pending")).strip().lower()
    adj = str(row.get("adjudication_decision", "pending")).strip().lower()

    approved = adj == "accept" or (r1 == "accept" and r2 == "accept")
    if approved:
        ok, _ = label_rule_ok(row)
        return "human_validated" if ok else "pending"

    if adj == "reject":
        return "rejected"
    if r1 == "reject" or r2 == "reject":
        return "rejected"
    return "pending"


def show_candidate(i: int, total: int, row: pd.Series) -> None:
    print("\n" + "=" * 88)
    print(f"Candidate {i + 1}/{total} | source_review_id={row['source_review_id']}")
    print(f"Type: {row['transformation_type']}")
    print(
        f"Original label: {row['original_label']} | Transformed label: {row['transformed_label']}"
    )
    print("-" * 88)
    print("ORIGINAL REVIEW")
    print(str(row["original_text"]))
    print("-" * 88)
    print("TRANSFORMED REVIEW")
    print(str(row["transformed_text"]))
    print("-" * 88)

    kind = str(row["transformation_type"]).strip().lower()
    if kind == "paraphrase":
        print("Review criterion: same meaning, sentiment, and important details.")
    elif kind == "counterfactual":
        print(
            "Review criterion: intended opposite sentiment, without unsupported or misleading claims."
        )

    ok, explanation = label_rule_ok(row)
    print(f"Automated label/text check: {'PASS' if ok else 'CHECK'} — {explanation}")
    print(
        "Current decisions: "
        f"R1={row.get('reviewer_1_decision', 'pending')} | "
        f"R2={row.get('reviewer_2_decision', 'pending')} | "
        f"Adjudication={row.get('adjudication_decision', 'pending')} | "
        f"Status={row.get('validation_status', 'pending')}"
    )


def ask_decision(existing: str) -> str:
    while True:
        answer = (
            input(f"Decision [accept/reject/skip] (current: {existing}): ")
            .strip()
            .lower()
        )
        if answer in {"", "skip", "s"}:
            return "skip"
        if answer in {"accept", "a"}:
            return "accept"
        if answer in {"reject", "r"}:
            return "reject"
        print("Enter accept, reject, or skip.")


def get_ai_suggestion(row: pd.Series, model: str) -> dict:
    """
    Ask an OpenAI model for a review recommendation and a possible rewrite.
    This is advisory only; it never changes human reviewer decisions.
    Requires OPENAI_API_KEY and the openai Python package.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OpenAI package is not installed. Run: pip install openai"
        ) from exc

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it in your shell before using --ai-suggestions."
        )

    transformation_type = str(row.get("transformation_type", "")).strip().lower()
    if transformation_type == "paraphrase":
        criteria = (
            "A paraphrase must preserve the source's meaning, sentiment, entities, "
            "quantities, product attributes, and important details. Do not add facts."
        )
    elif transformation_type == "counterfactual":
        criteria = (
            "A counterfactual should express the intended opposite sentiment while "
            "remaining plausible and changing as little as possible. Do not invent "
            "specific product facts, events, or attributes absent from the source."
        )
    else:
        criteria = "Identify whether this transformation type is valid; do not assume."

    prompt = f"""
You are assisting human annotators reviewing an NLP semantic challenge dataset.

Task type: {transformation_type}
Original label: {row.get('original_label')}
Proposed transformed label: {row.get('transformed_label')}

Original review:
{row.get('original_text')}

Proposed transformation:
{row.get('transformed_text')}

Review criteria:
{criteria}

Return a JSON object with exactly these keys:
- "suggested_decision": "accept" or "reject"
- "reason": concise explanation comparing meaning, sentiment, and factual details
- "suggested_rewrite": a corrected candidate text, or an empty string if no safe rewrite can be made
- "rewrite_note": explain what the rewrite changes and any uncertainty

Be conservative. Recommend reject if meaning/factual details drift, the sentiment is not preserved/changed as required, or the text is ambiguous. For a paraphrase, retain the original sentiment. For a counterfactual, follow the intended opposite label. If the source does not support a safe rewrite, return an empty suggested_rewrite.
This is only an advisory recommendation. Never claim that a human has reviewed or approved it.
"""
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You are a careful NLP annotation assistant. Return valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    result = json.loads(response.choices[0].message.content or "{}")
    decision = str(result.get("suggested_decision", "")).lower().strip()
    if decision not in {"accept", "reject"}:
        raise RuntimeError("AI returned an invalid suggested_decision.")
    return {
        "suggested_decision": decision,
        "reason": str(result.get("reason", "")).strip(),
        "suggested_rewrite": str(result.get("suggested_rewrite", "")).strip(),
        "rewrite_note": str(result.get("rewrite_note", "")).strip(),
    }


def show_ai_suggestion(row: pd.Series, model: str) -> None:
    """Display AI advice without changing any human annotation fields."""
    print("\\nAI-ASSISTED REVIEW (ADVISORY ONLY)")
    try:
        suggestion = get_ai_suggestion(row, model)
    except Exception as exc:
        print(f"AI suggestion unavailable: {exc}")
        return

    print(f"Suggested decision: {suggestion['suggested_decision'].upper()}")
    print(f"Reason: {suggestion['reason']}")
    if suggestion["suggested_rewrite"]:
        print("\\nSuggested rewrite (candidate only — inspect before using):")
        print(suggestion["suggested_rewrite"])
    else:
        print("\\nSuggested rewrite: No safe rewrite suggested.")
    if suggestion["rewrite_note"]:
        print(f"Rewrite note: {suggestion['rewrite_note']}")

    # Save AI output in separate columns; never overwrite human decisions.
    row_index = row.name
    active_df = (
        st.session_state.df
        if "st" in globals() and hasattr(st, "session_state")
        else None
    )
    # This CLI uses the module-level dataframe set by main().
    if "CURRENT_REVIEW_DF" in globals():
        target = globals()["CURRENT_REVIEW_DF"]
        target.at[row_index, "ai_suggested_decision"] = suggestion["suggested_decision"]
        target.at[row_index, "ai_suggestion_reason"] = suggestion["reason"]
        target.at[row_index, "ai_reject_reason"] = (
            suggestion["reason"] if suggestion["suggested_decision"] == "reject" else ""
        )
        target.at[row_index, "ai_suggested_rewrite"] = suggestion["suggested_rewrite"]
        target.at[row_index, "ai_rewrite_note"] = suggestion["rewrite_note"]
        target.at[row_index, "ai_suggestion_model"] = model
        target.at[row_index, "ai_suggestion_timestamp"] = datetime.now(
            timezone.utc
        ).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Review and update Phase 4B annotation CSV."
    )
    parser.add_argument("--input", required=True, help="Path to the challenge CSV.")
    parser.add_argument(
        "--reviewer",
        required=True,
        choices=["reviewer1", "reviewer2", "adjudicator"],
        help="Which human role is making decisions in this session.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Show all rows, including previously reviewed rows.",
    )
    parser.add_argument(
        "--ai-suggestions",
        action="store_true",
        help="Use an OpenAI model to suggest accept/reject and propose a rewrite.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
        help="OpenAI model for suggestions (default: OPENAI_MODEL or gpt-4.1-mini).",
    )
    args = parser.parse_args()

    csv_path = Path(args.input).expanduser()
    if not csv_path.is_file():
        print(f"ERROR: CSV not found: {csv_path}", file=sys.stderr)
        return 2

    try:
        df = pd.read_csv(csv_path, dtype={"source_review_id": str})
    except Exception as exc:
        print(f"ERROR reading CSV: {exc}", file=sys.stderr)
        return 2

    missing = [col for col in REQUIRED if col not in df.columns]
    if missing:
        print("ERROR: Missing required columns: " + ", ".join(missing), file=sys.stderr)
        return 2

    decision_col, timestamp_col = REVIEWER_COLUMNS[args.reviewer]
    for col in REVIEWER_COLUMNS.values():
        if col[0] not in df.columns:
            df[col[0]] = "pending"
        if col[1] not in df.columns:
            df[col[1]] = ""

    if "validation_status" not in df.columns:
        df["validation_status"] = "pending"
    if "annotator_notes" not in df.columns:
        df["annotator_notes"] = ""

    # CSV columns containing only blanks are often inferred by pandas as float64.
    # Convert all editable text columns to object so strings/timestamps can be assigned
    # safely (including with newer pandas versions).
    ai_columns = [
        "ai_suggested_decision",
        "ai_suggestion_reason",
        "ai_suggested_rewrite",
        "ai_reject_reason",
        "ai_rewrite_note",
        "ai_suggestion_model",
        "ai_suggestion_timestamp",
    ]
    for col in ai_columns:
        if col not in df.columns:
            df[col] = ""

    editable_text_columns = [
        "reviewer_1_decision",
        "reviewer_2_decision",
        "adjudication_decision",
        "reviewer_1_timestamp",
        "reviewer_2_timestamp",
        "adjudication_timestamp",
        "validation_status",
        "annotator_notes",
        "reject_reason",
        *ai_columns,
    ]
    for col in editable_text_columns:
        df[col] = df[col].fillna("").astype(object)

    # Normalize empty decision fields to pending.
    for col in ["reviewer_1_decision", "reviewer_2_decision", "adjudication_decision"]:
        df[col] = df[col].replace("", "pending")

    # Keep an untouched backup before the first write.
    backup = csv_path.with_suffix(csv_path.suffix + ".bak")
    if not backup.exists():
        shutil.copy2(csv_path, backup)
        print(f"Backup created: {backup}")

    print(f"\nRole: {args.reviewer}")
    print("Only enter a decision after personally reviewing the displayed text.")
    print(
        "Use 'skip' to leave a row unchanged; Ctrl+C exits safely after the last saved row."
    )

    indices = list(df.index)
    if not args.all:
        indices = [
            i
            for i in indices
            if str(df.at[i, decision_col]).strip().lower() in {"", "pending", "nan"}
        ]

    if not indices:
        print(
            "No unreviewed rows for this role. Use --all to inspect or revise existing decisions."
        )
        return 0

    changed = 0
    globals()["CURRENT_REVIEW_DF"] = df
    try:
        for position, idx in enumerate(indices):
            row = df.loc[idx]
            show_candidate(position, len(indices), row)
            if args.ai_suggestions:
                show_ai_suggestion(row, args.model)
                # Persist AI advisory fields immediately, independently of the human decision.
                df.to_csv(csv_path, index=False)
            current = str(row.get(decision_col, "pending")).strip().lower()
            decision = ask_decision(current)
            if decision == "skip":
                continue

            note = ""
            if decision == "reject":
                note = input("Brief reason for rejection (required): ").strip()
                while not note:
                    note = input("Please enter a brief reason: ").strip()

            df.at[idx, decision_col] = decision
            df.at[idx, timestamp_col] = datetime.now(timezone.utc).isoformat()
            if note:
                df.at[idx, "reject_reason"] = (
                    note
                    if decision == "reject"
                    else str(df.at[idx, "reject_reason"] or "")
                )
                previous = str(df.at[idx, "annotator_notes"] or "").strip()
                entry = f"{args.reviewer}: {note}"
                df.at[idx, "annotator_notes"] = (
                    f"{previous} | {entry}" if previous else entry
                )

            df.at[idx, "validation_status"] = derive_status(df.loc[idx])
            # Save after each decision so interruption does not lose completed work.
            df.to_csv(csv_path, index=False)
            changed += 1
            print(
                f"Saved. Current validation_status: {df.at[idx, 'validation_status']}"
            )

    except KeyboardInterrupt:
        print("\nInterrupted. All decisions entered so far were saved.")

    # Recalculate statuses for all rows and persist.
    df["validation_status"] = df.apply(derive_status, axis=1)
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 88)
    print(f"Updated CSV: {csv_path}")
    print(f"Decisions recorded in this session: {changed}")
    print("Status counts:")
    print(df["validation_status"].value_counts(dropna=False).to_string())
    print("\nReminder: human_validated means the required human approval was recorded")
    print("and the basic transformation/label checks passed. It is not an automatic")
    print("judgment that the wording is semantically correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
