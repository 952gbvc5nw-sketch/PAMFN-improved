import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline_fixed_budget import RG_ACTIONS, original_budget_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="reports/rubric_fixed_budget/original_budget_audit.csv",
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [original_budget_record(task) for task in RG_ACTIONS]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            "{action}: {original_full_epochs} epochs x "
            "{steps_per_epoch} steps = {fixed_optimizer_budget}".format(
                **row
            )
        )


if __name__ == "__main__":
    main()
