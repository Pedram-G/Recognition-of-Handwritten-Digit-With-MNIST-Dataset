"""Summarize training histories and test results.

Fixes over the original version:
- test loss is reported as a loss value, not multiplied by 100 as a percent;
- architecture facts come from the models themselves instead of hardcoded
  hidden-layer counts and batch size;
- results can be saved as CSV/JSON instead of only printed/screenshot.
"""

import csv
import json
from pathlib import Path


def _best_epoch(values):
    """Return (epoch_number_starting_at_1, best_value)."""
    best = max(values)
    return values.index(best) + 1, best


def build_results_rows(histories, test_results, models, descriptions, batch_size):
    """Build one result dict per model case."""
    rows = []
    for index, (history, test, model) in enumerate(
        zip(histories, test_results, models, strict=True), start=1
    ):
        metrics = history.history
        best_val_epoch, best_val_acc = _best_epoch(metrics["val_accuracy"])
        test_loss, test_acc = test
        rows.append(
            {
                "case": index,
                "model": model.name,
                "architecture": descriptions[index - 1],
                "parameters": int(model.count_params()),
                "batch_size": batch_size,
                "best_val_epoch": best_val_epoch,
                "best_val_accuracy_pct": round(best_val_acc * 100, 2),
                "final_train_accuracy_pct": round(metrics["accuracy"][-1] * 100, 2),
                "final_val_accuracy_pct": round(metrics["val_accuracy"][-1] * 100, 2),
                "test_loss": round(float(test_loss), 4),
                "test_accuracy_pct": round(float(test_acc) * 100, 2),
            }
        )
    return rows


def format_results_table(rows):
    """Render result rows as a plain-text table (no extra dependency)."""
    headers = [
        ("case", "Case"),
        ("architecture", "Architecture"),
        ("parameters", "Params"),
        ("best_val_epoch", "Best val epoch"),
        ("best_val_accuracy_pct", "Best val acc %"),
        ("test_loss", "Test loss"),
        ("test_accuracy_pct", "Test acc %"),
    ]
    table = [[str(row[key]) for key, _ in headers] for row in rows]
    widths = [
        max(len(title), *(len(row[i]) for row in table)) if table else len(title)
        for i, (_, title) in enumerate(headers)
    ]

    def render(cells):
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    lines = [render([title for _, title in headers])]
    lines.append("-+-".join("-" * width for width in widths))
    lines.extend(render(row) for row in table)
    return "\n".join(lines)


def save_results(rows, output_dir):
    """Save results as CSV and JSON inside output_dir; return their paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results.csv"
    json_path = output_dir / "results.json"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def print_result(rows):
    """Print the summary table (rows from build_results_rows)."""
    print(format_results_table(rows))
