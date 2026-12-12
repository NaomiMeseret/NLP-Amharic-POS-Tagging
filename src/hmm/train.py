"""Run Task 2 end to end:  python -m src.hmm.train

1. grid search alpha x k on validation  2. train final model on train only
3. save model + tables to outputs/model/
"""
import json
from pathlib import Path

import yaml

from .data import load_tsv
from .estimator import estimate
from .model_io import export_tables, save_model
from .tune import grid_search


def main(config_path="configs/config.yaml"):
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    train = load_tsv(cfg["paths"]["train"])
    val = load_tsv(cfg["paths"]["validation"])
    alphas = cfg["hmm"]["alpha_candidates"] or [1, 0.1, 0.01]
    ks = cfg["hmm"]["k_candidates"] or [1, 2]

    rows, best, decoder = grid_search(train, val, alphas, ks,
                                      "outputs/metrics/validation_grid.csv")
    print(f"decoder used: {decoder}")
    print(f"best on validation: k={best['k']} alpha={best['alpha']} "
          f"acc={best['validation_accuracy']}")

    model = estimate(train, k=best["k"], alpha=best["alpha"])
    save_model(model, "outputs/model")
    export_tables(model, "outputs/model")
    Path("outputs/model/best_config.json").write_text(json.dumps(
        {"alpha": best["alpha"], "k": best["k"],
         "validation_accuracy": best["validation_accuracy"],
         "selected_on": "validation only"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
