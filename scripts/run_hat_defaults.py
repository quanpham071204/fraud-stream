import argparse
import time

from river import tree

from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.labels import (
    add_protocol_labels,
    protocol_splits,
    protocol_delay,
    segment,
)
from fraudstream.evaluation import (
    prequential,
    precision_recall_at_k,
    iter_chunks,
    block_bootstrap_ci,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be greater than 0 and at most 1")

    cfg = CONFIGS["paysim"]

    print("Loading and preprocessing PaySim...", flush=True)
    df, features = load_paysim("data/paysim.csv")
    total = len(df)

    # Keep the earliest transactions in chronological order.
    n = int(total * args.fraction)
    if n < 10:
        parser.error("Too few transactions for a trial run")

    df = df.iloc[:n].copy()

    # Generate one shared set of delayed labels for all three models.
    delay = protocol_delay(df)
    df = add_protocol_labels(df, delay, seed=args.seed)
    splits = protocol_splits(df)

    print(f"Confirmation delay D: {delay}")

    # In the current code, the prefix covers 0–50%, including tuning and dev.
    prefix = segment(df, splits, "prefix")
    dev = segment(df, splits, "dev")

    if prefix.empty or dev.empty:
        raise ValueError("Insufficient data for the prefix/dev segments")

    prefix_rate = float(prefix["TX_FRAUD"].mean())

    print(f"Transactions after preprocessing: {total:,}")
    print(f"Transactions selected for this run: {len(df):,}")
    print(f"Time range: {df.TX_DATETIME.min()} -> "
          f"{df.TX_DATETIME.max()}")
    print(f"Tuning ends at: {splits.t20}")
    print(f"Dev ends at:    {splits.t0}")
    print(f"Dev transactions: {len(dev):,}")
    print(f"Prefix fraud rate: {prefix_rate:.6%}")
    print(f"Features: {features}")
    print(f"Seed: {args.seed}", flush=True)

    variants = [
        ("HAT_info_gain_nba", "info_gain", "nba"),
        ("HAT_gini_mc", "gini", "mc"),
        ("HAT_hellinger_nba", "hellinger", "nba"),
    ]

    results = []

    for name, criterion, leaf in variants:
        print(f"\nRunning {name}...", flush=True)

        # Initialize a fresh model for each variant.
        model = tree.HoeffdingAdaptiveTreeClassifier(
            split_criterion=criterion,
            leaf_prediction=leaf,
            seed=args.seed,
        )

        start = time.perf_counter()

        # Process the 0–50% prefix continuously, learning only when labels arrive.
        # Leave the suffix unused.
        records = prequential(prefix, model, features)

        # Evaluate only the predictions made during the dev segment.
        dev_records = segment(records, splits, "dev")
        chunks = precision_recall_at_k(
            dev_records,
            cfg.chunk,
            prefix_rate,
            drop_partial=True,
        )

        # Use the same chunks for metrics and score diagnostics.
        for chunk_start, group in iter_chunks(
            dev_records, cfg.chunk, drop_partial=True
        ):
            chunks.loc[chunk_start, "score_nunique"] = group["score"].nunique()

        precision, precision_low, precision_high = block_bootstrap_ci(
            chunks["precision"], seed=args.seed
        )
        recall, recall_low, recall_high = block_bootstrap_ci(
            chunks["recall"], seed=args.seed
        )

        elapsed = time.perf_counter() - start

        print(chunks.to_string())
        print(f"Mean dev Pr@k:     {precision:.6f}")
        print(f"Mean dev Recall@k: {recall:.6f}")
        print(f"Dev Pr@k 95% CI:     [{precision_low:.6f}, {precision_high:.6f}]")
        print(f"Dev Recall@k 95% CI: [{recall_low:.6f}, {recall_high:.6f}]")
        print(f"Labels learned:    {records.attrs['labels_learned']:,}")
        print(f"Fraud labels:      "
              f"{records.attrs['fraud_labels_learned']:,}")
        print(f"Elapsed time:      {elapsed:.1f} seconds", flush=True)


        results.append((
            name,
            precision, precision_low, precision_high,
            recall, recall_low, recall_high,
            elapsed,
            ))

    print("\n=== TRIAL RESULTS ON DEV ===")

    for (
        name,
        precision, precision_low, precision_high,
        recall, recall_low, recall_high,
        elapsed,
    ) in results:
        print(
            f"{name}: "
            f"Pr@k={precision:.6f} "
            f"[{precision_low:.6f}, {precision_high:.6f}], "
            f"Recall@k={recall:.6f} "
            f"[{recall_low:.6f}, {recall_high:.6f}], "
            f"Seconds={elapsed:.1f}"
        )

if __name__ == "__main__":
    main()