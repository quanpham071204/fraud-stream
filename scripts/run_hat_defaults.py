import argparse

from river import tree

from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.labels import (
    add_protocol_labels,
    protocol_delay,
    protocol_splits,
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
    parser.add_argument("--seed", type=int, default=42, help="HAT seed")
    parser.add_argument("--label-seed", type=int, default=0,
                        help="seed of the delayed labels, kept fixed across model seeds")
    parser.add_argument("--max-share-to-split", type=float, default=0.99,
                        help="River HAT: only split leaves whose majority share is below this")
    parser.add_argument("--track-memory", action="store_true",
                        help="record peak memory (tracemalloc, slower)")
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

# D is calculated on the selected, preprocessed stream.
    delay = protocol_delay(df)
    # Keep label randomness fixed across model seeds.
    df = add_protocol_labels(df, delay, seed=args.label_seed)
    splits = protocol_splits(df)

    # In the current code, the prefix covers 0–50%, including tuning and dev.
    prefix = segment(df, splits, "prefix")
    dev = segment(df, splits, "dev")

    if prefix.empty or dev.empty:
        raise ValueError("Insufficient data for the prefix/dev segments")

    # Preserve the existing rate definition. Verify the intended reference
    # segment against labels.py and the protocol before changing it.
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
    print(f"D: {delay}")
    print(f"Seed: {args.seed} (labels: {args.label_seed})", flush=True)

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
            # River's default 0.99 never splits a leaf that is over 99% one
            # class, so at PaySim's fraud rate the tree stays one naive Bayes
            # leaf. On PaySim dev that leaf ranked far better (Pr@k ~0.05)
            # than trees allowed to split (1.0: ~0.002), so it is a flag.
            max_share_to_split=args.max_share_to_split,
            seed=args.seed,
        )

        # Process the 0–50% prefix continuously, learning only when labels arrive.
        # Leave the suffix unused.
        records = prequential(prefix, model, features, track_memory=args.track_memory)

        # Evaluate only the predictions made during the dev segment.
        dev_records = segment(records, splits, "dev")
        chunks = precision_recall_at_k(
            dev_records,
            cfg.chunk,
            prefix_rate,
            drop_partial=True,
        )

        if chunks.empty:
            raise ValueError(
                "No dev chunks remain after filtering; increase --fraction."
            )
        if len(chunks) < 10:
            print(
                f"Warning: only {len(chunks)} dev chunks; "
                "bootstrap CI may be unreliable.",
                flush=True,
            )

        # Use the same chunks for metrics and score diagnostics.
        for chunk_start, group in iter_chunks(
            dev_records, cfg.chunk, drop_partial=True
        ):
            chunks.loc[chunk_start, "score_nunique"] = group["score"].nunique()

        _, precision_low, precision_high = block_bootstrap_ci(
            chunks["precision"], seed=args.seed
        )
        _, recall_low, recall_high = block_bootstrap_ci(
            chunks["recall"], seed=args.seed
        )

        # Report the arithmetic mean explicitly, independently of the CI helper.
        precision = float(chunks["precision"].mean())
        recall = float(chunks["recall"].mean())
        # Scoring + learning time recorded by the evaluation loop.
        elapsed = records.attrs["elapsed_s"]
        dev_scores = dev_records["score"].nunique()

        print(chunks.to_string())
        print(f"Mean dev Pr@k:     {precision:.6f}")
        print(f"Mean dev Recall@k: {recall:.6f}")
        print(f"Dev Pr@k 95% CI:     [{precision_low:.6f}, {precision_high:.6f}]")
        print(f"Dev Recall@k 95% CI: [{recall_low:.6f}, {recall_high:.6f}]")
        print(f"Labels learned:    {records.attrs['labels_learned']:,}")
        print(f"Fraud labels:      "
              f"{records.attrs['fraud_labels_learned']:,}")
        print(f"Tree:              {model.n_leaves} leaves, height {model.height}")
        print(f"Distinct scores:   {dev_scores:,} (max tied at k: {int(chunks['tied'].max())})")
        if args.track_memory:
            print(f"Peak memory:       {records.attrs['peak_memory_mb']:.1f} MB")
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