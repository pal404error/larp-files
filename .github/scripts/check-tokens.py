#!/usr/bin/env python3
"""Token-spend gate (#96) for .larp.

Compares the token_bench example output (token-results.txt) against
docs/token-baseline.txt and fails when the standard 9-query recall
set costs more than the baseline + 10% headroom. Same shape as the
bench gate (check-bench.py): a small deterministic check on one
number, not a benchmark suite.

The baseline is the cost WITHOUT the embedding model (the chars/4
fallback tally): the benchmarks job has no model cached, so that is
the environment the gate runs in. Measured 2026-12-07: 1522 tokens
without the model, 1258 with the exact tokenizer — the gate value is
the 1522.

Usage: python3 .github/scripts/check-tokens.py <results> <baseline>
"""

import sys

# Headroom over the baseline, as a fraction (0.10 = +10%).
HEADROOM = 0.10


def parse(path):
    values = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, rest = line.partition(":")
            if key.strip() == "recall_set_tokens":
                values["recall_set_tokens"] = float(rest.strip())
    return values


def main():
    if len(sys.argv) != 3:
        print("usage: check-tokens.py <results> <baseline>", file=sys.stderr)
        return 2
    current = parse(sys.argv[1])
    baseline = parse(sys.argv[2])
    if "recall_set_tokens" not in current:
        print("recall_set_tokens: missing from current results", file=sys.stderr)
        return 1
    if "recall_set_tokens" not in baseline:
        print("recall_set_tokens: missing from baseline", file=sys.stderr)
        return 1
    cur = current["recall_set_tokens"]
    base = baseline["recall_set_tokens"]
    limit = base * (1 + HEADROOM)
    if cur > limit:
        print(
            f"Token gate failed: recall_set_tokens {cur:.0f} > "
            f"baseline {base:.0f} + {HEADROOM:.0%} ({limit:.0f})"
        )
        return 1
    print(
        f"Token gate passed: recall_set_tokens {cur:.0f} <= "
        f"baseline {base:.0f} + {HEADROOM:.0%} ({limit:.0f})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
