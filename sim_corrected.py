
"""Offline IDS simulation: harmless drift vs harmful drift.
Synthetic data only. Run: python sim.py
"""

import csv
import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier


RARE = 2
N_FEAT = 10
BATCH = 200


def make_batch(rng, t, T, n=BATCH):

    prior = np.array([0.90, 0.07, 0.03])

    # Harmless prevalence drift
    if T * 0.25 <= t < T * 0.50:
        prior = np.array([0.80, 0.14, 0.06])

    y = rng.choice(3, size=n, p=prior)

    means = np.zeros((3, N_FEAT))
    means[1, :4] = 2.5
    means[2, 2:6] = 2.5

    X = means[y] + rng.normal(size=(n, N_FEAT))

    # Harmless nuisance-feature shift
    if T * 0.25 <= t < T * 0.50:
        X[:, 8:] += 3.0

    # Harmful rare-class drift
    if t >= T * 0.50:

        X[:, 8:] += 3.0

        frac = min(
            1.0,
            (t - T * 0.50) / (T * 0.15)
        )

        new = np.zeros(N_FEAT)
        new[5:8] = 3.0

        shift = means[2] * (1 - frac) + new * frac

        m = y == RARE
        X[m] = shift + rng.normal(size=(m.sum(), N_FEAT))

    return X, y


def wilson(k, n, z=1.96):

    if n <= 0:
        return 0.0, 1.0

    p = k / n
    d = 1 + z * z / n

    c = (p + z * z / (2 * n)) / d

    h = z * np.sqrt(
        p * (1 - p) / n
        + z * z / (4 * n * n)
    ) / d

    return c - h, c + h


def select_audits(strategy, pred, P, rng, n_select):

    n = len(pred)

    pick = np.zeros(n, dtype=bool)
    p_i = np.zeros(n, dtype=float)

    if n_select <= 0:
        return pick, p_i

    indices = np.arange(n)

    # Random auditing
    if strategy != "audit_class_aware":

        selected = rng.choice(
            indices,
            size=n_select,
            replace=False
        )

        pick[selected] = True
        p_i[selected] = n_select / n

        return pick, p_i

    # Identify suspicious records
    suspicious = (
        (pred != RARE) &
        (P[:, RARE] > 0.05)
    )

    sus_idx = indices[suspicious]
    other_idx = indices[~suspicious]

    # Allocate half to each group
    n_sus = n_select // 2
    n_other = n_select - n_sus

    # Handle small groups
    n_sus = min(n_sus, len(sus_idx))
    n_other = min(n_other, len(other_idx))

    remaining = n_select - n_sus - n_other

    if remaining > 0:

        extra = min(
            remaining,
            len(sus_idx) - n_sus
        )

        n_sus += extra
        remaining -= extra

    if remaining > 0:

        extra = min(
            remaining,
            len(other_idx) - n_other
        )

        n_other += extra

    # Sample suspicious group
    if n_sus > 0:

        selected_sus = rng.choice(
            sus_idx,
            size=n_sus,
            replace=False
        )

        pick[selected_sus] = True
        p_i[selected_sus] = n_sus / len(sus_idx)

    # Sample other group
    if n_other > 0:

        selected_other = rng.choice(
            other_idx,
            size=n_other,
            replace=False
        )

        pick[selected_other] = True
        p_i[selected_other] = n_other / len(other_idx)

    return pick, p_i


def run(strategy, budget=0.05, seed=0,
        T=60000, base_recall=0.90):

    # Separate random streams: all strategies with the same seed see identical traffic.
    rng_data = np.random.default_rng(seed)
    rng_audit = np.random.default_rng(seed + 100000)

    # Initial stable training data
    Xtr, ytr = zip(*[
        make_batch(rng_data, 0, T, 500)
        for _ in range(10)
    ])

    Xtr = np.vstack(Xtr)
    ytr = np.concatenate(ytr)

    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=seed,
        n_jobs=-1
    )

    clf.fit(Xtr, ytr)

    ref = Xtr[:3000]

    buf_X, buf_y = [], []

    # (time, inverse inclusion probability, true-positive flag)
    aud = []

    retrains = []
    truth_recall = []

    spent = 0
    seen = 0
    alarm_t = None
    cool = 0

    win_X = []

    total_budget = int(budget * T)

    for b in range(T // BATCH):

        t = b * BATCH

        X, y = make_batch(rng_data, t, T)

        P = clf.predict_proba(X)
        pred = P.argmax(axis=1)

        seen += len(y)

        # Evaluator-only ground truth
        m = y == RARE

        if m.any():
            truth_recall.append(
                (pred[m] == RARE).mean()
            )
        else:
            truth_recall.append(np.nan)

        # --------------------------------
        # Distribute budget across stream
        # --------------------------------

        # Cumulative target avoids spending
        # the entire budget at the beginning.
        target_spent = min(
            total_budget,
            int(round(budget * seen))
        )

        n_select = target_spent - spent

        pick, p_i = select_audits(
            strategy,
            pred,
            P,
            rng_audit,
            n_select
        )

        selected_count = int(pick.sum())
        spent += selected_count

        # Store audited samples
        buf_X.append(X[pick])
        buf_y.append(y[pick])

        # Weighted rare-class audit evidence
        for i in np.where(pick & m)[0]:

            aud.append((
                t,
                1.0 / p_i[i],
                float(pred[i] == RARE)
            ))

        # Keep recent traffic windows
        win_X.append(X)
        win_X = win_X[-5:]

        if cool > 0:
            cool -= 1

        # --------------------------------
        # Decision rules
        # --------------------------------

        fire = False

        # KS drift detection baseline
        if (
            strategy == "ks_retrain"
            and len(win_X) == 5
            and cool == 0
        ):

            W = np.vstack(win_X)

            pv = min(
                ks_2samp(
                    ref[:, j],
                    W[:, j]
                ).pvalue
                for j in range(N_FEAT)
            )

            fire = pv < 0.001 / N_FEAT

        # Audit-based reliability monitoring
        if strategy.startswith("audit") and cool == 0:

            recent = [
                a for a in aud
                if a[0] > t - 80 * BATCH
            ]

            if recent:

                w = np.array([a[1] for a in recent])
                tp = np.array([a[2] for a in recent])

                rec = (w * tp).sum() / w.sum()

                n_eff = w.sum() ** 2 / (w ** 2).sum()

                lo, hi = wilson(
                    rec * n_eff,
                    n_eff
                )

                fire = (
                    n_eff >= 12
                    and hi < base_recall - 0.10
                )

        # --------------------------------
        # Retraining
        # --------------------------------

        if fire and t > T * 0.05:

            if alarm_t is None:
                alarm_t = t

            nb = sum(
                len(a)
                for a in buf_y[-100:]
            )

            bx = np.vstack(
                buf_X[-100:] + [Xtr]
            )

            by = np.concatenate(
                buf_y[-100:] + [ytr]
            )

            sw = np.concatenate([
                np.full(nb, 15.0),
                np.ones(len(ytr))
            ])

            clf = RandomForestClassifier(
                n_estimators=100,
                random_state=seed,
                n_jobs=-1
            )

            clf.fit(
                bx,
                by,
                sample_weight=sw
            )

            ref = np.vstack(win_X)[:3000]

            cool = 25

            retrains.append(t)
            aud = []

    # --------------------------------
    # Evaluation
    # --------------------------------

    tr = np.array(truth_recall)

    final = np.nanmean(tr[-30:])

    roll = np.array([
        np.nanmean(tr[max(0, i - 20):i + 1])
        for i in range(len(tr))
    ])

    bad = np.where(
        roll < base_recall - 0.10
    )[0]

    bad = bad[bad * BATCH > T * 0.50]

    true_t = (
        int(bad[0] * BATCH)
        if len(bad)
        else None
    )

    return {
        "seed": seed,
        "strategy": strategy,
        "budget": budget,
        "retrains": len(retrains),
        "retrain_times": retrains,
        "first_alarm": alarm_t,
        "true_degrade_t": true_t,
        "final_rare_recall": round(float(final), 3),
        "labels": int(spent)
    }


# ======================================
# Main experiment
# ======================================

if __name__ == "__main__":

    T = 60000

    strategies = [
        "never_retrain",
        "ks_retrain",
        "audit_random",
        "audit_class_aware"
    ]

    all_results = []

    print(
        f"Harmless drift: t={int(T * 0.25)}"
        f"-{int(T * 0.50)}"
    )

    print(
        f"Harmful drift starts: t={int(T * 0.50)}"
        f" (full by t={int(T * 0.65)})"
    )

    print("Label budget per run:", int(0.05 * T))

    for strategy in strategies:

        rs = [
            run(strategy, 0.05, seed, T)
            for seed in range(10)
        ]

        all_results.extend(rs)

        print("\n", strategy)

        print(
            "Retrains:",
            [r["retrains"] for r in rs]
        )

        print(
            "True degradation:",
            [r["true_degrade_t"] for r in rs]
        )

        print(
            "First alarm:",
            [r["first_alarm"] for r in rs]
        )

        print(
            "Final rare recall:",
            [r["final_rare_recall"] for r in rs]
        )

        print(
            "Labels:",
            [r["labels"] for r in rs]
        )

    # Save CSV
    with open(
        "simulation_results.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    expected = int(0.05 * T)

    print("\nResults saved to simulation_results.csv")

    print("Expected labels per run:", expected)

    print(
        "All runs use exact budget:",
        all(r["labels"] == expected for r in all_results)
    )
