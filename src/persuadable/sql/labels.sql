-- Monthly churn cohort and label.
--
-- Cohort for a month: users whose membership, as known on the first day of the
-- month (the cutoff), expires within that month.
-- Label: churned unless a non-cancel transaction made on or after the cutoff
-- extends the membership past that expiry, and is made no later than 30 days
-- after it. The 30-day rule follows the WSDM 2018 challenge definition; how it
-- treats edge cases is checked against the official labels in Phase 1.
--
-- Parameters: $cutoff (first day of the month), $next_month (first day of the next).

WITH known_at_cutoff AS (
    SELECT
        msno,
        membership_expire_date AS expire_date,
        row_number() OVER (
            PARTITION BY msno
            ORDER BY transaction_date DESC, membership_expire_date DESC
        ) AS rn
    FROM transactions
    WHERE transaction_date < $cutoff
),
cohort AS (
    SELECT msno, expire_date
    FROM known_at_cutoff
    WHERE rn = 1
      AND expire_date >= $cutoff
      AND expire_date < $next_month
),
renewals AS (
    SELECT c.msno, min(t.transaction_date) AS renewed_on
    FROM cohort AS c
    JOIN transactions AS t ON t.msno = c.msno
    WHERE t.transaction_date >= $cutoff
      AND t.is_cancel = 0
      AND t.membership_expire_date > c.expire_date
      AND t.transaction_date <= c.expire_date + INTERVAL 30 DAY
    GROUP BY c.msno
)
SELECT
    c.msno,
    c.expire_date,
    r.renewed_on,
    CAST(r.msno IS NULL AS INTEGER) AS is_churn
FROM cohort AS c
LEFT JOIN renewals AS r ON r.msno = c.msno
ORDER BY c.msno
