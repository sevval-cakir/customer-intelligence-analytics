-- Customer-level segmentation outputs. One row per customer per snapshot.

CREATE TABLE IF NOT EXISTS customer_segments (
    customer_id        INTEGER NOT NULL REFERENCES customers (customer_id),
    snapshot_date      TEXT    NOT NULL,
    lifecycle_segment  TEXT    NOT NULL CHECK (lifecycle_segment IN (
                           'New Members', 'Highly Engaged', 'Regular Active',
                           'Declining Engagement', 'Inactive')),
    PRIMARY KEY (customer_id, snapshot_date)
);

-- K-Means cluster assignments. cluster_id is only meaningful within one
-- fitted model (one snapshot); never compare IDs across separate fits.
CREATE TABLE IF NOT EXISTS customer_clusters (
    customer_id        INTEGER NOT NULL REFERENCES customers (customer_id),
    snapshot_date      TEXT    NOT NULL,
    cluster_id         INTEGER NOT NULL,
    cluster_name       TEXT    NOT NULL,
    PRIMARY KEY (customer_id, snapshot_date)
);
