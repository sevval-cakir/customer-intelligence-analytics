-- Source data validation checks.
--
-- Each check returns a single number: the count of violating records.
-- A check passes when the count is 0.
-- Named parameters (:start_date, :end_date, :max_amount) come from config/settings.json.
--
-- Format: every check starts with "-- check: <name>" and "-- description: <text>".

-- check: customers_duplicate_id
-- description: customer_id is unique
SELECT COUNT(*) - COUNT(DISTINCT customer_id) FROM customers;

-- check: transactions_duplicate_id
-- description: transaction_id is unique
SELECT COUNT(*) - COUNT(DISTINCT transaction_id) FROM transactions;

-- check: loyalty_events_duplicate_id
-- description: event_id is unique
SELECT COUNT(*) - COUNT(DISTINCT event_id) FROM loyalty_events;

-- check: customers_missing_critical_values
-- description: No missing customer attributes
SELECT COUNT(*) FROM customers
WHERE registration_date IS NULL OR region IS NULL
   OR acquisition_channel IS NULL OR membership_tier IS NULL;

-- check: transactions_missing_critical_values
-- description: No missing transaction attributes
SELECT COUNT(*) FROM transactions
WHERE customer_id IS NULL OR transaction_date IS NULL OR transaction_amount IS NULL
   OR product_category IS NULL OR sales_channel IS NULL;

-- check: loyalty_events_missing_critical_values
-- description: No missing loyalty event attributes
SELECT COUNT(*) FROM loyalty_events
WHERE customer_id IS NULL OR event_date IS NULL OR event_type IS NULL
   OR points_earned IS NULL OR points_redeemed IS NULL;

-- check: invalid_date_format
-- description: All dates are valid ISO dates (YYYY-MM-DD)
SELECT
    (SELECT COUNT(*) FROM customers      WHERE date(registration_date) IS NOT registration_date)
  + (SELECT COUNT(*) FROM transactions   WHERE date(transaction_date)  IS NOT transaction_date)
  + (SELECT COUNT(*) FROM loyalty_events WHERE date(event_date)        IS NOT event_date);

-- check: registration_outside_window
-- description: Registration dates fall inside the data window
SELECT COUNT(*) FROM customers
WHERE registration_date < :start_date OR registration_date > :end_date;

-- check: transactions_outside_window
-- description: Transaction dates fall inside the data window
SELECT COUNT(*) FROM transactions
WHERE transaction_date < :start_date OR transaction_date > :end_date;

-- check: loyalty_events_outside_window
-- description: Loyalty event dates fall inside the data window
SELECT COUNT(*) FROM loyalty_events
WHERE event_date < :start_date OR event_date > :end_date;

-- check: transactions_before_registration
-- description: No purchase is dated before the customer registered
SELECT COUNT(*) FROM transactions t
JOIN customers c USING (customer_id)
WHERE t.transaction_date < c.registration_date;

-- check: loyalty_events_before_registration
-- description: No loyalty event is dated before the customer registered
SELECT COUNT(*) FROM loyalty_events e
JOIN customers c USING (customer_id)
WHERE e.event_date < c.registration_date;

-- check: transactions_orphan_customer
-- description: Every transaction belongs to a known customer
SELECT COUNT(*) FROM transactions t
LEFT JOIN customers c USING (customer_id)
WHERE c.customer_id IS NULL;

-- check: loyalty_events_orphan_customer
-- description: Every loyalty event belongs to a known customer
SELECT COUNT(*) FROM loyalty_events e
LEFT JOIN customers c USING (customer_id)
WHERE c.customer_id IS NULL;

-- check: loyalty_events_orphan_transaction
-- description: Every referenced transaction_id exists
SELECT COUNT(*) FROM loyalty_events e
LEFT JOIN transactions t USING (transaction_id)
WHERE e.transaction_id IS NOT NULL AND t.transaction_id IS NULL;

-- check: loyalty_transaction_customer_mismatch
-- description: A linked transaction belongs to the same customer and date as the event
SELECT COUNT(*) FROM loyalty_events e
JOIN transactions t USING (transaction_id)
WHERE e.customer_id <> t.customer_id OR e.event_date <> t.transaction_date;

-- check: invalid_transaction_amount
-- description: Transaction amounts are positive and below the plausibility limit
SELECT COUNT(*) FROM transactions
WHERE transaction_amount <= 0 OR transaction_amount > :max_amount;

-- check: invalid_event_type
-- description: Event types are within the allowed set
SELECT COUNT(*) FROM loyalty_events
WHERE event_type NOT IN ('enrollment', 'purchase_earn', 'redemption',
                         'birthday_bonus', 'campaign_bonus');

-- check: inconsistent_event_points
-- description: Points and transaction links match the event type
SELECT COUNT(*) FROM loyalty_events
WHERE points_earned < 0 OR points_redeemed < 0
   OR (event_type = 'purchase_earn' AND (transaction_id IS NULL OR points_redeemed <> 0))
   OR (event_type = 'redemption'    AND (transaction_id IS NULL OR points_redeemed <= 0 OR points_earned <> 0))
   OR (event_type IN ('enrollment', 'birthday_bonus', 'campaign_bonus')
       AND (transaction_id IS NOT NULL OR points_earned <= 0 OR points_redeemed <> 0));

-- check: one_enrollment_per_customer
-- description: Every customer has exactly one enrollment event, on the registration date
SELECT COUNT(*) FROM customers c
LEFT JOIN (
    SELECT customer_id, COUNT(*) AS n, MIN(event_date) AS enrolled_on
    FROM loyalty_events WHERE event_type = 'enrollment'
    GROUP BY customer_id
) e USING (customer_id)
WHERE e.n IS NOT 1 OR e.enrolled_on <> c.registration_date;

-- check: negative_points_balance
-- description: No customer has redeemed more points than earned
SELECT COUNT(*) FROM (
    SELECT customer_id FROM loyalty_events
    GROUP BY customer_id
    HAVING SUM(points_redeemed) > SUM(points_earned)
);

-- check: invalid_categorical_values
-- description: Region, channels, tier, and category use the allowed values
SELECT
    (SELECT COUNT(*) FROM customers WHERE region NOT IN ('North', 'South', 'East', 'West', 'Central'))
  + (SELECT COUNT(*) FROM customers WHERE acquisition_channel NOT IN
        ('In-Store Signup', 'Website', 'Mobile App', 'Referral', 'Social Media', 'Paid Search'))
  + (SELECT COUNT(*) FROM customers WHERE membership_tier NOT IN ('Bronze', 'Silver', 'Gold', 'Platinum'))
  + (SELECT COUNT(*) FROM transactions WHERE sales_channel NOT IN ('Store', 'Online'))
  + (SELECT COUNT(*) FROM transactions WHERE product_category NOT IN
        ('Apparel', 'Footwear', 'Home & Living', 'Beauty', 'Grocery', 'Electronics', 'Sports & Outdoors'));
