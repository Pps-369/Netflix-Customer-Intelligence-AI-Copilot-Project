-- =====================================================================
--  Netflix Customer Intelligence — relational schema
--  Written for PostgreSQL. The same file also runs unchanged on SQLite,
--  which the project uses as a zero-setup fallback.
--
--  Load order follows the foreign keys: customers -> plans -> subscriptions
--  -> content -> viewing -> payments -> tickets -> feedback -> churn labels
--  -> customer_scores (written after model training).
--
--  Columns marked "cleaning flag" are added by src/data_processing/cleaning.py
--  so every correction stays auditable inside the database.
-- =====================================================================

DROP TABLE IF EXISTS customer_scores;
DROP TABLE IF EXISTS churn_labels;
DROP TABLE IF EXISTS customer_feedback;
DROP TABLE IF EXISTS support_tickets;
DROP TABLE IF EXISTS payments;
DROP TABLE IF EXISTS viewing_activity;
DROP TABLE IF EXISTS content;
DROP TABLE IF EXISTS subscriptions;
DROP TABLE IF EXISTS subscription_plans;
DROP TABLE IF EXISTS customers;

-- 1. customers — hub table
CREATE TABLE customers (
    customer_id          VARCHAR(12)  NOT NULL,
    first_name           VARCHAR(50),
    last_name            VARCHAR(50),
    age                  SMALLINT,
    gender               VARCHAR(25),
    country              VARCHAR(60),
    state_or_region      VARCHAR(60),
    city                 VARCHAR(60),
    registration_date    DATE,
    acquisition_channel  VARCHAR(50),
    customer_segment     VARCHAR(30),
    preferred_language   VARCHAR(30),
    CONSTRAINT pk_customers PRIMARY KEY (customer_id)
);

-- 2. subscription_plans
CREATE TABLE subscription_plans (
    plan_id         VARCHAR(10)   NOT NULL,
    plan_name       VARCHAR(30)   NOT NULL,
    monthly_price   NUMERIC(6,2)  NOT NULL,
    video_quality   VARCHAR(30),
    max_devices     SMALLINT,
    advertisements  VARCHAR(5),
    CONSTRAINT pk_subscription_plans PRIMARY KEY (plan_id)
);

-- 3. subscriptions — one row per plan segment
CREATE TABLE subscriptions (
    subscription_id          VARCHAR(12)   NOT NULL,
    customer_id              VARCHAR(12)   NOT NULL,
    plan_id                  VARCHAR(10)   NOT NULL,
    subscription_start_date  DATE          NOT NULL,
    subscription_end_date    DATE,                       -- NULL = still running
    subscription_status      VARCHAR(20),                -- Active / Cancelled / Plan Changed
    auto_renew               BOOLEAN,
    cancellation_date        DATE,
    cancellation_reason      VARCHAR(80),
    monthly_price            NUMERIC(6,2),               -- price actually billed
    price_differs_from_plan  BOOLEAN,                    -- cleaning flag
    CONSTRAINT pk_subscriptions PRIMARY KEY (subscription_id),
    CONSTRAINT fk_subscriptions_customer FOREIGN KEY (customer_id) REFERENCES customers (customer_id),
    CONSTRAINT fk_subscriptions_plan FOREIGN KEY (plan_id) REFERENCES subscription_plans (plan_id)
);

-- 4. content
CREATE TABLE content (
    content_id          VARCHAR(10)   NOT NULL,
    title               VARCHAR(150)  NOT NULL,
    content_type        VARCHAR(30),
    genre               VARCHAR(30),
    release_year        SMALLINT,
    duration_minutes    SMALLINT,
    content_language    VARCHAR(30),
    production_country  VARCHAR(60),
    maturity_rating     VARCHAR(10),
    CONSTRAINT pk_content PRIMARY KEY (content_id)
);

-- 5. viewing_activity — largest table, primary engagement signal
CREATE TABLE viewing_activity (
    viewing_id                VARCHAR(14)   NOT NULL,
    customer_id               VARCHAR(12)   NOT NULL,
    content_id                VARCHAR(10)   NOT NULL,
    viewing_date              DATE          NOT NULL,
    watch_duration_minutes    SMALLINT,                  -- capped at 300
    completion_percentage     NUMERIC(5,2),
    device_type               VARCHAR(30),
    login_location            VARCHAR(60),
    session_duration_minutes  SMALLINT,
    watch_outlier             BOOLEAN,                   -- cleaning flag
    completion_imputed        BOOLEAN,                   -- cleaning flag
    CONSTRAINT pk_viewing_activity PRIMARY KEY (viewing_id),
    CONSTRAINT fk_viewing_customer FOREIGN KEY (customer_id) REFERENCES customers (customer_id),
    CONSTRAINT fk_viewing_content FOREIGN KEY (content_id) REFERENCES content (content_id)
);

-- 6. payments
CREATE TABLE payments (
    payment_id             VARCHAR(14)   NOT NULL,
    customer_id            VARCHAR(12)   NOT NULL,
    payment_date           DATE          NOT NULL,
    amount                 NUMERIC(7,2),               -- cleaned amount
    payment_method         VARCHAR(30),
    payment_status         VARCHAR(15),                -- Success / Failed
    failed_payment_reason  VARCHAR(60),
    amount_raw             NUMERIC(7,2),               -- cleaning flag: amount as shipped
    subscription_id        VARCHAR(12),                -- reconciled during cleaning
    after_cancellation     BOOLEAN,                    -- cleaning flag
    amount_flag            VARCHAR(30),                -- cleaning flag
    CONSTRAINT pk_payments PRIMARY KEY (payment_id),
    CONSTRAINT fk_payments_customer FOREIGN KEY (customer_id) REFERENCES customers (customer_id),
    CONSTRAINT fk_payments_subscription FOREIGN KEY (subscription_id) REFERENCES subscriptions (subscription_id)
);

-- 7. support_tickets
CREATE TABLE support_tickets (
    ticket_id                    VARCHAR(12)  NOT NULL,
    customer_id                  VARCHAR(12)  NOT NULL,
    ticket_date                  DATE,                   -- NULL where the raw date was invalid
    issue_category               VARCHAR(40),
    issue_subcategory            VARCHAR(60),
    priority                     VARCHAR(15),
    ticket_status                VARCHAR(15),
    resolution_time_hours        NUMERIC(6,1),
    customer_satisfaction_score  SMALLINT,
    ticket_description           TEXT,
    support_agent_id             VARCHAR(10),
    ticket_date_invalid          BOOLEAN,                -- cleaning flag
    CONSTRAINT pk_support_tickets PRIMARY KEY (ticket_id),
    CONSTRAINT fk_tickets_customer FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

-- 8. customer_feedback
CREATE TABLE customer_feedback (
    feedback_id               VARCHAR(12)  NOT NULL,
    customer_id               VARCHAR(12)  NOT NULL,
    feedback_date             DATE,
    rating                    SMALLINT,
    feedback_text             TEXT,
    sentiment_label           VARCHAR(15),             -- as shipped (~5% disagree with rating)
    sentiment_validated       VARCHAR(15),             -- cleaning flag: label implied by rating
    sentiment_label_mismatch  BOOLEAN,                 -- cleaning flag
    CONSTRAINT pk_customer_feedback PRIMARY KEY (feedback_id),
    CONSTRAINT fk_feedback_customer FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

-- 9. churn_labels — 1:1 outcome table
CREATE TABLE churn_labels (
    customer_id   VARCHAR(12)  NOT NULL,
    churned       BOOLEAN      NOT NULL,
    churn_date    DATE,
    churn_reason  VARCHAR(80),
    CONSTRAINT pk_churn_labels PRIMARY KEY (customer_id),
    CONSTRAINT fk_churn_customer FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

-- 10. customer_scores — model outputs, written by src/pipeline.py after training
CREATE TABLE customer_scores (
    customer_id            VARCHAR(12)   NOT NULL,
    churn_probability      NUMERIC(6,4),
    risk_tier              VARCHAR(10),               -- High / Medium / Low
    segment_id             SMALLINT,
    segment_name           VARCHAR(60),
    clv_actual             NUMERIC(10,2),             -- sum of successful payments
    clv_predicted          NUMERIC(10,2),
    expected_revenue_12m   NUMERIC(10,2),             -- monthly price x 12 x (1 - churn probability)
    revenue_at_risk_12m    NUMERIC(10,2),             -- monthly price x 12 x churn probability
    health_score           NUMERIC(5,1),              -- 0-100, higher = healthier
    recommended_action     VARCHAR(60),
    CONSTRAINT pk_customer_scores PRIMARY KEY (customer_id),
    CONSTRAINT fk_scores_customer FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

-- Indexes tuned for the analytics workload
CREATE INDEX idx_subscriptions_customer ON subscriptions (customer_id);
CREATE INDEX idx_subscriptions_plan     ON subscriptions (plan_id);
CREATE INDEX idx_subscriptions_status   ON subscriptions (subscription_status);
CREATE INDEX idx_viewing_customer       ON viewing_activity (customer_id);
CREATE INDEX idx_viewing_content        ON viewing_activity (content_id);
CREATE INDEX idx_viewing_date           ON viewing_activity (viewing_date);
CREATE INDEX idx_payments_customer      ON payments (customer_id);
CREATE INDEX idx_payments_date          ON payments (payment_date);
CREATE INDEX idx_payments_status        ON payments (payment_status);
CREATE INDEX idx_tickets_customer       ON support_tickets (customer_id);
CREATE INDEX idx_tickets_category       ON support_tickets (issue_category);
CREATE INDEX idx_tickets_date           ON support_tickets (ticket_date);
CREATE INDEX idx_feedback_customer      ON customer_feedback (customer_id);
CREATE INDEX idx_feedback_sentiment     ON customer_feedback (sentiment_label);
CREATE INDEX idx_customers_country      ON customers (country);
CREATE INDEX idx_customers_segment      ON customers (customer_segment);
CREATE INDEX idx_scores_risk            ON customer_scores (risk_tier);
