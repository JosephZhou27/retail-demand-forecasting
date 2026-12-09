-- Data checks for the Rohlik tables.
-- Each check is a query that returns the offending rows: 0 rows = clean.
-- max_rows is how many offending rows we accept. 0 means "must never happen";
-- a positive number is a known, documented issue (the count on the 2024-06-02 data),
-- so the check fails if a new data delivery makes it worse.

-- name: duplicate_keys
-- max_rows: 0
-- why: one row per series and day; a duplicate would count sales twice
select 'train' as source, unique_id, date, count(*) as n
from sales_train group by unique_id, date having count(*) > 1
union all
select 'test', unique_id, date, count(*)
from sales_test group by unique_id, date having count(*) > 1;

-- name: series_in_one_warehouse
-- max_rows: 0
-- why: unique_id is product x warehouse, so it must map to exactly one warehouse
select unique_id, count(distinct warehouse) as n_warehouses
from sales_train group by unique_id having count(distinct warehouse) > 1;

-- name: test_after_train
-- max_rows: 0
-- why: the test period must start after the last training day, or we are scoring on seen days
select (select max(date) from sales_train) as last_train_day,
       (select min(date) from sales_test)  as first_test_day
where (select min(date) from sales_test) <= (select max(date) from sales_train);

-- name: test_series_known
-- max_rows: 0
-- why: every test series needs history, product attributes and a metric weight
select distinct t.unique_id,
       t.unique_id not in (select unique_id from sales_train)  as no_history,
       t.unique_id not in (select unique_id from inventory)    as no_attributes,
       t.unique_id not in (select unique_id from test_weights) as no_weight
from sales_test t
where t.unique_id not in (select unique_id from sales_train)
   or t.unique_id not in (select unique_id from inventory)
   or t.unique_id not in (select unique_id from test_weights);

-- name: calendar_covers_all_days
-- max_rows: 0
-- why: holiday features are joined on (warehouse, date); a missing day would silently get nulls
select s.warehouse, s.date
from (select warehouse, date from sales_train union select warehouse, date from sales_test) s
anti join calendar c using (warehouse, date);

-- name: availability_in_range
-- max_rows: 0
-- why: availability is the share of the day in stock, so it must be in (0, 1]
select unique_id, date, availability
from sales_train
where availability is null or availability <= 0 or availability > 1;

-- name: sales_not_negative
-- max_rows: 0
-- why: returns are not in this data, so negative sales would be an error
select unique_id, date, sales from sales_train where sales < 0;

-- name: price_positive
-- max_rows: 0
-- why: price feeds relative-price features; zero or missing prices break the ratios
select 'train' as source, unique_id, date, sell_price_main from sales_train
where sell_price_main is null or sell_price_main <= 0
union all
select 'test', unique_id, date, sell_price_main from sales_test
where sell_price_main is null or sell_price_main <= 0;

-- name: test_discounts_in_range
-- max_rows: 0
-- why: discounts are model inputs at prediction time, so the test file must be clean
select unique_id, date
from sales_test
where least(type_0_discount, type_1_discount, type_2_discount, type_3_discount,
            type_4_discount, type_5_discount, type_6_discount) < 0
   or greatest(type_0_discount, type_1_discount, type_2_discount, type_3_discount,
               type_4_discount, type_5_discount, type_6_discount) > 1;

-- name: test_series_stale
-- max_rows: 59
-- why: known; test series with no sale in the 28 days before the test, some last sold in 2022
with last_sale as (
    select unique_id, max(date) as last_day
    from sales_train where sales is not null group by unique_id
)
select unique_id, last_day
from last_sale
where unique_id in (select unique_id from sales_test)
  and last_day < (select max(date) from sales_train) - interval 27 day;

-- name: null_sales
-- max_rows: 52
-- why: known; 52 rows in Munich and Frankfurt's first weeks, total_orders is null too; drop them
select unique_id, date, warehouse from sales_train where sales is null;

-- name: train_negative_discounts
-- max_rows: 32
-- why: known; 32 rows in 7 series (2021-05 to 2022-10), down to -20.9; treat as no discount
select unique_id, date
from sales_train
where least(type_0_discount, type_1_discount, type_2_discount, type_3_discount,
            type_4_discount, type_5_discount, type_6_discount) < 0;

-- name: warehouse_days_missing
-- max_rows: 61
-- why: known; whole warehouses with no rows (Frankfurt and Munich right after opening, one holiday)
with span as (
    select warehouse, min(date) as first_day, max(date) as last_day
    from sales_train group by warehouse
),
all_days as (
    select warehouse, unnest(generate_series(first_day, last_day, interval 1 day))::date as date
    from span
)
select warehouse, date
from all_days
anti join (select distinct warehouse, date from sales_train) s using (warehouse, date);

-- name: total_orders_not_unique
-- max_rows: 7517
-- why: known; total_orders should be one number per warehouse and day but usually is not
select warehouse, date, count(distinct total_orders) as n_values
from sales_train
group by warehouse, date
having count(distinct total_orders) > 1;

-- name: price_jumps_3x
-- max_rows: 292
-- why: known; day-to-day price change of 3x or more, worth a look before price features
select unique_id, date, prev_price, sell_price_main
from (
    select unique_id, date, sell_price_main,
           lag(sell_price_main) over (partition by unique_id order by date) as prev_price
    from sales_train
)
where sell_price_main / prev_price >= 3 or sell_price_main / prev_price <= 1 / 3;
