-- Feature table: one row per (series, forecast origin, target day), with target day in origin + 1 ... origin + 14.
-- Needs a table `origins(origin date)`; features.py creates it.
-- Point-in-time rule: "past" features use only rows dated <= origin;
-- "known ahead" features (price, discount, calendar) come from the target day itself;
-- "competition" features use the target day's total_orders: Kaggle's test file gives them,
-- a real warehouse would not know them in advance (8.2 explains the two modes).

with
-- 1. Clean history (decisions from 7.3)
clean as (
    select unique_id, warehouse, date, sales, availability, sell_price_main, total_orders
    from sales_train
    where sales is not null                                          -- 52 rows with missing sales
      and not (warehouse = 'Munich_1'    and date < date '2021-06-09')  -- start-up period
      and not (warehouse = 'Frankfurt_1' and date < date '2022-02-01')
),
-- total_orders is not unique per warehouse-day (7.3), so take the median
warehouse_orders as (
    select warehouse, date, median(total_orders) as orders
    from clean group by warehouse, date
),

-- 2. A dense daily grid per series, so "the last 28 rows" always means "the last 28 days".
--    Days with no row stay in the grid with null sales: missing, not zero.
span as (
    select unique_id, min(date) as first_day
    from clean group by unique_id
),
grid as (
    select s.unique_id,
           unnest(generate_series(s.first_day, (select max(origin) from origins), interval 1 day))::date as date
    from span s
    where s.first_day <= (select max(origin) from origins)
),
daily as (
    select g.unique_id, g.date,
           c.sales,
           c.availability,
           c.sell_price_main,
           case when c.availability = 1 then c.sales end as sales_in_stock,  -- stock-out days -> null
           case when c.sales is not null then w.orders end as orders_listed     -- orders on days it sold
    from grid g
    left join clean c using (unique_id, date)
    left join warehouse_orders w on w.warehouse = c.warehouse and w.date = g.date
),

-- 3. Rolling statistics on every day. avg(), sum() and count() skip nulls,
--    so missing days and stock-out days drop out of the averages automatically.
rolled as (
    select unique_id, date,
           avg(sales_in_stock)  over last_7  as mean_7_in_stock,
           avg(sales_in_stock)  over last_28 as mean_28_in_stock,
           count(sales)         over last_28 as days_listed_28,
           avg(availability)    over last_28 as availability_28,
           avg(sell_price_main) over last_28 as price_mean_28,
           max(case when sales is not null then date end)
               over (partition by unique_id order by date rows unbounded preceding) as last_sale_day,
           avg(sales)           over last_14 as mean_14,
           -- share of the warehouse's orders that bought this product, over the last 28 days
           sum(sales) over last_28 / sum(orders_listed) over last_28 as order_share_28,
           -- long-run level: slow to change, so still valid 14 days after the origin
           avg(sales_in_stock)  over last_91  as mean_91_in_stock,
           avg(sales_in_stock)  over last_364 as mean_364_in_stock,
           avg(sell_price_main) over last_364 as price_mean_364
    from daily
    window last_7  as (partition by unique_id order by date rows between 6 preceding and current row),
           last_14 as (partition by unique_id order by date rows between 13 preceding and current row),
           last_28 as (partition by unique_id order by date rows between 27 preceding and current row),
           last_91  as (partition by unique_id order by date rows between 90 preceding and current row),
           last_364 as (partition by unique_id order by date rows between 363 preceding and current row)
),
-- same weekday only: the last 4 occurrences of that weekday
same_weekday as (
    select unique_id, date,
           sales as sales_same_weekday,
           avg(sales_in_stock) over (partition by unique_id, dayofweek(date) order by date
                                     rows between 3 preceding and current row) as mean_same_weekday_4
    from daily
),

-- 4. Average warehouse orders over the last 7 days. Past-only (production mode).
orders_rolled as (
    select o.origin, w.warehouse, avg(w.orders) as orders_mean_7
    from origins o
    join warehouse_orders w on w.date between o.origin - interval 6 day and o.origin
    group by o.origin, w.warehouse
),

-- 5. Target rows: every listed day after the origin, from train (with sales) or test (without)
targets as (
    select unique_id, warehouse, date, sales, availability, sell_price_main,
           type_0_discount, type_1_discount, type_2_discount, type_3_discount,
           type_4_discount, type_5_discount, type_6_discount
    from sales_train where sales is not null
    union all
    select unique_id, warehouse, date, null, null, sell_price_main,
           type_0_discount, type_1_discount, type_2_discount, type_3_discount,
           type_4_discount, type_5_discount, type_6_discount
    from sales_test
),
-- 6. Known ahead, per target day: the product next to its neighbours on the shelf
target_items as (
    select t.unique_id, t.warehouse, t.date, t.sell_price_main,
           split_part(i.name, '_', 1) as common_name,         -- "Banana_32" -> "Banana"
           i.L3_category_name_en as category_l3,
           greatest(0, t.type_0_discount, t.type_1_discount, t.type_2_discount,
                    t.type_3_discount, t.type_4_discount, t.type_5_discount) as max_discount_0_5
    from targets t join inventory i using (unique_id)
),
item_context as (
    select unique_id, date,
           count(*)              over same_name as name_products,      -- products sharing the name
           avg(max_discount_0_5) over same_name_sorted as name_discount_mean,
           sell_price_main / median(sell_price_main) over same_l3 as price_vs_l3   -- vs category
    from target_items
    window same_name as (partition by warehouse, date, common_name),
           -- a fixed row order inside the group, so the floating-point sum is the same every run
           same_name_sorted as (partition by warehouse, date, common_name order by unique_id
                                rows between unbounded preceding and unbounded following),
           same_l3   as (partition by warehouse, date, category_l3)
),
-- calendar: is the day before / after a holiday?
calendar_ext as (
    select *,
           coalesce(lead(holiday) over w, 0) as holiday_tomorrow,
           coalesce(lag(holiday)  over w, 0) as holiday_yesterday
    from calendar
    window w as (partition by warehouse order by date)
),
-- 7. Competition mode: the warehouse's orders on the target day itself (train and test files)
target_orders as (
    select warehouse, date, median(total_orders) as orders_target
    from (select warehouse, date, total_orders from clean
          union all
          select warehouse, date, total_orders from sales_test)
    group by warehouse, date
),
pairs as (
    select o.origin, t.*, datediff('day', o.origin, t.date) as h
    from origins o
    join targets t on t.date > o.origin and t.date <= o.origin + interval 14 day
)

select
    -- keys
    p.unique_id, p.warehouse, p.origin, p.date, p.h,
    -- product attributes
    i.L1_category_name_en as category_l1,
    i.L2_category_name_en as category_l2,
    i.L3_category_name_en as category_l3,
    i.L4_category_name_en as category_l4,
    i.name,
    split_part(i.name, '_', 1)     as common_name,
    -- known ahead: calendar of the target day
    dayofweek(p.date)              as weekday,           -- 0 = Sunday
    c.holiday,
    c.shops_closed,
    c.school_holidays,
    c.winter_school_holidays,
    c.holiday_tomorrow,
    c.holiday_yesterday,
    sin(2 * pi() * dayofyear(p.date) / 365.25) as day_of_year_sin,   -- smooth yearly season
    cos(2 * pi() * dayofyear(p.date) / 365.25) as day_of_year_cos,
    datediff('day', date '2020-01-01', p.date) as days_since_2020,
    -- known ahead: planned price and promotion of the target day
    p.sell_price_main              as price,
    greatest(0, p.type_0_discount, p.type_1_discount, p.type_2_discount, p.type_3_discount,
             p.type_4_discount, p.type_5_discount, p.type_6_discount) as discount,  -- negatives -> 0
    p.sell_price_main / r.price_mean_28 as relative_price,  -- target-day price / 28-day average at origin
    p.sell_price_main / r.price_mean_364 as price_vs_364,   -- ... / one-year average at origin
    greatest(0, p.type_0_discount) as type_0_discount,
    greatest(0, p.type_1_discount) as type_1_discount,
    greatest(0, p.type_2_discount) as type_2_discount,
    greatest(0, p.type_3_discount) as type_3_discount,
    greatest(0, p.type_4_discount) as type_4_discount,
    greatest(0, p.type_5_discount) as type_5_discount,
    greatest(0, p.type_6_discount) as type_6_discount,
    greatest(0, p.type_0_discount, p.type_1_discount, p.type_2_discount, p.type_3_discount,
             p.type_4_discount, p.type_5_discount) as max_discount_0_5,   -- type 6 left out (8.2)
    x.name_products,
    x.name_discount_mean,
    x.price_vs_l3,
    -- past only: as of the origin
    r.mean_7_in_stock,
    r.mean_28_in_stock,
    r.days_listed_28,
    r.availability_28,
    datediff('day', r.last_sale_day, p.origin) as days_since_last_sale,
    s.sales_same_weekday,          -- the seasonal naive forecast
    s.mean_same_weekday_4,
    ord.orders_mean_7,
    r.mean_14,
    r.order_share_28,
    r.mean_91_in_stock,
    r.mean_364_in_stock,
    -- competition mode: the target day's orders
    o.orders_target,
    o.orders_target / ord.orders_mean_7 as orders_ratio,             -- busier than last week?
    r.order_share_28 * o.orders_target  as share_x_orders,           -- share-based estimate
    s.mean_same_weekday_4 * o.orders_target / ord.orders_mean_7 as same_weekday_x_ratio,
    -- labels (not features): only known after the target day
    p.sales                        as target_sales,
    p.availability                 as target_availability
from pairs p
join inventory i using (unique_id)
join calendar_ext c on c.warehouse = p.warehouse and c.date = p.date
left join item_context x on x.unique_id = p.unique_id and x.date = p.date
left join target_orders o on o.warehouse = p.warehouse and o.date = p.date
left join rolled r on r.unique_id = p.unique_id and r.date = p.origin
left join same_weekday s on s.unique_id = p.unique_id
                        and s.date = p.date - (7 * ceil(p.h / 7))::int   -- same weekday, on or before origin
left join orders_rolled ord on ord.origin = p.origin and ord.warehouse = p.warehouse
