-- Feature table: one row per (series, forecast origin, target day), with target day in origin + 1 ... origin + 14.
-- Needs a table `origins(origin date)`; features.py creates it.
-- Point-in-time rule: "past" features use only rows dated <= origin;
-- "known ahead" features (price, discount, calendar) come from the target day itself.

with
-- 1. Clean history (decisions from 7.3)
clean as (
    select unique_id, warehouse, date, sales, availability, sell_price_main, total_orders
    from sales_train
    where sales is not null                                          -- 52 rows with missing sales
      and not (warehouse = 'Munich_1'    and date < date '2021-06-09')  -- start-up period
      and not (warehouse = 'Frankfurt_1' and date < date '2022-02-01')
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
           case when c.availability = 1 then c.sales end as sales_in_stock  -- stock-out days -> null
    from grid g left join clean c using (unique_id, date)
),

-- 3. Rolling statistics on every day. avg() and count() skip nulls,
--    so missing days and stock-out days drop out of the averages automatically.
rolled as (
    select unique_id, date,
           avg(sales_in_stock)  over last_7  as mean_7_in_stock,
           avg(sales_in_stock)  over last_28 as mean_28_in_stock,
           count(sales)         over last_28 as days_listed_28,
           avg(availability)    over last_28 as availability_28,
           avg(sell_price_main) over last_28 as price_mean_28,
           max(case when sales is not null then date end)
               over (partition by unique_id order by date rows unbounded preceding) as last_sale_day
    from daily
    window last_7  as (partition by unique_id order by date rows between 6 preceding and current row),
           last_28 as (partition by unique_id order by date rows between 27 preceding and current row)
),
-- same weekday only: the last 4 occurrences of that weekday
same_weekday as (
    select unique_id, date,
           sales as sales_same_weekday,
           avg(sales_in_stock) over (partition by unique_id, dayofweek(date) order by date
                                     rows between 3 preceding and current row) as mean_same_weekday_4
    from daily
),

-- 4. Warehouse orders: total_orders is not unique per warehouse-day (7.3), so take the median,
--    then average the last 7 days. Past-only (production mode).
warehouse_orders as (
    select warehouse, date, median(total_orders) as orders
    from clean group by warehouse, date
),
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
    -- known ahead: calendar of the target day
    dayofweek(p.date)              as weekday,           -- 0 = Sunday
    c.holiday,
    c.shops_closed,
    c.school_holidays,
    c.winter_school_holidays,
    -- known ahead: planned price and promotion of the target day
    p.sell_price_main              as price,
    greatest(0, p.type_0_discount, p.type_1_discount, p.type_2_discount, p.type_3_discount,
             p.type_4_discount, p.type_5_discount, p.type_6_discount) as discount,  -- negatives -> 0
    p.sell_price_main / r.price_mean_28 as relative_price,  -- target-day price / 28-day average at origin
    -- past only: as of the origin
    r.mean_7_in_stock,
    r.mean_28_in_stock,
    r.days_listed_28,
    r.availability_28,
    datediff('day', r.last_sale_day, p.origin) as days_since_last_sale,
    s.sales_same_weekday,          -- the seasonal naive forecast
    s.mean_same_weekday_4,
    ord.orders_mean_7,
    -- labels (not features): only known after the target day
    p.sales                        as target_sales,
    p.availability                 as target_availability
from pairs p
join inventory i using (unique_id)
join calendar c on c.warehouse = p.warehouse and c.date = p.date
left join rolled r on r.unique_id = p.unique_id and r.date = p.origin
left join same_weekday s on s.unique_id = p.unique_id
                        and s.date = p.date - (7 * ceil(p.h / 7))::int   -- same weekday, on or before origin
left join orders_rolled ord on ord.origin = p.origin and ord.warehouse = p.warehouse
