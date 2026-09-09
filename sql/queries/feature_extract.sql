WITH joined_sales AS
(
    SELECT
        s.sale_date,
        s.store_nbr,
        s.item_nbr,
        CAST(s.unit_sales AS FLOAT) AS unit_sales,

        i.family,
        i.class,

        st.city,
        st.state,
        st.store_type,
        st.cluster

    FROM dbo.sales_daily AS s

    INNER JOIN dbo.items AS i
        ON s.item_nbr = i.item_nbr

    INNER JOIN dbo.stores AS st
        ON s.store_nbr = st.store_nbr
),

features AS
(
    SELECT
        *,

        LAG(unit_sales, 1) OVER
        (
            PARTITION BY store_nbr, item_nbr
            ORDER BY sale_date
        ) AS demand_lag_1,

        LAG(unit_sales, 7) OVER
        (
            PARTITION BY store_nbr, item_nbr
            ORDER BY sale_date
        ) AS demand_lag_7,

        LAG(unit_sales, 14) OVER
        (
            PARTITION BY store_nbr, item_nbr
            ORDER BY sale_date
        ) AS demand_lag_14,

        AVG(unit_sales) OVER
        (
            PARTITION BY store_nbr, item_nbr
            ORDER BY sale_date

            ROWS BETWEEN
                7 PRECEDING
                AND 1 PRECEDING
        ) AS rolling_mean_7,

        AVG(unit_sales) OVER
        (
            PARTITION BY store_nbr, item_nbr
            ORDER BY sale_date

            ROWS BETWEEN
                28 PRECEDING
                AND 1 PRECEDING
        ) AS rolling_mean_28,

        SUM(unit_sales) OVER
        (
            PARTITION BY
                store_nbr,
                sale_date
        ) AS store_daily_demand,

        ROW_NUMBER() OVER
        (
            PARTITION BY
                store_nbr,
                item_nbr

            ORDER BY
                sale_date DESC
        ) AS recency_rank

    FROM joined_sales
)

SELECT TOP (__TOP_N__)

    sale_date,
    store_nbr,
    item_nbr,

    family,
    class,

    city,
    state,
    store_type,
    cluster,

    unit_sales,

    demand_lag_1,
    demand_lag_7,
    demand_lag_14,

    rolling_mean_7,
    rolling_mean_28,

    store_daily_demand,

    recency_rank

FROM features

ORDER BY
    sale_date DESC,
    store_nbr,
    item_nbr;
