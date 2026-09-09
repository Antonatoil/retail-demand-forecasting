IF DB_ID('RetailForecasting') IS NULL
BEGIN
    CREATE DATABASE RetailForecasting;
END;
GO

USE RetailForecasting;
GO


IF OBJECT_ID('dbo.sales_daily', 'U') IS NOT NULL
    DROP TABLE dbo.sales_daily;

IF OBJECT_ID('dbo.items', 'U') IS NOT NULL
    DROP TABLE dbo.items;

IF OBJECT_ID('dbo.stores', 'U') IS NOT NULL
    DROP TABLE dbo.stores;
GO


CREATE TABLE dbo.stores
(
    store_nbr   INT           NOT NULL PRIMARY KEY,
    city        NVARCHAR(100) NULL,
    state       NVARCHAR(100) NULL,
    store_type  NVARCHAR(20)  NULL,
    cluster     INT           NULL
);
GO


CREATE TABLE dbo.items
(
    item_nbr    INT            NOT NULL PRIMARY KEY,
    family      NVARCHAR(100)  NULL,
    class       INT            NULL
);
GO


CREATE TABLE dbo.sales_daily
(
    sale_date   DATE           NOT NULL,
    store_nbr   INT            NOT NULL,
    item_nbr    INT            NOT NULL,
    unit_sales  DECIMAL(18,4)  NULL,

    CONSTRAINT PK_sales_daily
        PRIMARY KEY (sale_date, store_nbr, item_nbr),

    CONSTRAINT FK_sales_store
        FOREIGN KEY (store_nbr)
        REFERENCES dbo.stores(store_nbr),

    CONSTRAINT FK_sales_item
        FOREIGN KEY (item_nbr)
        REFERENCES dbo.items(item_nbr)
);
GO


CREATE INDEX IX_sales_store_item_date
ON dbo.sales_daily
(
    store_nbr,
    item_nbr,
    sale_date
);
GO


CREATE INDEX IX_sales_date
ON dbo.sales_daily
(
    sale_date
);
GO
