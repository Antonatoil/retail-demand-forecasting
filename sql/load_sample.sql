USE RetailForecasting;
GO

DELETE FROM dbo.sales_daily;
DELETE FROM dbo.items;
DELETE FROM dbo.stores;
GO


BULK INSERT dbo.stores
FROM '/var/opt/mssql/import/stores.csv'
WITH
(
    FORMAT = 'CSV',
    FIRSTROW = 2,
    FIELDQUOTE = '"',
    TABLOCK
);
GO


BULK INSERT dbo.items
FROM '/var/opt/mssql/import/items.csv'
WITH
(
    FORMAT = 'CSV',
    FIRSTROW = 2,
    FIELDQUOTE = '"',
    TABLOCK
);
GO


BULK INSERT dbo.sales_daily
FROM '/var/opt/mssql/import/sales_daily.csv'
WITH
(
    FORMAT = 'CSV',
    FIRSTROW = 2,
    FIELDQUOTE = '"',
    TABLOCK
);
GO
