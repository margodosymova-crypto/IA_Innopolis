CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS enriched;
CREATE SCHEMA IF NOT EXISTS features;
CREATE TABLE IF NOT EXISTS raw.credit(
 id integer, y smallint CHECK(y IN (0,1)), util float8, age int, d30 int,
 debt float8, income float8, lines int, d90 int, estate int, d60 int,
 deps int, snapshot date DEFAULT current_date, PRIMARY KEY(snapshot,id)
);
CREATE TABLE IF NOT EXISTS cleaned.credit (LIKE raw.credit INCLUDING ALL);
-- Метка и возраст хранятся отдельно от матрицы модели.
CREATE TABLE IF NOT EXISTS features.credit(
 snapshot date, id int, util float8, d30 int, debt float8, income float8,
 lines int, d90 int, estate int, d60 int, deps int,
 missing_income int, late_total int, unsecured int, PRIMARY KEY(snapshot,id)
);
