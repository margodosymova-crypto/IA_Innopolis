CREATE OR REPLACE VIEW enriched.credit AS
 SELECT *, (income=-1)::int AS missing_income, d30+d60+d90 AS late_total,
 greatest(lines-estate,0) AS unsecured FROM cleaned.credit;

-- Повторная сборка диапазона не изменяет соседние срезы.
CREATE OR REPLACE FUNCTION cleaned.refresh(lo date, hi date) RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
 DELETE FROM cleaned.credit WHERE snapshot BETWEEN lo AND hi;
 INSERT INTO cleaned.credit
 SELECT min(id),y,least(util,3),age,least(d30,10),least(debt,10),
 least(coalesce(income,-1),50000),least(lines,50),least(d90,10),
 least(estate,10),least(d60,10),least(coalesce(deps,-1),10),snapshot
 FROM raw.credit WHERE snapshot BETWEEN lo AND hi AND age BETWEEN 18 AND 110
 GROUP BY snapshot,y,util,age,d30,debt,income,lines,d90,estate,d60,deps;
END $$;

CREATE OR REPLACE FUNCTION features.backfill(lo date, hi date) RETURNS bigint
LANGUAGE plpgsql AS $$
DECLARE n bigint;
BEGIN
 IF hi<lo THEN RAISE EXCEPTION 'Обратный диапазон дат'; END IF;
 PERFORM cleaned.refresh(lo,hi);
 DELETE FROM features.credit WHERE snapshot BETWEEN lo AND hi;
 INSERT INTO features.credit
 SELECT snapshot,id,util,d30,debt,income,lines,d90,estate,d60,deps,
 missing_income,late_total,unsecured FROM enriched.credit WHERE snapshot BETWEEN lo AND hi;
 GET DIAGNOSTICS n = ROW_COUNT;
 RETURN n;
END $$;
