SELECT snapshot,count(*) FROM features.credit GROUP BY snapshot;
SELECT features.backfill(current_date,current_date);
SELECT f.*,c.y,c.age FROM features.credit f JOIN cleaned.credit c USING(snapshot,id)
 WHERE snapshot=current_date ORDER BY id LIMIT 10;
