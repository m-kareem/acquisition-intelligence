-- SQLite. One row per historical property, including properties without a deal.
-- Pre-aggregate deals to prevent one-to-many joins inflating the denominator.
WITH outcome AS (
  SELECT property_id, SUM(gross_margin) AS margin
  FROM acquisitions GROUP BY property_id
)
SELECT market, segment, COUNT(*) AS properties,
       COUNT(outcome.property_id) AS acquired_properties,
       AVG(COALESCE(margin, 0)) AS margin_per_property
FROM properties LEFT JOIN outcome USING (property_id)
GROUP BY market, segment;
