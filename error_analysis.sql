SELECT
    p.model,
    n.scenario,
    SUM(CASE WHEN p.predicted_label = n.reference_label THEN 1 ELSE 0 END) AS correct,
    COUNT(*) AS notes,
    ROUND(AVG(CASE WHEN p.predicted_label = n.reference_label THEN 1.0 ELSE 0.0 END), 3) AS accuracy,
    SUM(CASE WHEN p.predicted_label = 'invalid' THEN 1 ELSE 0 END) AS invalid_outputs
FROM predictions AS p
JOIN notes AS n ON n.id = p.note_id
GROUP BY p.model, n.scenario
ORDER BY p.model, n.scenario;
