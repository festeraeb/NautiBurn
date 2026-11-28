//! `nautiburn-histodb refit`: finish the rule set of a consolidated store in place.
//!
//! The store keeps raw activation rows only for requests the rule did not predict ("diverged"),
//! requests of a group with no rule yet ("no_rule"), multi-token decodes and a 1-in-N sample.
//! Rules were only ever built by the one-off conversion, so new models stayed "no_rule" forever
//! and a workload that drifted under its rule was kept whole: the file grew ~34 GB a day.
//!
//! Per (model, class, phase) that has kept rows, refit:
//!   1. takes the expert set from `histogram_counts` (every request is tallied there, kept or not);
//!   2. scores the group's unbiased kept requests (all of them when there is no rule yet, else the
//!      1-in-N sample) and tests the rule on the newest fifth, which sets no number: it must leave
//!      at most `max_keep` of them "diverged";
//!   3. exports a sample of raw requests per group as JSON lines (for cold storage, e.g. tape);
//!   4. writes the rule, then deletes the raw rows of every kept request the new rule predicts.
//! Nothing is deleted for a group whose rule fails step 2, or in `dry_run`.
//! Histogram and co-firing tallies are never touched: they already count every request.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::Path;

use rusqlite::{params, Connection};

use crate::consolidate::{fnv1a, pick_set, KeepPolicy};
use crate::HistDbError;

#[derive(Debug, Clone)]
pub struct RefitOpts {
    pub keep_frac: f64,
    pub min_requests: usize,
    /// a rule is accepted only if at most this share of the held-out requests would still be kept
    pub max_keep: f64,
    pub version: String,
    pub dry_run: bool,
    pub export_dir: Option<std::path::PathBuf>,
    pub export_per_group: usize,
    pub only_model: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct GroupReport {
    pub model_id: String,
    pub class_id: String,
    pub phase: String,
    pub kept_requests: usize,
    pub reference_requests: usize,
    pub median_hit: f64,
    pub holdout_n: usize,
    pub holdout_keep_rate: f64,
    pub accepted: bool,
    pub why: String,
    pub would_release: usize,
    pub released: usize,
    pub exported: usize,
}

/// Median of a slice (upper middle), 0 when empty. Pure.
pub fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

/// Fit the median on the oldest four fifths, test on the newest fifth: (median, holdout n,
/// share of the holdout that would be kept as diverged). `rates` is oldest first. Pure.
pub fn holdout(rates: &[f64], margin: f64) -> (f64, usize, f64) {
    let cut = (rates.len() * 4 / 5).max(1).min(rates.len());
    let mut fit: Vec<f64> = rates[..cut].to_vec();
    let m = median(&mut fit);
    let test = &rates[cut..];
    if test.is_empty() {
        return (m, 0, 1.0);
    }
    let kept = test.iter().filter(|&&r| r < m - margin).count();
    (m, test.len(), kept as f64 / test.len() as f64)
}

fn hits_of(conn: &Connection, request_id: &str, phase: &str, set: &HashSet<(i64, i64)>) -> Result<(i64, i64), HistDbError> {
    let mut st = conn.prepare_cached(
        "SELECT layer, expert_id, COUNT(*) FROM activations WHERE request_id = ?1 AND phase = ?2 GROUP BY layer, expert_id",
    )?;
    let (mut hits, mut sel) = (0i64, 0i64);
    let rows = st.query_map(params![request_id, phase], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?)))?;
    for row in rows {
        let (layer, expert, n) = row?;
        sel += n;
        if set.contains(&(layer, expert)) {
            hits += n;
        }
    }
    Ok((hits, sel))
}

fn export_request(conn: &Connection, out: &mut impl Write, request_id: &str, phase: &str, reason: &str) -> Result<(), HistDbError> {
    let (model, class, n_tokens, sha, prompt): (String, String, Option<i64>, Option<String>, Option<String>) = conn.query_row(
        "SELECT model_id, class_id, n_tokens, prompt_sha256, prompt_text FROM requests WHERE request_id = ?1",
        params![request_id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
    )?;
    let mut st = conn.prepare_cached(
        "SELECT layer, token_pos, rank, expert_id, score, weight FROM activations WHERE request_id = ?1 AND phase = ?2 ORDER BY layer, token_pos, rank",
    )?;
    let rows: Vec<serde_json::Value> = st
        .query_map(params![request_id, phase], |r| {
            Ok(serde_json::json!([r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?, r.get::<_, i64>(3)?, r.get::<_, Option<f64>>(4)?, r.get::<_, Option<f64>>(5)?]))
        })?
        .collect::<Result<_, _>>()?;
    let line = serde_json::json!({"request_id": request_id, "model_id": model, "class_id": class, "phase": phase, "reason": reason,
        "n_tokens": n_tokens, "prompt_sha256": sha, "prompt_text": prompt,
        "columns": ["layer", "token_pos", "rank", "expert_id", "score", "weight"], "activations": rows});
    writeln!(out, "{line}").map_err(|e| HistDbError::Other(format!("export: {e}")))?;
    Ok(())
}

pub fn refit(db_path: &Path, o: &RefitOpts) -> Result<Vec<GroupReport>, HistDbError> {
    let mut conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_secs(120))?;
    let policy = KeepPolicy::load(&conn)?;
    let groups: Vec<(String, String, String)> = {
        let mut st = conn.prepare(
            "SELECT DISTINCT model_id, class_id, phase FROM request_summary WHERE rows_kept = 1 ORDER BY 1, 2, 3",
        )?;
        let v = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<Result<Vec<_>, _>>()?;
        v.into_iter().filter(|g: &(String, String, String)| o.only_model.as_ref().map_or(true, |m| m == &g.0)).collect()
    };
    if let Some(d) = &o.export_dir {
        std::fs::create_dir_all(d).map_err(|e| HistDbError::Other(format!("export dir: {e}")))?;
    }
    let mut reports = Vec::new();
    for (model, class, phase) in groups {
        let mut rep = GroupReport { model_id: model.clone(), class_id: class.clone(), phase: phase.clone(), ..Default::default() };
        let n_experts: i64 = conn.query_row("SELECT n_experts FROM models WHERE model_id = ?1", params![model], |r| r.get(0)).unwrap_or(0);
        let cells: BTreeMap<(i64, i64), i64> = {
            let mut st = conn.prepare("SELECT layer, expert_id, count FROM histogram_counts WHERE model_id = ?1 AND class_id = ?2 AND phase = ?3 AND count > 0")?;
            let v = st.query_map(params![model, class, phase], |r| Ok(((r.get(0)?, r.get(1)?), r.get(2)?)))?.collect::<Result<_, _>>()?;
            v
        };
        let hist_selections: i64 = cells.values().sum();
        let set = pick_set(&cells, n_experts, o.keep_frac);
        // kept requests, oldest first: (id, reason, n_tokens)
        let kept: Vec<(String, String, i64)> = {
            let mut st = conn.prepare(
                "SELECT request_id, COALESCE(reason, ''), COALESCE(n_tokens, 0) FROM request_summary
                 WHERE model_id = ?1 AND class_id = ?2 AND phase = ?3 AND rows_kept = 1 ORDER BY created_at, request_id",
            )?;
            let v = st.query_map(params![model, class, phase], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<Result<_, _>>()?;
            v
        };
        rep.kept_requests = kept.len();
        let had_rule = kept.iter().any(|k| k.1 != "no_rule");
        // score every kept request once against the candidate set
        let mut scored: Vec<(usize, i64, i64)> = Vec::with_capacity(kept.len());
        for (i, (id, _, _)) in kept.iter().enumerate() {
            let (h, s) = hits_of(&conn, id, &phase, &set)?;
            scored.push((i, h, s));
        }
        // unbiased reference: everything when the group never had a rule, else the random sample
        let reference: Vec<f64> = scored
            .iter()
            .filter(|(i, _, s)| *s > 0 && (!had_rule || kept[*i].1 == "sample"))
            .map(|(_, h, s)| *h as f64 / *s as f64)
            .collect();
        rep.reference_requests = reference.len();
        let (med, hn, hrate) = holdout(&reference, policy.margin);
        rep.median_hit = med;
        rep.holdout_n = hn;
        rep.holdout_keep_rate = hrate;
        rep.accepted = n_experts > 0 && reference.len() >= o.min_requests && hn >= 3 && hrate <= o.max_keep;
        rep.why = if n_experts == 0 {
            "model not in the models table".into()
        } else if reference.len() < o.min_requests {
            format!("only {} unbiased requests (need {})", reference.len(), o.min_requests)
        } else if hrate > o.max_keep {
            format!("rule too weak: {:.0}% of the held-out requests would still be kept", hrate * 100.0)
        } else {
            "ok".into()
        };
        // which kept requests the new rule predicts (their raw rows can go)
        let release: Vec<usize> = scored
            .iter()
            .filter(|(i, h, s)| {
                let (id, _, n_tok) = &kept[*i];
                policy.reason(id, &phase, *n_tok, Some((*h, *s, med))).is_none()
            })
            .map(|t| t.0)
            .collect();
        rep.would_release = if rep.accepted { release.len() } else { 0 };

        // cold-storage sample, taken before anything is deleted (hash order = a stable random pick)
        if let (Some(dir), true) = (&o.export_dir, o.export_per_group > 0 && !kept.is_empty()) {
            let mut pick: Vec<usize> = (0..kept.len()).collect();
            pick.sort_by_key(|&i| fnv1a(&kept[i].0));
            pick.truncate(o.export_per_group);
            let safe = |s: &str| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' }).collect::<String>();
            let path = dir.join(format!("{}__{}__{}.jsonl", safe(&model), safe(&class), safe(&phase)));
            let f = std::fs::File::create(&path).map_err(|e| HistDbError::Other(format!("{}: {e}", path.display())))?;
            let mut w = std::io::BufWriter::new(f);
            for &i in &pick {
                export_request(&conn, &mut w, &kept[i].0, &phase, &kept[i].1)?;
                rep.exported += 1;
            }
            w.flush().map_err(|e| HistDbError::Other(format!("export flush: {e}")))?;
        }

        if rep.accepted && !o.dry_run {
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT OR REPLACE INTO predict_rules (model_id, class_id, phase, version, keep_frac, selections, requests, median_hit)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![model, class, phase, o.version, o.keep_frac, hist_selections, reference.len() as i64, med],
            )?;
            tx.execute("DELETE FROM rule_experts WHERE model_id = ?1 AND class_id = ?2 AND phase = ?3 AND version = ?4", params![model, class, phase, o.version])?;
            for (layer, expert) in &set {
                tx.execute(
                    "INSERT INTO rule_experts (model_id, class_id, phase, version, layer, expert_id) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![model, class, phase, o.version, layer, expert],
                )?;
            }
            tx.commit()?;
            let released: HashSet<usize> = release.iter().copied().collect();
            for chunk in scored.chunks(200) {
                let tx = conn.transaction()?;
                for (i, h, s) in chunk {
                    let (id, _, n_tok) = &kept[*i];
                    if released.contains(i) {
                        tx.execute("DELETE FROM activations WHERE request_id = ?1 AND phase = ?2", params![id, phase])?;
                        tx.execute("DELETE FROM activation_near WHERE request_id = ?1 AND phase = ?2", params![id, phase])?;
                        tx.execute(
                            "UPDATE request_summary SET rows_kept = 0, reason = NULL, hits = ?2, rule_version = ?3 WHERE request_id = ?1",
                            params![id, h, o.version],
                        )?;
                        rep.released += 1;
                    } else {
                        let why = policy.reason(id, &phase, *n_tok, Some((*h, *s, med)));
                        tx.execute(
                            "UPDATE request_summary SET reason = ?2, hits = ?3, rule_version = ?4 WHERE request_id = ?1",
                            params![id, why, h, o.version],
                        )?;
                    }
                }
                tx.commit()?;
            }
        }
        println!(
            "{} | {} | {}: kept {} ref {} median {:.3} holdout {} keep-rate {:.2} -> {} ({}); release {}{}; exported {}",
            rep.model_id, rep.class_id, rep.phase, rep.kept_requests, rep.reference_requests, rep.median_hit, rep.holdout_n,
            rep.holdout_keep_rate, if rep.accepted { "ACCEPT" } else { "skip" }, rep.why, rep.would_release,
            if o.dry_run { " (dry run)".to_string() } else { format!(", released {}", rep.released) }, rep.exported
        );
        reports.push(rep);
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holdout_fits_old_and_tests_new() {
        // steady workload: nothing in the newest fifth falls under median - margin
        let steady: Vec<f64> = (0..50).map(|i| 0.80 + (i % 5) as f64 * 0.01).collect();
        let (m, n, rate) = holdout(&steady, 0.10);
        assert!((m - 0.82).abs() < 0.011 && n == 10 && rate == 0.0, "{m} {n} {rate}");
        // drifted workload: the newest fifth sits far below, so the rule must be refused
        let mut drift = steady.clone();
        for r in drift.iter_mut().skip(40) {
            *r = 0.40;
        }
        assert_eq!(holdout(&drift, 0.10).2, 1.0);
        assert_eq!(holdout(&[], 0.1).1, 0);
    }

    #[test]
    fn refit_builds_a_rule_exports_a_sample_and_releases_predicted_rows() {
        let dir = std::env::temp_dir().join(format!("nb-refit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dbp = dir.join("t.sqlite");
        {
            let db = crate::HistDb::open(&dbp).unwrap();
            let c = &db.conn;
            c.execute("INSERT INTO models (model_id, arch, n_layers, n_experts, top_k, hidden_size) VALUES ('toy','moe',1,4,1,8)", []).unwrap();
            c.execute("INSERT OR IGNORE INTO request_classes (class_id, label) VALUES ('code', 'code')", []).unwrap();
            // 40 requests of a group with no rule: 39 use experts 0/1 (the common ones), 1 uses expert 3
            for i in 0..40 {
                let id = format!("r{i:02}");
                let expert = if i == 7 { 3 } else { i % 2 };
                c.execute("INSERT INTO requests (request_id, model_id, class_id, source, phase_hint, n_tokens) VALUES (?1,'toy','code','t','prefill',4)", params![id]).unwrap();
                for tok in 0..4 {
                    c.execute("INSERT INTO activations (request_id, phase, layer, token_pos, rank, expert_id) VALUES (?1,'prefill',0,?2,0,?3)", params![id, tok, expert]).unwrap();
                }
                c.execute("INSERT INTO histogram_counts (model_id, class_id, phase, layer, expert_id, count) VALUES ('toy','code','prefill',0,?1,4)
                           ON CONFLICT(model_id, class_id, phase, layer, expert_id) DO UPDATE SET count = count + 4", params![expert]).unwrap();
                c.execute("INSERT INTO request_summary (request_id, model_id, class_id, phase, n_tokens, selections, rows_kept, reason, created_at)
                           VALUES (?1,'toy','code','prefill',4,4,1,'no_rule',?2)", params![id, format!("2026-11-01 00:00:{i:02}")]).unwrap();
            }
        }
        let opts = RefitOpts { keep_frac: 0.5, min_requests: 10, max_keep: 0.25, version: "t2".into(), dry_run: true,
            export_dir: Some(dir.join("export")), export_per_group: 5, only_model: None };
        let dry = refit(&dbp, &opts).unwrap();
        assert!(dry[0].accepted && dry[0].released == 0 && dry[0].exported == 5, "{:?}", dry[0]);
        let conn = Connection::open(&dbp).unwrap();
        let rows = |c: &Connection| c.query_row("SELECT COUNT(*) FROM activations", [], |r| r.get::<_, i64>(0)).unwrap();
        assert_eq!(rows(&conn), 160, "a dry run deletes nothing");
        let rep = refit(&dbp, &RefitOpts { dry_run: false, ..opts }).unwrap();
        let left: i64 = conn.query_row("SELECT COUNT(*) FROM request_summary WHERE rows_kept = 1", [], |r| r.get(0)).unwrap();
        // the odd request (expert 3 is outside the set) stays as diverged; the 1-in-50 sample may keep a few more
        let odd: (i64, Option<String>) = conn.query_row("SELECT rows_kept, reason FROM request_summary WHERE request_id = 'r07'", [], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
        assert_eq!(odd, (1, Some("diverged".to_string())));
        assert_eq!(rep[0].released as i64, 40 - left);
        assert!(rep[0].released >= 35, "{:?}", rep[0]);
        assert_eq!(rows(&conn), left * 4, "raw rows remain only for kept requests");
        let hist: i64 = conn.query_row("SELECT SUM(count) FROM histogram_counts", [], |r| r.get(0)).unwrap();
        assert_eq!(hist, 160, "tallies untouched");
        let exported = std::fs::read_to_string(dir.join("export/toy__code__prefill.jsonl")).unwrap();
        assert_eq!(exported.lines().count(), 5);
        assert!(exported.contains("\"activations\":[["));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
