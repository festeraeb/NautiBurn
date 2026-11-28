//! Thin CLI: `nautiburn-histodb ingest scrape.json` and `ingest --allenai-olmoe dir/`.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use nautiburn_histodb::HistDb;

fn usage() -> ExitCode {
    eprintln!(
        "usage:\n  nautiburn-histodb ingest [--db PATH] scrape.json [more.json ...]   (several: one ok/err line each)\n  nautiburn-histodb ingest [--db PATH] --allenai-olmoe PATH\n  nautiburn-histodb ingest [--db PATH] --allenai-mixtral PATH\n  nautiburn-histodb ingest [--db PATH] --continuum-counts FILE
  nautiburn-histodb consolidate --from OLD.sqlite --to NEW.sqlite [--keep-frac 0.5] [--min-selections N] [--min-requests N] [--version v1]
  nautiburn-histodb pamp-export [--db PATH] [--out pamp_telemetry.jsonl] [--limit N]
        export new scrapes as PAMP moe_route records (watermarked, idempotent)"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        return usage();
    };
    // Bridge the scrape corpus into PAMP's telemetry stream. Separate
    // subcommand so the consume loop can call it right after an ingest batch
    // without re-reading anything.
    if cmd == "pamp-export" {
        let mut db = String::from("histodb.sqlite");
        let mut out = PathBuf::from(
            std::env::var("PAMP_TELEMETRY").unwrap_or_else(|_| {
                format!("{}/.cache/cesarops/pamp_telemetry.jsonl",
                        std::env::var("HOME").unwrap_or_default())
            }),
        );
        let mut limit = 500usize;
        while let Some(a) = args.next() {
            match a.as_str() {
                "--db" => db = args.next().unwrap_or_default(),
                "--out" => out = PathBuf::from(args.next().unwrap_or_default()),
                "--limit" => limit = args.next().and_then(|v| v.parse().ok()).unwrap_or(500),
                other => {
                    eprintln!("pamp-export: unknown arg {other}");
                    return ExitCode::from(2);
                }
            }
        }
        return match nautiburn_histodb::pamp::export_routes(&db, &out, limit) {
            Ok((reqs, routes)) => {
                println!("pamp-export requests={reqs} moe_route={routes} out={}", out.display());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("pamp-export failed: {e}");
                ExitCode::FAILURE
            }
        };
    }

    // One-off: a per-activation DB -> the consolidated store (rules, co-firing, summaries, kept rows).
    // The old file is opened read-only. Exit 0 only when every completeness check passed.
    if cmd == "consolidate" {
        let (mut from, mut to) = (None, None);
        let (mut keep_frac, mut min_sel, mut min_req) = (0.5f64, 200_000i64, 5usize);
        let mut version = String::from("v1");
        while let Some(a) = args.next() {
            match a.as_str() {
                "--from" => from = args.next().map(PathBuf::from),
                "--to" => to = args.next().map(PathBuf::from),
                "--keep-frac" => keep_frac = args.next().and_then(|v| v.parse().ok()).unwrap_or(0.5),
                "--min-selections" => min_sel = args.next().and_then(|v| v.parse().ok()).unwrap_or(200_000),
                "--min-requests" => min_req = args.next().and_then(|v| v.parse().ok()).unwrap_or(5),
                "--version" => version = args.next().unwrap_or_default(),
                other => {
                    eprintln!("consolidate: unknown arg {other}");
                    return ExitCode::from(2);
                }
            }
        }
        let (Some(from), Some(to)) = (from, to) else {
            eprintln!("consolidate needs --from OLD.sqlite --to NEW.sqlite");
            return ExitCode::from(2);
        };
        return match nautiburn_histodb::consolidate::consolidate(&from, &to, keep_frac, min_sel, min_req, &version) {
            Ok(rep) if rep.failures.is_empty() => {
                println!("COMPLETE: every check passed");
                ExitCode::SUCCESS
            }
            Ok(rep) => {
                println!("INCOMPLETE: {} check(s) failed", rep.failures.len());
                ExitCode::from(1)
            }
            Err(e) => {
                eprintln!("consolidate failed: {e}");
                ExitCode::FAILURE
            }
        };
    }

    // Finish the rule set in place: build rules for groups with kept rows, export a cold-storage
    // sample, and release the raw rows the new rules predict. Nothing is deleted with --dry-run.
    if cmd == "refit" {
        let mut db = None;
        let mut o = nautiburn_histodb::refit::RefitOpts {
            keep_frac: 0.5, min_requests: 30, max_keep: 0.25, version: String::new(), dry_run: false,
            export_dir: None, export_per_group: 200, only_model: None,
        };
        while let Some(a) = args.next() {
            match a.as_str() {
                "--db" => db = args.next().map(PathBuf::from),
                "--keep-frac" => o.keep_frac = args.next().and_then(|v| v.parse().ok()).unwrap_or(0.5),
                "--min-requests" => o.min_requests = args.next().and_then(|v| v.parse().ok()).unwrap_or(30),
                "--max-keep" => o.max_keep = args.next().and_then(|v| v.parse().ok()).unwrap_or(0.25),
                "--version" => o.version = args.next().unwrap_or_default(),
                "--dry-run" => o.dry_run = true,
                "--export" => o.export_dir = args.next().map(PathBuf::from),
                "--export-per-group" => o.export_per_group = args.next().and_then(|v| v.parse().ok()).unwrap_or(200),
                "--model" => o.only_model = args.next(),
                other => {
                    eprintln!("refit: unknown arg {other}");
                    return ExitCode::from(2);
                }
            }
        }
        let Some(db) = db else {
            eprintln!("refit needs --db FILE [--version NAME] [--dry-run] [--export DIR] [--export-per-group N] [--keep-frac F] [--min-requests N] [--max-keep F] [--model ID]");
            return ExitCode::from(2);
        };
        if o.version.is_empty() {
            eprintln!("refit needs --version NAME (e.g. r20261128)");
            return ExitCode::from(2);
        }
        return match nautiburn_histodb::refit::refit(&db, &o) {
            Ok(reps) => {
                let acc = reps.iter().filter(|r| r.accepted).count();
                println!("refit: {} groups, {} accepted, {} requests released{}", reps.len(), acc,
                    reps.iter().map(|r| if o.dry_run { r.would_release } else { r.released }).sum::<usize>(), if o.dry_run { " (dry run: nothing changed)" } else { "" });
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("refit failed: {e}");
                ExitCode::FAILURE
            }
        };
    }

    if cmd != "ingest" {
        return usage();
    }

    let mut db_path = PathBuf::from("histodb.sqlite");
    let mut allenai_olmoe: Option<PathBuf> = None;
    let mut allenai_mixtral: Option<PathBuf> = None;
    let mut continuum: Option<PathBuf> = None;
    let mut scrapes: Vec<PathBuf> = Vec::new();

    while let Some(a) = args.next() {
        match a.as_str() {
            "--db" => {
                let Some(p) = args.next() else {
                    eprintln!("--db needs a path");
                    return ExitCode::from(2);
                };
                db_path = PathBuf::from(p);
            }
            "--allenai-olmoe" => {
                let Some(p) = args.next() else {
                    eprintln!("--allenai-olmoe needs a JSONL file or directory");
                    return ExitCode::from(2);
                };
                allenai_olmoe = Some(PathBuf::from(p));
            }
            "--allenai-mixtral" => {
                let Some(p) = args.next() else {
                    eprintln!("--allenai-mixtral needs a JSONL file or directory");
                    return ExitCode::from(2);
                };
                allenai_mixtral = Some(PathBuf::from(p));
            }
            "--continuum-counts" => {
                let Some(p) = args.next() else {
                    eprintln!("--continuum-counts needs a JSON file");
                    return ExitCode::from(2);
                };
                continuum = Some(PathBuf::from(p));
            }
            other if other.starts_with('-') => {
                eprintln!("unknown flag {other}");
                return usage();
            }
            other => scrapes.push(PathBuf::from(other)),
        }
    }

    // Many scrape files in one call: the DB is opened (and counted) once per batch instead of once
    // per file, which is what kept the consume loop near 77 files/min. One line per file.
    if scrapes.len() > 1 {
        if allenai_olmoe.is_some() || allenai_mixtral.is_some() || continuum.is_some() {
            eprintln!("several scrape files cannot be combined with another import");
            return usage();
        }
        return match ingest_many(&db_path, &scrapes) {
            Ok(0) => ExitCode::SUCCESS,
            Ok(_) => ExitCode::from(1),
            Err(e) => {
                eprintln!("{e}");
                ExitCode::from(1)
            }
        };
    }
    let scrape = scrapes.pop();
    if let Err(e) = run(db_path, scrape, allenai_olmoe, allenai_mixtral, continuum) {
        eprintln!("{e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

/// Ingest each file, printing `ok <path>` or `err <path> <error>`; returns how many failed.
fn ingest_many(db_path: &PathBuf, paths: &[PathBuf]) -> Result<usize, Box<dyn std::error::Error>> {
    if let Some(parent) = db_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut db = HistDb::open(db_path)?;
    let mut failed = 0;
    for p in paths {
        match db.ingest_scrape_file(p, None) {
            Ok(_) => println!("ok {}", p.display()),
            Err(e) => {
                failed += 1;
                println!("err {} {}", p.display(), e.to_string().replace('\n', " "));
            }
        }
    }
    Ok(failed)
}

fn run(
    db_path: PathBuf,
    scrape: Option<PathBuf>,
    allenai_olmoe: Option<PathBuf>,
    allenai_mixtral: Option<PathBuf>,
    continuum: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = db_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut db = HistDb::open(&db_path)?;
    let before = db.histogram_row_count()?;
    println!("db={}", db_path.display());
    println!("table=histogram_counts");
    println!("histogram_counts_before={before}");

    match (scrape, allenai_olmoe, allenai_mixtral, continuum) {
        (Some(path), None, None, None) => {
            let rec = db.ingest_scrape_file(&path, None)?;
            println!("ingested={}", path.display());
            println!("request_id={}", rec.request_id);
            println!("model_id={}", rec.model_id);
            match db.request_dtype(&rec.request_id)? {
                Some(dt) => println!("dtype={dt}"),
                None => println!("dtype="),
            }
        }
        (None, Some(dir), None, None) => {
            let n = db.import_allenai_olmoe(&dir)?;
            println!("ingested_allenai_olmoe={} rows={n}", dir.display());
        }
        (None, None, Some(dir), None) => {
            let n = db.import_allenai_mixtral(&dir)?;
            println!("ingested_allenai_mixtral={} rows={n}", dir.display());
        }
        (None, None, None, Some(path)) => {
            let n = db.import_continuum_counts(&path)?;
            println!("ingested_continuum_counts={} cells={n}", path.display());
        }
        _ => {
            return Err("need exactly one of scrape.json | --allenai-olmoe PATH | --allenai-mixtral PATH | --continuum-counts FILE".into());
        }
    }

    let after = db.histogram_row_count()?;
    println!("histogram_counts_after={after}");
    if let Some(row) = db.histogram_sample()? {
        println!(
            "sample_row model_id={} class_id={} phase={} layer={} expert_id={} count={}",
            row.model_id, row.class_id, row.phase, row.layer, row.expert_id, row.count
        );
    } else {
        println!("sample_row=none");
    }
    Ok(())
}
