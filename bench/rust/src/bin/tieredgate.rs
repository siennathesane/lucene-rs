//! `tieredgate <scenarios.txt> <out.txt>` — the lucene-rs twin of
//! `bench/java/TieredGate.java` (#32): replay scripted segment sequences through the
//! tiered merge policy and dump the chosen merges for byte comparison with Lucene's.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    clippy::string_slice,
    clippy::too_many_lines
)]

use lucene_rs::index::merge::{SegStat, TieredMergePolicy};
use std::collections::HashMap;

fn pro_rated(raw: f64, del_count: u32, max_doc: u32) -> u64 {
    let del_ratio = if max_doc == 0 {
        0.0
    } else {
        f64::from(del_count) / f64::from(max_doc)
    };
    (raw * (1.0 - del_ratio)) as u64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let scenarios_path = args
        .next()
        .ok_or("usage: tieredgate <scenarios.txt> <out.txt>")?;
    let out_path = args
        .next()
        .ok_or("usage: tieredgate <scenarios.txt> <out.txt>")?;
    let lines: Vec<String> = std::fs::read_to_string(&scenarios_path)?
        .lines()
        .map(str::to_string)
        .collect();

    let mut out = String::new();
    let mut i = 0;
    while i < lines.len() {
        let Some(name) = lines[i].strip_prefix("N ") else {
            i += 1;
            continue;
        };
        i += 1;
        let c: Vec<&str> = lines[i][2..].split(' ').collect();
        i += 1;
        let parse_num = |v: &str, what: &str| -> Result<u64, String> {
            v.parse::<u64>()
                .map_err(|e| format!("{name}: bad {what} {v:?}: {e}"))
        };
        let policy = TieredMergePolicy {
            max_merge_at_once: u32::try_from(parse_num(c[0], "maxMergeAtOnce")?)
                .map_err(|e| format!("{name}: {e}"))?,
            max_merged_segment_bytes: parse_num(c[1], "maxMergedSegmentBytes")?,
            floor_segment_bytes: parse_num(c[2], "floorSegmentBytes")?,
            segs_per_tier: c[3]
                .parse::<f64>()
                .map_err(|e| format!("{name}: bad segsPerTier: {e}"))?,
            deletes_pct_allowed: c[4]
                .parse::<f64>()
                .map_err(|e| format!("{name}: bad deletesPct: {e}"))?,
            force_merge_deletes_pct_allowed: c[5]
                .parse::<f64>()
                .map_err(|e| format!("{name}: bad forceMergeDeletesPct: {e}"))?,
            target_search_concurrency: u32::try_from(parse_num(c[6], "concurrency")?)
                .map_err(|e| format!("{name}: {e}"))?,
        };
        let mut seg_names: Vec<String> = Vec::new();
        let mut segs: HashMap<String, (u64, u32, u32)> = HashMap::new();
        while i < lines.len() && lines[i].starts_with("S ") {
            let s: Vec<&str> = lines[i][2..].split(' ').collect();
            let parse_u64 = |v: &str| -> Result<u64, String> {
                v.parse::<u64>().map_err(|e| format!("{name}: {v:?}: {e}"))
            };
            let parse_u32 = |v: &str| -> Result<u32, String> {
                u32::try_from(
                    v.parse::<u64>()
                        .map_err(|e| format!("{name}: {v:?}: {e}"))?,
                )
                .map_err(|e| format!("{name}: {v:?}: {e}"))
            };
            segs.insert(
                s[0].to_string(),
                (parse_u64(s[1])?, parse_u32(s[2])?, parse_u32(s[3])?),
            );
            seg_names.push(s[0].to_string());
            i += 1;
        }
        let stats: Vec<SegStat> = seg_names
            .iter()
            .map(|n| {
                let (raw, del, max_doc) = segs[n];
                SegStat {
                    size_bytes: pro_rated(raw as f64, del, max_doc),
                    raw_size_bytes: raw,
                    del_count: del,
                    max_doc,
                    name: format!("_fake_{n}"),
                }
            })
            .collect();
        while i < lines.len() && lines[i].starts_with("R ") {
            let run = &lines[i][2..];
            i += 1;
            let spec: Vec<Vec<usize>> = if run == "NATURAL" {
                policy.find_merges(&stats)
            } else if let Some(target) = run.strip_prefix("FORCED") {
                let t: u64 = target
                    .parse()
                    .map_err(|e| format!("{name}: bad FORCED target {target:?}: {e}"))?;
                policy.find_forced_merges(&stats, usize::try_from(t)?)
            } else {
                return Err(format!("unknown run {run}").into());
            };
            let kind = if run == "NATURAL" {
                "NATURAL".to_string()
            } else {
                format!("FORCED{}", &run["FORCED".len()..])
            };
            let desc = if spec.is_empty() {
                "NONE".to_string()
            } else {
                spec.iter()
                    .map(|m| {
                        m.iter()
                            .map(|&ix| stats[ix].name["_fake_".len()..].to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .collect::<Vec<_>>()
                    .join(";")
            };
            out.push_str(name);
            out.push('\t');
            out.push_str(&kind);
            out.push('\t');
            out.push_str(&desc);
            out.push('\n');
        }
    }
    std::fs::write(out_path, out)?;
    println!("tieredgate OK");
    Ok(())
}
