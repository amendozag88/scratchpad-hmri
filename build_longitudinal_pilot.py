#!/usr/bin/env python3
"""Create a separate SQLite pilot from ecg_registry.py (Python 3.9+, no packages).

python build_longitudinal_pilot.py --db ecg_registry.sqlite --out pilot.sqlite
python build_longitudinal_pilot.py --db ecg_registry.sqlite --out smoke.sqlite --patients 100 --repeats 100

Source is opened read-only. Run after ingestion finishes for a consistent snapshot.
Keep output in protected storage: PatientID, OrderID and XML paths are retained.
No XML reads, waveform QC, clinical labels, or precomputed summaries required.

Output tables
  cohort_patients: one row per included person, source-history counts and split.
  ecgs: union of selected ECGs (all original columns plus patient_key and split).
  events: ordered membership of ECGs in each series (joins ecgs via ecg_id).
  pairs: adjacent longitudinal/daily transitions and all qualifying repeat pairs.
  run_info: settings, source counts, eligibility and realized sample sizes (JSON values).
  trajectory: view joining events and ecgs for convenient analysis.
  pair_features: view of pairs with signed B-A deltas. Invalid/non-numeric fields
    become NULL in deltas. Inspect dataset-specific sentinel codes before analysis.

Example queries:
 SELECT * FROM trajectory WHERE series='daily' ORDER BY patient_key,seq;
 SELECT * FROM pair_features WHERE series='repeat' AND split='test';
 SELECT ecg_id,xml_path FROM ecgs ORDER BY ecg_id;

Selection: first ECG per exact normalized timestamp (lowest ecg_id wins).
Full-history eligibility uses distinct instants, calendar days and elapsed days.
'longitudinal' uses all distinct instants up to cap. 'daily' uses earliest per
calendar day up to cap. Both sample equally spaced ordinal positions including
endpoints, independently. For a capped series, gaps may skip source records.
'repeat' retains every distinct instant participating in any qualifying pair
for each sampled repeat patient, including nonadjacent pairs. Read pairs or
pair_features for valid links. Do not infer repeat pairs from event order.
--repeats counts patients, with no per-patient cap. Set --patients 0 for repeats only. Repeat and longitudinal membership may overlap.
Sampling is uniform over eligible patients per arm. Splits are deterministic
by PatientID and seed, approximately 70/15/15, shared across both arms.
Use --exclude-csv for known overlap with external pretraining or held-out data.
Use a new output filename for each run. No existing database is overwritten.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

# ---------------- PatientID exclusions (applies to BOTH cohorts) ----------------
# Strings only. Preserve leading zeros. A repeated digit must occupy the entire ID.
INVALID_REPEATED_DIGITS = {"0", "1", "9"}
MIN_REPEATED_LENGTH = 1  # Raise this if short IDs such as "1" are legitimate.
INVALID_PATIENT_IDS = set([
    # "TEST123",
    # "00001234",
])
# -------------------------------------------------------------------------------

def invalid_id(pid):
    value = pid.strip()
    return (not value or value in INVALID_PATIENT_IDS or
            (len(value) >= MIN_REPEATED_LENGTH and value[0] in INVALID_REPEATED_DIGITS
             and value == value[0] * len(value)))

SCHEMA = """
CREATE TABLE run_info(name TEXT PRIMARY KEY, value_json TEXT NOT NULL);
CREATE TABLE cohort_patients(
 patient_key INTEGER PRIMARY KEY, PatientID TEXT NOT NULL UNIQUE,
 split TEXT NOT NULL, in_longitudinal INTEGER NOT NULL, in_repeat INTEGER NOT NULL,
 n_timed_rows INTEGER, n_instants INTEGER, n_days INTEGER,
 first_at TEXT, last_at TEXT, followup_days REAL, n_repeat_candidates INTEGER);
CREATE TABLE events(
 series TEXT, patient_key INTEGER REFERENCES cohort_patients, seq INTEGER,
 ecg_id INTEGER REFERENCES ecgs, source_rank INTEGER, days_from_start REAL,
 PRIMARY KEY(series,patient_key,seq), UNIQUE(series,ecg_id));
CREATE TABLE pairs(
 series TEXT, patient_key INTEGER REFERENCES cohort_patients, split TEXT,
 seq_a INTEGER, ecg_id_a INTEGER REFERENCES ecgs, ecg_id_b INTEGER REFERENCES ecgs,
 gap_seconds REAL, skipped_instants INTEGER,
 seq_b INTEGER NOT NULL, PRIMARY KEY(series,patient_key,seq_a,seq_b), CHECK(gap_seconds>0));
CREATE INDEX pair_split ON pairs(series,split);
CREATE VIEW trajectory AS
 SELECT s.series,s.seq,s.source_rank,s.days_from_start,e.*
 FROM events s JOIN ecgs e USING(ecg_id);
"""
FEATURES = "VentricularRate AtrialRate PRInterval QRSDuration QTInterval QTCorrected QTcFrederica PAxis RAxis TAxis".split()

def delta_sql(k):
    diff = f"(b.{k}-a.{k})"
    guard = f"typeof(a.{k}) IN ('integer','real') AND typeof(b.{k}) IN ('integer','real')"
    if k.endswith("Axis"):
        guard += f" AND abs(a.{k})<=360 AND abs(b.{k})<=360"
        for _ in range(2):
            diff = f"(CASE WHEN {diff}>180 THEN {diff}-360 WHEN {diff}<-180 THEN {diff}+360 ELSE {diff} END)"
    else:
        guard += f" AND a.{k}>0 AND b.{k}>0"
    return f"CASE WHEN {guard} THEN {diff} END AS delta_{k}"

def split_for(pid, seed):
    h = hashlib.blake2b(f"{seed}|{pid}".encode(),digest_size=8).digest()
    x = int.from_bytes(h,"big") / 2**64
    return "train" if x < .70 else "val" if x < .85 else "test"

def offer(pool, size, seen, item, rng):
    if len(pool) < size:
        pool.append(item)
    elif size:
        j = rng.randrange(seen)
        if j < size:
            pool[j] = item

def thin(rows, cap):
    if len(rows) <= cap:
        return rows
    return [rows[round(i*(len(rows)-1)/(cap-1))] for i in range(cap)]

def repeat_links(rows, args):
    """Yield zero-based pairs in the inclusive time window, in O(n + links)."""
    left = right = 0
    low, high = args.repeat_min*60, args.repeat_max*60
    for j, (_,dt,_) in enumerate(rows):
        while left < j and (dt-rows[left][1]).total_seconds() > high:
            left += 1
        right = max(left,right)
        while right < j and (dt-rows[right][1]).total_seconds() >= low:
            right += 1
        for i in range(left,right):
            yield i,j

def scan(src, args, excluded):
    counts = Counter(dict(source_rows=0, missing_time=0, bad_time=0, tied_rows=0,
                          eligible_longitudinal=0, eligible_repeat_patients=0,
                          eligible_repeat_pairs=0, excluded_patients=0, invalid_id_patients=0, invalid_id_rows=0))
    long_pool, repeat_pool = [], []
    rl, rr = [random.Random(f"{args.seed}/{tag}") for tag in ("long","repeat")]
    rows = src.execute("""SELECT PatientID, acquired_at, ecg_id FROM ecg_studies
                          ORDER BY PatientID,acquired_at,ecg_id""")
    for pid, group in itertools.groupby(rows, key=lambda r:r[0]):
        counts["source_patients"] += 1
        if counts["source_patients"] % 100000 == 0:
            print(f"Scanned {counts['source_patients']:,} patients",flush=True)
        if invalid_id(pid):
            n = sum(1 for _ in group)
            counts["invalid_id_patients"] += 1
            counts["invalid_id_rows"] += n
            counts["source_rows"] += n
            continue
        if pid.strip() in excluded:
            counts["excluded_patients"] += 1
            counts["source_rows"] += sum(1 for _ in group)
            continue
        instants, daily = [], []
        timed = candidates = 0
        for _, stamp, eid in group:
            counts["source_rows"] += 1
            if not stamp:
                counts["missing_time"] += 1
                continue
            try:
                dt = datetime.fromisoformat(stamp)
                if dt.tzinfo is not None:
                    raise ValueError
            except (ValueError,TypeError):
                counts["bad_time"] += 1
                continue
            timed += 1
            row = (eid,dt,len(instants)+1)
            if instants:
                prev = instants[-1]
                gap = (dt-prev[1]).total_seconds()
                if gap == 0:
                    counts["tied_rows"] += 1
                    continue
                if gap < 0:
                    raise ValueError("Nonchronological acquired_at values. Check registry timestamp format.")
            instants.append(row)
            if not daily or dt.date() != daily[-1][1].date():
                daily.append(row)
        if not instants:
            continue
        first,last = instants[0][1],instants[-1][1]
        days = (last-first).total_seconds()/86400
        eligible = len(instants)>=args.min_ecgs and len(daily)>=args.min_days and days>=args.followup_days
        members = set()
        for i,j in repeat_links(instants,args):
            candidates += 1
            members.add(i)
            members.add(j)
        if not eligible and not candidates:
            continue
        summary = (pid,timed,len(instants),len(daily),first.isoformat(" "),last.isoformat(" "),days,candidates)
        if eligible:
            counts["eligible_longitudinal"] += 1
            offer(long_pool,args.patients,counts["eligible_longitudinal"],
                  (summary,thin(instants,args.cap),thin(daily,args.cap)),rl)
        if candidates:
            repeats = [instants[i] for i in sorted(members)]
            counts["eligible_repeat_patients"] += 1
            counts["eligible_repeat_pairs"] += candidates
            offer(repeat_pool,args.repeats,counts["eligible_repeat_patients"],(summary,repeats),rr)
    return counts,long_pool,repeat_pool

def save(src,out,args,counts,long_pool,repeat_pool):
    people = {}
    for summary,full,daily in long_pool:
        people[summary[0]] = (summary,dict(longitudinal=full,daily=daily))
    for summary,repeats in repeat_pool:
        people.setdefault(summary[0],(summary,{}))[1]["repeat"] = repeats
    counts.update(dict(selected_longitudinal=len(long_pool),selected_repeat_patients=len(repeat_pool),
                       selected_repeat_pairs=sum(s[-1] for s,_ in repeat_pool),
                       selected_repeat_ecgs=sum(len(seq) for _,seq in repeat_pool),
                       selected_patients=len(people),overlap=len(long_pool)+len(repeat_pool)-len(people)))
    # Preserve the registry's column affinities. ecg_id remains the join key.
    cols = list(src.execute("PRAGMA table_info(ecg_studies)"))
    names = [r[1] for r in cols]
    defs = [f'"{name}" {typ}' + (" PRIMARY KEY" if name=="ecg_id" else "")
            for _,name,typ,*_ in cols]
    out.execute("PRAGMA foreign_keys=ON")
    out.execute("CREATE TABLE ecgs("+",".join(defs)+",patient_key INTEGER REFERENCES cohort_patients,split TEXT)")
    out.executescript(SCHEMA)
    out.execute("CREATE VIEW pair_features AS SELECT p.*," + ",".join(map(delta_sql,FEATURES)) +
                " FROM pairs p JOIN ecgs a ON a.ecg_id=p.ecg_id_a JOIN ecgs b ON b.ecg_id=p.ecg_id_b")
    lookup = "INSERT INTO ecgs VALUES("+",".join("?" for _ in range(len(names)+2))+")"
    with out:
        for pid,(summary,series) in sorted(people.items()):
            key, = src.execute("SELECT patient_key FROM patients WHERE PatientID=?",(pid,)).fetchone()
            split = split_for(pid,args.seed)
            for kind in series:
                counts[kind+"_"+split+"_patients"] += 1
            out.execute("INSERT INTO cohort_patients VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (key,pid,split,int("longitudinal" in series),int("repeat" in series),*summary[1:]))
            ids = sorted({r[0] for seq in series.values() for r in seq})
            for start in range(0,len(ids),800):
                chunk = ids[start:start+800]
                query = "SELECT * FROM ecg_studies WHERE ecg_id IN ("+",".join("?" for _ in chunk)+")"
                out.executemany(lookup,((*r,key,split) for r in src.execute(query,chunk)))
            for kind,seq in series.items():
                for i,(eid,dt,rank) in enumerate(seq,1):
                    out.execute("INSERT INTO events VALUES(?,?,?,?,?,?)",
                                (kind,key,i,eid,rank,(dt-seq[0][1]).total_seconds()/86400))
                links = (repeat_links(seq,args) if kind=="repeat" else
                         ((j-1,j) for j in range(1,len(seq))))
                for i,j in links:
                    prev,old,idx = seq[i]
                    eid,dt,rank = seq[j]
                    out.execute("INSERT INTO pairs VALUES(?,?,?,?,?,?,?,?,?)",
                                (kind,key,split,i+1,prev,eid,(dt-old).total_seconds(),rank-idx-1,j+1))
        if out.execute("SELECT count(*) FROM pairs WHERE series='repeat'").fetchone()[0] != counts["selected_repeat_pairs"]:
            raise ValueError("Immediate repeat count mismatch")
        out.execute("CREATE INDEX ecg_lookup ON ecgs(patient_key,acquired_at)")
        counts["unique_ecgs"] = out.execute("SELECT count(*) FROM ecgs").fetchone()[0]
        counts["source_max_ecg_id"] = src.execute("SELECT max(ecg_id) FROM ecg_studies").fetchone()[0]
        info = dict(settings=vars(args),counts=dict(counts),created_utc=datetime.now(timezone.utc).isoformat(),
                    version=2,invalid_repeated_digits=sorted(INVALID_REPEATED_DIGITS),
                    min_repeated_length=MIN_REPEATED_LENGTH,exact_exclusion_count=len(INVALID_PATIENT_IDS),
                    split_fractions=[.7,.15,.15])
        out.executemany("INSERT INTO run_info VALUES(?,?)",
                        ((k,json.dumps(v,default=str)) for k,v in info.items()))
        if out.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Invalid foreign keys")
        if out.execute("""SELECT 1 FROM pairs p JOIN ecgs a ON a.ecg_id=p.ecg_id_a
             JOIN ecgs b ON b.ecg_id=p.ecg_id_b WHERE p.patient_key!=a.patient_key
             OR p.patient_key!=b.patient_key OR a.split!=b.split OR a.split!=p.split
             OR a.PatientID!=b.PatientID LIMIT 1""").fetchone():
            raise ValueError("Pair linkage check failed")
        out.execute("SELECT * FROM pair_features LIMIT 1").fetchone()

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--patients",type=int,default=5000,help="Longitudinal patient target (5000)")
    p.add_argument("--repeats",type=int,default=10000,help="Repeat patient target (10000), all qualifying pairs per patient")
    p.add_argument("--min-ecgs",type=int,default=8,help="Distinct timestamps (8)")
    p.add_argument("--min-days",type=int,default=5,help="Distinct calendar dates (5)")
    p.add_argument("--followup-days",type=float,default=365,help="Minimum history span (365 days)")
    p.add_argument("--cap",type=int,default=30,help="Max ECGs per longitudinal or daily series (30)")
    p.add_argument("--repeat-min",type=float,default=5,help="Minimum gap in minutes (5)")
    p.add_argument("--repeat-max",type=float,default=30,help="Maximum gap in minutes (30)")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--exclude-csv",type=Path,help="Optional PatientID column with IDs to omit")
    a = p.parse_args()
    if (min(a.patients,a.repeats)<0 or not a.patients+a.repeats or
        min(a.min_ecgs,a.min_days,a.cap)<2 or a.cap>400 or
        not 0<a.repeat_min<=a.repeat_max or a.followup_days<0 or
        not all(map(math.isfinite,[a.repeat_min,a.repeat_max,a.followup_days]))):
        p.error("Invalid limits. Use positive gaps, series lengths >=2 and cap <=400.")
    if a.out.exists() or a.out.is_symlink():
        p.error("Output exists. Choose another filename.")
    excluded = set()
    if a.exclude_csv:
        with a.exclude_csv.open(encoding="utf-8-sig",newline="") as f:
            reader = csv.DictReader(f)
            if "PatientID" not in (reader.fieldnames or []):
                p.error("Exclusion CSV must have a PatientID column")
            excluded = {r["PatientID"].strip() for r in reader if r["PatientID"]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True,timeout=60)) as src:
        src.execute("BEGIN")
        print("Scanning the patient-time index...",flush=True)
        counts,long_pool,repeat_pool = scan(src,a,excluded)
        print(f"Selected {len(long_pool):,} longitudinal patients and {len(repeat_pool):,} repeat patients.",flush=True)
        if len(long_pool)<a.patients or len(repeat_pool)<a.repeats:
            print("Warning: insufficient eligible patients for one or both targets. Keeping all available in that arm.")
        with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
            path = Path(tmp)/"building.sqlite"
            with closing(sqlite3.connect(path)) as out:
                save(src,out,a,counts,long_pool,repeat_pool)
            # Reserve a new target exclusively before publishing the completed database.
            a.out.touch(exist_ok=False)
            os.replace(path,a.out)
    print(json.dumps(dict(counts),indent=2))
    print("Saved",a.out)

if __name__=="__main__":
    main()
