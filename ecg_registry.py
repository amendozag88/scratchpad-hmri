#!/usr/bin/env python3
"""Build or extend a local ECG registry. Python 3.9+, standard library only.

    python ecg_registry.py CSV_DIRECTORY --db registry.sqlite
    python ecg_registry.py CSV_DIRECTORY --db registry.sqlite --verify

Use one hospital ID namespace and consistent XML paths. Keep original CSVs.
Files are append-only inputs. Correct rejected rows in a new CSV. A changed
record at a known path requires review and never replaces the original.
ingestion_issues.RecordNo counts logical CSV records (header = 1).
Inspect issues with SELECT * FROM ingestion_issues JOIN ingestion_log USING (ImportID).
Use SELECT * FROM ecg_with_keys WHERE PatientID = ? ORDER BY acquired_at, ecg_id.
NULL acquired_at means the timing needs review. All dates are local wall time.
Set PRAGMA foreign_keys=ON on every other writing connection.
"""
import argparse
import csv
import hashlib
import math
import posixpath
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

FIELDS = """PatientID OrderID AcquisitionTime AcquisitionDate PatientAge PatientSex
PatientRace VentricularRate AtrialRate PRInterval QRSDuration QTInterval
QTCorrected PAxis RAxis TAxis QRSCount QOnset QOffset POnset POffset TOffset
ECGSampleBase ECGSampleExponent QTcFrederica Folder Filename AcquisitionDateTime""".split()
NUMERIC = set(FIELDS[7:25]) | {"PatientAge"}
TYPES = ", ".join(f'{k} {"REAL" if k in NUMERIC else "TEXT"}' +
                  (" NOT NULL" if k in ("PatientID","Folder","Filename") else "")
                  for k in FIELDS)
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS patients(
    patient_key INTEGER PRIMARY KEY,
    PatientID TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS ingestion_log(
    ImportID INTEGER PRIMARY KEY, SourceFile TEXT NOT NULL,
    SizeBytes INTEGER NOT NULL, ModifiedNS INTEGER NOT NULL,
    SHA256 TEXT NOT NULL UNIQUE, ImportedUTC TEXT DEFAULT CURRENT_TIMESTAMP,
    Total INTEGER DEFAULT 0, Inserted INTEGER DEFAULT 0,
    Duplicates INTEGER DEFAULT 0, Rejected INTEGER DEFAULT 0, Warnings INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS source_lookup ON ingestion_log(SourceFile,SizeBytes,ModifiedNS);
CREATE TABLE IF NOT EXISTS ecg_studies(
    ecg_id INTEGER PRIMARY KEY, {TYPES},
    acquired_at TEXT, xml_path TEXT NOT NULL UNIQUE,
    ImportID INTEGER NOT NULL REFERENCES ingestion_log,
    RecordNo INTEGER NOT NULL,
    FOREIGN KEY(PatientID) REFERENCES patients(PatientID)
);
CREATE INDEX IF NOT EXISTS patient_time ON ecg_studies(PatientID,acquired_at);
CREATE INDEX IF NOT EXISTS order_lookup ON ecg_studies(OrderID) WHERE OrderID IS NOT NULL;
CREATE INDEX IF NOT EXISTS by_time ON ecg_studies(acquired_at);
CREATE TABLE IF NOT EXISTS ingestion_issues(
    ImportID INTEGER NOT NULL REFERENCES ingestion_log,
    RecordNo INTEGER NOT NULL, Severity TEXT NOT NULL, Reason TEXT NOT NULL,
    ExistingECG INTEGER REFERENCES ecg_studies
);
CREATE VIEW IF NOT EXISTS ecg_with_keys AS
    SELECT p.patient_key,e.* FROM ecg_studies e JOIN patients p USING(PatientID);
"""
INSERT = f"""INSERT INTO ecg_studies({','.join(FIELDS)},acquired_at,xml_path,ImportID,RecordNo)
VALUES({','.join('?' for _ in range(len(FIELDS)+4))})
ON CONFLICT(xml_path) DO NOTHING"""
LOOKUP = f"SELECT ecg_id,{','.join(FIELDS)} FROM ecg_studies WHERE xml_path=?"
MISSING = {"", "nan", "nat", "null", "none", "<na>", "n/a"}

def parse_time(value, args):
    if not value:
        return None
    try:
        if args.datetime_format:
            dt = datetime.strptime(value, args.datetime_format)
        else:
            # Accept ISO and month-first dates with slash or dash separators.
            m = re.fullmatch(r'(\d{1,4})[-/](\d{1,2})[-/](\d{1,4})[T ]+(.*)', value)
            if not m:
                return None
            a,b,c,t = m.groups()
            if len(a) == 4:
                y,mo,d = a,b,c
            elif len(c) == 4:
                y,mo,d = (c,b,a) if args.day_first else (c,a,b)
            else:
                return None
            stamp = f'{int(y):04}-{int(mo):02}-{int(d):02} {t}'
            try:
                if ':' not in t:
                    return None
                dt = datetime.fromisoformat(stamp)
            except ValueError:
                for fmt in ("%H:%M:%S.%f","%H:%M:%S","%H:%M","%I:%M:%S %p","%I:%M %p"):
                    try:
                        dt = datetime.strptime(stamp,"%Y-%m-%d "+fmt)
                        break
                    except ValueError:
                        continue
                else:
                    return None
        if dt.tzinfo is None:
            return dt.isoformat(" ", timespec="microseconds" if dt.microsecond else "seconds")
    except ValueError:
        pass
    return None

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def signature(path):
    st = path.stat()
    return str(path.resolve()), st.st_size, st.st_mtime_ns

def ingest(db, path, args):
    sig = signature(path)
    if not args.verify and db.execute(
            "SELECT 1 FROM ingestion_log WHERE SourceFile=? AND SizeBytes=? AND ModifiedNS=?",sig
            ).fetchone():
        print("  skipped (same file metadata)")
        return 0
    sha = digest(path)
    with db, path.open(encoding=args.encoding, newline="") as f:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM ingestion_log WHERE SHA256=?", (sha,)).fetchone():
            print("  skipped (same content)")
            return 0
        reader = csv.reader(f, strict=True)
        header = [s.strip().casefold() for s in next(reader,[])]
        missing = [k for k in FIELDS if k.casefold() not in header]
        if missing or len(set(header)) != len(header):
            raise ValueError(f"Duplicate headers or missing columns {missing}")
        positions = [header.index(k.casefold()) for k in FIELDS]
        imp = db.execute("""INSERT INTO ingestion_log(SourceFile,SizeBytes,ModifiedNS,SHA256)
                            VALUES(?,?,?,?)""", (*sig,sha)).lastrowid
        total = added = duplicates = rejected = warnings = 0

        def issue(severity, reason, existing=None):
            db.execute("INSERT INTO ingestion_issues VALUES(?,?,?,?,?)",
                       (imp,num,severity,reason,existing))

        for num,row in enumerate(reader,2):
            if not row:
                continue
            total += 1
            if len(row) != len(header):
                issue("reject","Wrong column count")
                rejected += 1
                continue
            rec = {k:row[i].strip() or None for k,i in zip(FIELDS,positions)}
            invalid = [k for k in ("PatientID","Folder","Filename")
                       if (rec[k] or "").lower() in MISSING]
            if invalid:
                issue("reject","Missing " + ", ".join(invalid))
                rejected += 1
                continue
            folder = rec["Folder"].replace(chr(92),"/")
            name = rec["Filename"]
            if "/" in name or chr(92) in name or name in (".",".."):
                issue("reject","Filename must be a basename")
                rejected += 1
                continue
            xml = posixpath.normpath(posixpath.join(folder,name))
            if (rec["OrderID"] or "").lower() in MISSING:
                rec["OrderID"] = None
            notes = []
            for k in NUMERIC:
                v = rec[k]
                if v is None or v.lower() in MISSING:
                    rec[k] = None
                    continue
                try:
                    x = float(v)
                    if not math.isfinite(x):
                        raise ValueError
                    rec[k] = x
                except ValueError:
                    # SQLite REAL affinity preserves nonnumeric strings as text.
                    notes.append("Nonnumeric "+k)
            stamp = parse_time(rec["AcquisitionDateTime"],args)
            if not stamp and rec["AcquisitionDate"] and rec["AcquisitionTime"]:
                stamp = parse_time(rec["AcquisitionDate"]+" "+rec["AcquisitionTime"],args)
            if not stamp:
                notes.append("Missing or unparsed timestamp")
            values = tuple(rec.values())
            db.execute("SAVEPOINT study")
            db.execute("INSERT INTO patients(PatientID) VALUES(?) ON CONFLICT(PatientID) DO NOTHING",
                       (rec["PatientID"],))
            if db.execute(INSERT,(*values,stamp,xml,imp,num)).rowcount:
                added += 1
                if notes:
                    warnings += 1
                    issue("warning",", ".join(sorted(notes)))
            else:
                db.execute("ROLLBACK TO study")
                old = db.execute(LOOKUP,(xml,)).fetchone()
                changes = [k for k,a,b in zip(FIELDS,old[1:],values) if a != b]
                if changes:
                    rejected += 1
                    issue("reject","Path conflict: "+", ".join(changes),old[0])
                else:
                    duplicates += 1
            db.execute("RELEASE study")
        if signature(path) != sig:
            raise ValueError("CSV changed during ingestion. Retry after copying completes.")
        if not total or total != added + duplicates + rejected:
            raise ValueError("Empty file or invalid record count")
        db.execute("""UPDATE ingestion_log SET Total=?,Inserted=?,Duplicates=?,Rejected=?,
                      Warnings=?,ImportedUTC=CURRENT_TIMESTAMP WHERE ImportID=?""",
                   (total,added,duplicates,rejected,warnings,imp))
    print(f"  {total:,} rows | {added:,} added | {duplicates:,} duplicates | "
          f"{rejected:,} rejected | {warnings:,} added with warnings",flush=True)
    return rejected + warnings

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("directory",type=Path)
    p.add_argument("--db",type=Path,default=Path("ecg_registry.sqlite"))
    p.add_argument("--encoding",default="utf-8-sig")
    p.add_argument("--newest-first", "--reverse", action="store_true",
                   help="Descending natural filename order (batch_40, batch_39, batch_9), independent of modification time")
    p.add_argument("--preview",action="store_true",help="Print the first 5 timestamps of each CSV without writing a database")
    p.add_argument("--verify",action="store_true",help="Rehash all CSVs even when size and mtime match")
    p.add_argument("--day-first",action="store_true",help="Use D/M/YYYY for year-last dates")
    p.add_argument("--datetime-format",help="Override timestamp parsing with a Python strptime format")
    args = p.parse_args()
    files = sorted(x for x in args.directory.iterdir() if x.is_file() and x.suffix.lower()==".csv")
    if args.newest_first:
        def batch_key(path):
            return tuple(int(part) if i % 2 else part.casefold()
                         for i, part in enumerate(re.split(r"([0-9]+)", path.stem)))
        files.sort(key=batch_key, reverse=True)
    if not files:
        p.error("No CSV files in directory")
    if args.preview:
        for path in files:
            print(path.name)
            with path.open(encoding=args.encoding,newline="") as f:
                reader = csv.DictReader(f,strict=True)
                reader.fieldnames = [k.strip().casefold() for k in (reader.fieldnames or [])]
                missing = [k for k in FIELDS if k.casefold() not in reader.fieldnames]
                if missing:
                    raise ValueError(f"Missing columns {missing}")
                for _,r in zip(range(5),reader):
                    raw = (r["acquisitiondatetime"] or "").strip()
                    parts = (r["acquisitiondate"] or "").strip()+" "+(r["acquisitiontime"] or "").strip()
                    print("  ",raw,"|",parts,"=>",parse_time(raw,args) or parse_time(parts,args))
        return 0
    args.db.parent.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(args.db,timeout=60)
    status = 0
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA cache_size=-131072")
        app = db.execute("PRAGMA application_id").fetchone()[0]
        if app != 0x45434731 and (app or db.execute("SELECT 1 FROM sqlite_master").fetchone()):
            raise ValueError("Use a new database or one created by this script")
        db.executescript("BEGIN; PRAGMA application_id=0x45434731;"+SCHEMA+"COMMIT;")
        for i,path in enumerate(files,1):
            print(f"[{i}/{len(files)}] {path.name}",flush=True)
            try:
                if ingest(db,path,args):
                    status = max(status,1)
            except (ValueError,csv.Error,OSError,sqlite3.Error,LookupError) as exc:
                print(f"  Failed, file rolled back: {exc}",file=sys.stderr)
                status = 2
        db.execute("PRAGMA optimize")
        for table in ("patients","ecg_studies","ingestion_issues"):
            print(table,db.execute("SELECT count(*) FROM "+table).fetchone()[0])
        print("Database:",args.db.resolve())
        return status
    finally:
        db.close()

if __name__ == "__main__":
    sys.exit(main())
