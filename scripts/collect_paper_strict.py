"""Collect named CRIL results after completion and record the status of the submitted jobs."""
import argparse
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.arr.utils import write_json

LOCAL = Path("runs/paper_completion_20261209")
REMOTE = Path("/home/cril/bailleux/PPO_Learning_to_rank_arr") / LOCAL
RESULTS = {
    "dose": ("dose12/results.json", 18, "rows"),
    "replay": ("dropout/results.json", 3, "rows"),
    "esnli": ("esnli_qid/results.json", 36, "per_seed"),
    "published": ("published/results.json", 30, "cril_seeds"),
}
EXTRAS = ["esnli_qid/table5_by_seed.csv", "published/by_seed.csv",
          *[f"dropout/seed{s}/replay_check.json" for s in (42,123,777)]]
STAGES = ("dose","replay","combine","dose-results","dropout-results","esnli","esnli-results",
          "published","published-results")


def remote_output(command):
    return subprocess.check_output(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12",
                                    "clustercril",shlex.join(command)],text=True,timeout=60)


def collect():
    names = [entry[0] for entry in RESULTS.values()] + EXTRAS + [f"jobs/{s}.id" for s in STAGES]
    query = ("import hashlib,json,sys; from pathlib import Path; base=Path(sys.argv[1]); "
             "print(json.dumps({n:hashlib.sha256((base/n).read_bytes()).hexdigest() "
             "for n in sys.argv[2:] if (base/n).is_file()}))")
    hashes = json.loads(remote_output(["python3","-c",query,str(REMOTE),*names]))
    for name in names:
        if name not in hashes:
            continue
        path = LOCAL/name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]:
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(path.suffix+".part")
        subprocess.run(["rsync","-a","--timeout=45","-e","ssh -o BatchMode=yes -o ConnectTimeout=12",
                        f"clustercril:{REMOTE/name}",str(tmp)],check=True,timeout=70)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != hashes[name]:
            raise OSError(f"Transfer checksum mismatch for {name}")
        os.replace(tmp,path)
    jobs = {stage:(LOCAL/f"jobs/{stage}.id").read_text().strip() for stage in STAGES}
    ids = ",".join(jobs.values())
    query = ["sacct","-X","-n","-P","-j",ids,"--format=JobID,State,ExitCode,Elapsed,NodeList"]
    lines = remote_output(["ssh","-o","BatchMode=yes","nodec000",shlex.join(query)]).splitlines()
    done = {}
    for stage,(name,expected,key) in RESULTS.items():
        if name not in hashes:
            done[stage] = False
            continue
        data=json.loads((LOCAL/name).read_text())
        if data.get("status") != "complete" or len(data[key]) != expected:
            raise ValueError(f"Incomplete scientific result {name}")
        done[stage] = True
    failed = [line for line in lines if line.split("|")[1].split()[0].rstrip("+") in
              {"FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","PREEMPTED","DEADLINE","BOOT_FAIL"}]
    stamp=datetime.now(ZoneInfo("Europe/Paris")).isoformat(timespec="seconds")
    write_json(LOCAL/"etat.json",dict(verified_at=stamp,slurm_jobs=jobs,accounting=lines,complete=done,
                                      terminal_errors=failed,local_file_sha256=hashes,cril_root=str(REMOTE)))
    print(stamp,done,"terminal errors",len(failed),flush=True)
    return all(done.values()) or bool(failed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    with (LOCAL/".collector.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                finished=collect()
            except (subprocess.SubprocessError,OSError) as exc:
                if not args.watch:
                    raise
                print("Transient collection error:",exc,flush=True)
                finished=False
            if finished or not args.watch:
                break
            time.sleep(120)
