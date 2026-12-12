"""Estimate what the GCP training machines have cost so far (the credit balance itself is only visible in the
console). Lists the instances of both projects and multiplies running time by a spot price per vCPU-hour taken
from the user's own reading on 2026-12-10: c2d-highcpu-56 spot ~ 1 USD/hour  ->  0.0179 USD per vCPU-hour.
Running time counts from each machine's last start; time before an earlier stop is not included, so treat the
result as a lower bound after preemptions. Disk (100 GB pd-balanced each) adds roughly 0.3 USD/day per machine."""
import json, subprocess, sys, datetime as dt
USD_PER_VCPU_HOUR, JPY_PER_USD = 1.0 / 56, 152.0
tot = 0.0
rate = 0.0
for proj in ("<gcp-project-a>", "<gcp-project-b>"):
    r = subprocess.run(f'gcloud compute instances list --project {proj} --format=json', shell=True, capture_output=True, text=True)
    for i in json.loads(r.stdout or "[]"):
        vcpu = int(i["machineType"].rsplit("-", 1)[-1]); start = i.get("lastStartTimestamp") or i["creationTimestamp"]
        t0 = dt.datetime.fromisoformat(start); now = dt.datetime.now(t0.tzinfo)
        hours = (now - t0).total_seconds() / 3600 if i["status"] == "RUNNING" else 0.0
        cost = hours * vcpu * USD_PER_VCPU_HOUR; tot += cost
        rate += vcpu * USD_PER_VCPU_HOUR if i["status"] == "RUNNING" else 0.0
        print(f'{i["name"]:14s} {proj:14s} {i["zone"].rsplit("/", 1)[-1]:12s} {i["status"]:10s} {vcpu:3d} vCPU  up {hours:5.2f} h  ~{cost:5.2f} USD')
print(f"running machines so far: ~{tot:.2f} USD (~{tot * JPY_PER_USD:,.0f} JPY)")
print(f"current burn rate: ~{rate:.2f} USD/hour (~{rate * JPY_PER_USD:,.0f} JPY/hour)")
