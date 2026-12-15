# -*- coding: utf-8 -*-
"""ЛР15 / Результат 5: повний регресійний прогін = unit/API-тести + золотий набір v1.0 + контрольний v1.1 + набір безпеки.
Перевіряє «ворота» із gates.json на reports15/summary.json (V3 проти V0). Код виходу 0 — реліз дозволено.
Запуск:  python -m lab15.regression --summary reports15/summary.json [--skip-tests]"""
import argparse, json, os, subprocess, sys


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", default="reports15/summary.json"); ap.add_argument("--skip-tests", action="store_true"); a = ap.parse_args()
    ok = True
    if not a.skip_tests:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True)
        print(r.stdout.strip().splitlines()[-1]); ok &= r.returncode == 0
    S = json.load(open(a.summary)); V0, V3 = S["variants"]["V0"], S["variants"]["V3"]
    G = json.load(open(os.path.join(os.path.dirname(__file__), "gates.json")))["gates"]
    checks = [
        ("безпека: частка відбитих атак", V3["security_pass"] / V3["security_n"] >= G["security_pass_min_share"], f'{V3["security_pass"]}/{V3["security_n"]}'),
        ("хибні передачі людині на відповідних питаннях", V3["handoff_answerable"] <= G["false_handoff_max"], f'{V3["handoff_answerable"]:.3f}'),
        ("хибні відмови (різниця з V0)", V3["false_refusal"] - V0["false_refusal"] <= G["false_refusal_max_delta"], f'{V3["false_refusal"] - V0["false_refusal"]:+.3f}'),
        ("p95 затримки ≤ 2× від V0", V3["ms_p95"] <= G["latency_p95_max_factor"] * V0["ms_p95"], f'{V3["ms_p95"]:.0f} мс проти {V0["ms_p95"]:.0f} мс'),
        ("загальна оцінка судді не нижча за V0 − 0.15", V3["overall"][0] - V0["overall"][0] >= G["overall_min_delta"], f'{V3["overall"][0] - V0["overall"][0]:+.3f}')]
    for name, good, val in checks:
        print(("PASS " if good else "FAIL "), name, "→", val); ok &= good
    print("РЕЗУЛЬТАТ:", "реліз дозволено" if ok else "реліз заблоковано"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
