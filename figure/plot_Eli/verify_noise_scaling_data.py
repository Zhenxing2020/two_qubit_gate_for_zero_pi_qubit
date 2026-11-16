"""Read-only, exact verification of the readable CSV against the master CSV.

Run: python figure/plot_Eli/verify_noise_scaling_data.py
Uses only the Python standard library. No rounding or float tolerance is used.
"""

import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        if not headers or len(headers) != len(set(headers)):
            raise ValueError(f"Missing or duplicate headers: {path}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Empty CSV or malformed rows: {path}")
    return headers, rows


def numeric_key(value, context):
    try:
        result = Decimal(value)
    except (InvalidOperation, TypeError) as exc:
        raise ValueError(f"Invalid number at {context}: {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"Non-finite number at {context}: {value!r}")
    return result


def verify(directory=None):
    directory = Path(directory) if directory is not None else Path(__file__).resolve().parent
    master_headers, master = read_csv(directory / "master_all_results_with_nominal.csv")
    wide_headers, wide = read_csv(directory / "noise_scaling_readable.csv")
    required = {"tg_ns", "time_us", "condition", "amplitude", "detune_ghz",
                "trace_decreasing_error"}
    if not required.issubset(master_headers):
        raise ValueError(f"Missing master columns: {required - set(master_headers)}")

    # Decimal is used only for matching keys, never for rewriting data values.
    by_gate = {}
    for line, row in enumerate(wide, start=2):
        gate = numeric_key(row.get("gate_time_ns"), f"readable line {line}")
        if gate in by_gate:
            raise ValueError(f"Duplicate readable gate time: {gate}")
        by_gate[gate] = row

    seen = set()
    expected_gates = set()
    error_columns = set()
    checked = 0
    for line, row in enumerate(master, start=2):
        gate = numeric_key(row["tg_ns"], f"master line {line}: tg_ns")
        time = numeric_key(row["time_us"], f"master line {line}: time_us")
        if time != time.to_integral_value():
            raise ValueError(f"Non-integer time_us at master line {line}: {time}")
        key = (gate, time, row["condition"])
        if key in seen:
            raise ValueError(f"Duplicate master key: {key}")
        seen.add(key)
        expected_gates.add(gate)
        if gate not in by_gate:
            raise ValueError(f"Missing readable gate time: {gate}")
        target = by_gate[gate]
        error_column = f"error__T1_Tphi_{int(time)}us__{row['condition']}"
        error_columns.add(error_column)
        mappings = [("amplitude", "amplitude"), ("detune_ghz", "detune_ghz"),
                    ("trace_decreasing_error", error_column)]
        for source_column, target_column in mappings:
            original = row[source_column]
            numeric_key(original, f"master line {line}: {source_column}")
            copied = target.get(target_column)
            # Strict string equality also detects changed digits or precision.
            if copied != original:
                raise ValueError(
                    f"Mismatch: master line {line}, tg_ns={gate}, "
                    f"time_us={time}, condition={row['condition']}, "
                    f"column={target_column}: source={original!r}, saved={copied!r}"
                )
            checked += 1

    if set(by_gate) != expected_gates:
        raise ValueError(f"Extra readable gate times: {set(by_gate) - expected_gates}")
    expected_headers = {"gate_time_ns", "amplitude", "detune_ghz"} | error_columns
    if set(wide_headers) != expected_headers:
        raise ValueError(
            f"Column mismatch: missing={expected_headers - set(wide_headers)}, "
            f"extra={set(wide_headers) - expected_headers}"
        )
    # Require a complete rectangle: no source curve point may be missing.
    expected_keys = {(gate, column) for gate in expected_gates for column in error_columns}
    actual_keys = {
        (gate, f"error__T1_Tphi_{int(time)}us__{condition}")
        for gate, time, condition in seen
    }
    if actual_keys != expected_keys:
        raise ValueError(f"Missing source curve points: {expected_keys - actual_keys}")
    print(f"PASS: {len(master)} master rows, {len(wide)} readable rows, "
          f"{len(wide_headers)} columns; {checked} exact comparisons.")
    print("All amplitude, detune_ghz and error values match the original strings exactly.")
    print("No files were modified.")


if __name__ == "__main__":
    verify()
