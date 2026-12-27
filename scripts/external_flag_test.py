"""External test of the reentrancy-pattern flag on an independent, labelled corpus.

The paper's flag is applied, unchanged, to the reentrancy (SWC-107) entries of the
Consolidated Ground Truth (CGT; di Angelo and Salzer 2023), which contains manually
labelled safe and vulnerable contracts from several independent benchmark sets.
No model is trained: the flag is a fixed rule, so its precision, recall and false-positive
rate on CGT show whether it separates vulnerable from safe contracts outside Messi-Q.

The opcode decoder, the metadata stripping and the flag below are copied verbatim from
Stage 3 of notebook/multi-embedding-fusion-revision-v5.ipynb.

Usage:
    python scripts/external_flag_test.py --cgt <path to a clone of github.com/gsalzer/cgt>
        --messiq <Messi-Q Resource 2 reentrancy folder> --out <output folder>

The Messi-Q folder must contain final_reentrancy_name_fixed.txt,
final_reentrancy_label_fixed.txt, bytecode/ and (optionally) sourcecode/.
Runs in under a minute on a laptop; needs only numpy and pandas.
"""
import argparse
import hashlib
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- notebook code (verbatim)
OPCODE_NAMES = {
    0x00: "STOP",
    0x01: "ADD",
    0x02: "MUL",
    0x03: "SUB",
    0x04: "DIV",
    0x05: "SDIV",
    0x06: "MOD",
    0x07: "SMOD",
    0x08: "ADDMOD",
    0x09: "MULMOD",
    0x0A: "EXP",
    0x0B: "SIGNEXTEND",
    0x10: "LT",
    0x11: "GT",
    0x12: "SLT",
    0x13: "SGT",
    0x14: "EQ",
    0x15: "ISZERO",
    0x16: "AND",
    0x17: "OR",
    0x18: "XOR",
    0x19: "NOT",
    0x1A: "BYTE",
    0x1B: "SHL",
    0x1C: "SHR",
    0x1D: "SAR",
    0x20: "SHA3",
    0x30: "ADDRESS",
    0x31: "BALANCE",
    0x32: "ORIGIN",
    0x33: "CALLER",
    0x34: "CALLVALUE",
    0x35: "CALLDATALOAD",
    0x36: "CALLDATASIZE",
    0x37: "CALLDATACOPY",
    0x38: "CODESIZE",
    0x39: "CODECOPY",
    0x3A: "GASPRICE",
    0x3B: "EXTCODESIZE",
    0x3C: "EXTCODECOPY",
    0x3D: "RETURNDATASIZE",
    0x3E: "RETURNDATACOPY",
    0x3F: "EXTCODEHASH",
    0x40: "BLOCKHASH",
    0x41: "COINBASE",
    0x42: "TIMESTAMP",
    0x43: "NUMBER",
    0x44: "PREVRANDAO",
    0x45: "GASLIMIT",
    0x46: "CHAINID",
    0x47: "SELFBALANCE",
    0x48: "BASEFEE",
    0x49: "BLOBHASH",
    0x4A: "BLOBBASEFEE",
    0x50: "POP",
    0x51: "MLOAD",
    0x52: "MSTORE",
    0x53: "MSTORE8",
    0x54: "SLOAD",
    0x55: "SSTORE",
    0x56: "JUMP",
    0x57: "JUMPI",
    0x58: "PC",
    0x59: "MSIZE",
    0x5A: "GAS",
    0x5B: "JUMPDEST",
    0x5C: "TLOAD",
    0x5D: "TSTORE",
    0x5E: "MCOPY",
    0x5F: "PUSH0",
    0xA0: "LOG0",
    0xA1: "LOG1",
    0xA2: "LOG2",
    0xA3: "LOG3",
    0xA4: "LOG4",
    0xF0: "CREATE",
    0xF1: "CALL",
    0xF2: "CALLCODE",
    0xF3: "RETURN",
    0xF4: "DELEGATECALL",
    0xF5: "CREATE2",
    0xFA: "STATICCALL",
    0xFD: "REVERT",
    0xFE: "INVALID",
    0xFF: "SELFDESTRUCT",
}

for opcode in range(0x60, 0x80):
    OPCODE_NAMES[opcode] = f"PUSH{opcode - 0x5F}"

for opcode in range(0x80, 0x90):
    OPCODE_NAMES[opcode] = f"DUP{opcode - 0x7F}"

for opcode in range(0x90, 0xA0):
    OPCODE_NAMES[opcode] = f"SWAP{opcode - 0x8F}"


@dataclass(frozen=True)
class EVMInstruction:
    address: int
    opcode: int
    name: str
    operand: str = None
    size: int = 1


def normalize_bytecode(raw_bytecode):
    """Clean one Solidity bytecode token without silently truncating it."""
    if raw_bytecode is None:
        return None

    bytecode = str(raw_bytecode).strip()

    if bytecode.startswith(("0x", "0X")):
        bytecode = bytecode[2:]

    bytecode = re.sub(r"\s+", "", bytecode)

    if not bytecode:
        return None

    # Modern Solidity link placeholder: __$<34 hex chars>$__
    bytecode = re.sub(
        r"__\$[0-9a-fA-F]{34}\$__",
        "0" * 40,
        bytecode,
    )

    # Legacy placeholders also occupy exactly 20 bytes / 40 characters.
    bytecode = re.sub(
        r"__.{36}__",
        "0" * 40,
        bytecode,
    )

    if re.search(r"[^0-9a-fA-F]", bytecode):
        return None

    if len(bytecode) % 2 != 0:
        return None

    return bytecode.lower()


def strip_solidity_metadata(bytecode_hex):
    """
    Remove a valid trailing Solidity CBOR metadata section.

    The final two bytes encode the CBOR metadata length.
    """
    if not bytecode_hex or len(bytecode_hex) < 4:
        return bytecode_hex

    try:
        bytecode = bytes.fromhex(bytecode_hex)
    except ValueError:
        return bytecode_hex

    metadata_length = int.from_bytes(bytecode[-2:], byteorder="big")
    metadata_start = len(bytecode) - metadata_length - 2

    if metadata_length <= 0 or metadata_start < 0:
        return bytecode_hex

    if metadata_start >= len(bytecode) - 2:
        return bytecode_hex

    # Solidity's CBOR metadata normally begins with a CBOR map.
    first_metadata_byte = bytecode[metadata_start]

    if 0xA0 <= first_metadata_byte <= 0xBF:
        return bytecode[:metadata_start].hex()

    return bytecode_hex


def read_bytecode(sol_path, strip_metadata=False):
    """
    Read a compiler-output file or a raw hexadecimal bytecode file.

    Runtime bytecode is preferred when both runtime and creation bytecode
    are present. The longest valid candidate is selected when a file
    contains multiple contract outputs.
    """
    if not os.path.exists(sol_path):
        return None

    try:
        with open(sol_path, encoding="utf-8", errors="ignore") as handle:
            content = handle.read()
    except OSError:
        return None

    stripped_content = re.sub(r"\s+", "", content)

    # Support files that contain only a raw bytecode token.
    raw_candidate = normalize_bytecode(stripped_content)

    runtime_candidates = re.findall(
        r"(?im)^\s*Binary\s+of\s+the\s+runtime\s+part\s*:\s*(\S+)",
        content,
    )

    creation_candidates = re.findall(
        r"(?im)^\s*Binary\s*:\s*(\S+)",
        content,
    )

    candidate_groups = [
        runtime_candidates,
        creation_candidates,
        [raw_candidate] if raw_candidate else [],
    ]

    for candidates in candidate_groups:
        valid_candidates = []

        for candidate in candidates:
            cleaned = normalize_bytecode(candidate)

            if cleaned:
                valid_candidates.append(cleaned)

        if valid_candidates:
            bytecode = max(valid_candidates, key=len)

            if strip_metadata:
                bytecode = strip_solidity_metadata(bytecode)

            return bytecode or None

    return None


def disassemble_instructions(bytecode_hex):
    """
    Decode EVM instructions locally.

    PUSH operand bytes are consumed as data and are never interpreted as
    opcodes. A final incomplete PUSH instruction is ignored cleanly.
    """
    cleaned = normalize_bytecode(bytecode_hex)

    if not cleaned:
        return []

    try:
        bytecode = bytes.fromhex(cleaned)
    except ValueError:
        return []

    instructions = []
    program_counter = 0

    while program_counter < len(bytecode):
        opcode = bytecode[program_counter]
        opcode_name = OPCODE_NAMES.get(opcode, f"OP_0x{opcode:02X}")

        if 0x60 <= opcode <= 0x7F:
            operand_length = opcode - 0x5F
            operand_start = program_counter + 1
            operand_end = operand_start + operand_length

            if operand_end > len(bytecode):
                # Truncated bytecode: do not emit an invalid PUSH instruction.
                break

            operand = bytecode[operand_start:operand_end].hex()

            instructions.append(
                EVMInstruction(
                    address=program_counter,
                    opcode=opcode,
                    name=opcode_name,
                    operand=operand,
                    size=1 + operand_length,
                )
            )

            program_counter = operand_end
            continue

        instructions.append(
            EVMInstruction(
                address=program_counter,
                opcode=opcode,
                name=opcode_name,
                operand=None,
                size=1,
            )
        )

        program_counter += 1

    return instructions


def disassemble(bytecode_hex):
    """Compatibility wrapper returning the original `(address, name)` form."""
    return [
        (instruction.address, instruction.name)
        for instruction in disassemble_instructions(bytecode_hex)
    ]


def has_reentrancy_pattern(opcodes):
    """Return 1 for the broad SLOAD -> CALL -> SSTORE opcode ordering."""
    observed_sload = False
    observed_call_after_sload = False

    for _, opcode_name in opcodes:
        if opcode_name == "SLOAD":
            observed_sload = True

        elif (
            opcode_name in ("CALL", "DELEGATECALL")
            and observed_sload
        ):
            observed_call_after_sload = True

        elif opcode_name == "SSTORE" and observed_call_after_sload:
            return 1

    return 0
# ---------------------------------------------------------------- end of notebook code

SEED = 42
N_BOOT = 2000


def strip_any_metadata(bytecode_hex):
    """Remove trailing compiler metadata, also when a dataset has replaced it by zeros
    (CGT does this). Used only to find duplicates, never for the flag."""
    stripped = strip_solidity_metadata(bytecode_hex)
    if stripped != bytecode_hex or not bytecode_hex or len(bytecode_hex) < 4:
        return stripped
    data = bytes.fromhex(bytecode_hex)
    length = int.from_bytes(data[-2:], "big")
    start = len(data) - length - 2
    if 0 < length < len(data) - 2 and start >= 0 and not any(data[start:-2]):
        return data[:start].hex()
    return bytecode_hex


def fingerprints(bytecode_hex):
    """Two duplicate keys: the metadata-free bytes, and the opcode sequence without
    PUSH operands (catches copies that differ only in constants or addresses)."""
    code = strip_any_metadata(bytecode_hex)
    exact = hashlib.sha256(code.encode()).hexdigest()
    ops = " ".join(name for _, name in disassemble(code))
    return exact, hashlib.sha256(ops.encode()).hexdigest()


def has_external_call(bytecode_hex):
    ops = disassemble(strip_solidity_metadata(bytecode_hex))
    return int(any(name in ("CALL", "DELEGATECALL") for _, name in ops))


def flag_of(bytecode_hex):
    """The paper's flag: metadata-stripped creation bytecode, decoded, SLOAD -> CALL -> SSTORE."""
    code = strip_solidity_metadata(bytecode_hex)
    ops = disassemble(code)
    return has_reentrancy_pattern(ops) if ops else np.nan


PRAGMA = re.compile(r"pragma\s+solidity\s*([^;]+);", re.I)
VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def solc_minor(source_text):
    """Lowest version named in the first `pragma solidity` line, as '0.4', '0.5', ..."""
    if not source_text:
        return "unknown"
    match = PRAGMA.search(source_text)
    if not match:
        return "unknown"
    versions = VERSION.findall(match.group(1))
    if not versions:
        return "unknown"
    major, minor, _ = min((int(a), int(b), int(c)) for a, b, c in versions)
    return f"{major}.{minor}"


def metadata_kind(bytecode_hex):
    """Which compiler-metadata format the bytecode carries (a coarse compiler-era marker).
    bzzr0: Solidity 0.4.7 to the 0.5 series; bzzr1: late 0.5 series; ipfs: 0.6 and later;
    zeroed: the dataset replaced it by zeros; none: no metadata (compilers before 0.4.7)."""
    h = (bytecode_hex or "").lower()
    if "a165627a7a72305820" in h:
        return "bzzr0"
    if "65627a7a72315820" in h:
        return "bzzr1"
    if "6970667358" in h:
        return "ipfs"
    if h and strip_any_metadata(h) != strip_solidity_metadata(h):
        return "zeroed"
    return "none"


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def mcc(y, f):
    tp = int(((y == 1) & (f == 1)).sum()); tn = int(((y == 0) & (f == 0)).sum())
    fp = int(((y == 0) & (f == 1)).sum()); fn = int(((y == 1) & (f == 0)).sum())
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0


def evaluate(name, y, f, note=""):
    y = np.asarray(y, dtype=int); f = np.asarray(f, dtype=int)
    tp = int(((y == 1) & (f == 1)).sum()); tn = int(((y == 0) & (f == 0)).sum())
    fp = int(((y == 0) & (f == 1)).sum()); fn = int(((y == 1) & (f == 0)).sum())
    rec = wilson(tp, tp + fn); fpr = wilson(fp, fp + tn); prec = wilson(tp, tp + fp)
    row = {"set": name, "n": len(y), "n_vulnerable": tp + fn, "n_safe": tn + fp,
           "TP": tp, "FN": fn, "FP": fp, "TN": tn,
           "flag_rate": (tp + fp) / len(y) if len(y) else np.nan,
           "recall": rec[0], "recall_lo": rec[1], "recall_hi": rec[2],
           "fpr": fpr[0], "fpr_lo": fpr[1], "fpr_hi": fpr[2],
           "precision": prec[0], "precision_lo": prec[1], "precision_hi": prec[2],
           "f1_vulnerable": (2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) else np.nan,
           "balanced_accuracy": np.nan, "mcc": np.nan, "mcc_lo": np.nan, "mcc_hi": np.nan,
           "note": note}
    if tp + fn > 0 and tn + fp > 0:
        row["balanced_accuracy"] = 0.5 * (rec[0] + 1 - fpr[0])
        row["mcc"] = mcc(y, f)
        rng = np.random.default_rng(SEED)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        boots = []
        for _ in range(N_BOOT):  # stratified bootstrap over contracts
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            boots.append(mcc(y[idx], f[idx]))
        row["mcc_lo"], row["mcc_hi"] = np.percentile(boots, [2.5, 97.5])
    return row


def load_messiq(folder):
    names = [l.strip().split(".")[0] for l in open(os.path.join(folder, "final_reentrancy_name_fixed.txt")) if l.strip()]
    labels = [int(l.strip()) for l in open(os.path.join(folder, "final_reentrancy_label_fixed.txt")) if l.strip()]
    rows = []
    for cid, lab in zip(names, labels):
        code = read_bytecode(os.path.join(folder, "bytecode", f"{cid}.sol"))  # creation bytecode, unstripped
        src_path = os.path.join(folder, "sourcecode", f"{cid}.sol")
        src = open(src_path, encoding="utf-8", errors="ignore").read() if os.path.exists(src_path) else ""
        exact, opseq = fingerprints(code)
        rows.append({"contract": cid, "label": lab, "flag": flag_of(code), "solc": solc_minor(src),
                     "metadata": metadata_kind(code), "bytes": len(code) // 2, "has_call": has_external_call(code),
                     "fp_exact": exact, "fp_opseq": opseq})
    return pd.DataFrame(rows)


def load_cgt(folder):
    table = pd.read_csv(os.path.join(folder, "consolidated.csv"), sep=";", dtype=str)
    table = table[table["swc"] == "107"].copy()
    table["y"] = (table["property_holds"] == "t").astype(int)
    print(f"CGT SWC-107 assessments: {len(table)}; without bytecode: {table['fp_bytecode'].isna().sum()}")
    table = table.dropna(subset=["fp_bytecode"])
    contracts = []
    for fp, group in table.groupby("fp_bytecode"):
        code = normalize_bytecode(open(os.path.join(folder, "bytecode", f"{fp}.hex")).read())
        runtime_fp = group["fp_runtime"].dropna()
        runtime = None
        if len(runtime_fp):
            path = os.path.join(folder, "runtime", f"{runtime_fp.iloc[0]}.rt.hex")
            if os.path.exists(path):
                runtime = normalize_bytecode(open(path).read())
        src = ""
        for sol in group["fp_sol"].dropna().unique():
            path = os.path.join(folder, "source", f"{sol}.sol")
            if os.path.exists(path):
                src = open(path, encoding="utf-8", errors="ignore").read()
                break
        exact, opseq = fingerprints(code) if code else (None, None)
        per_source = {ds: int(g["y"].max()) if g["y"].nunique() == 1 else -1 for ds, g in group.groupby("dataset")}
        labels = set(group["y"])
        contracts.append({
            "fp_bytecode": fp, "sources": ";".join(sorted(per_source)),
            **{f"label_{ds}": lab for ds, lab in per_source.items()},
            "label": int(labels.pop()) if len(labels) == 1 else -1,  # -1 = sources disagree
            "flag": flag_of(code) if code else np.nan,
            "flag_runtime": flag_of(runtime) if runtime else np.nan,
            "solc": solc_minor(src), "metadata": metadata_kind(code), "bytes": len(code) // 2 if code else np.nan,
            "has_call": has_external_call(code) if code else np.nan,
            "fp_exact": exact, "fp_opseq": opseq})
    return pd.DataFrame(contracts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cgt", required=True)
    ap.add_argument("--messiq", required=True)
    ap.add_argument("--dedup", default=None, help="data/dedup_subset.csv of the replication package")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    mq = load_messiq(args.messiq)
    cgt = load_cgt(args.cgt)
    cgt["in_messiq"] = cgt["fp_exact"].isin(set(mq["fp_exact"])) | cgt["fp_opseq"].isin(set(mq["fp_opseq"]))
    cgt.to_csv(os.path.join(args.out, "external_flag_contracts.csv"), index=False)
    mq.drop(columns=["fp_exact", "fp_opseq"]).to_csv(os.path.join(args.out, "messiq_flag_contracts.csv"), index=False)
    print(f"Messi-Q contracts: {len(mq)}; flag could not be computed: {mq['flag'].isna().sum()}")
    print(f"CGT distinct reentrancy contracts with bytecode: {len(cgt)}; overlapping Messi-Q: {int(cgt['in_messiq'].sum())}; "
          f"flag not computable: {int(cgt['flag'].isna().sum())}; sources disagree: {int((cgt['label'] == -1).sum())}")

    rows = [evaluate("Messi-Q (273)", mq["label"], mq["flag"].fillna(0))]
    if args.dedup and os.path.exists(args.dedup):
        keep = set(pd.read_csv(args.dedup)["contract"].astype(str))
        sub = mq[mq["contract"].isin(keep)]
        rows.append(evaluate(f"Messi-Q deduplicated ({len(sub)})", sub["label"], sub["flag"].fillna(0)))

    ext = cgt[~cgt["in_messiq"] & cgt["flag"].notna()]
    agreed = ext[ext["label"] >= 0]
    rows.append(evaluate("CGT pooled, sources agree", agreed["label"], agreed["flag"],
                         "distinct creation bytecodes, no overlap with Messi-Q"))
    for source in sorted(c[6:] for c in cgt.columns if c.startswith("label_")):
        part = ext[ext[f"label_{source}"].isin([0, 1])] if f"label_{source}" in ext else ext.iloc[0:0]
        if len(part) == 0:
            continue
        note = "own labels of this source" + ("" if part[f"label_{source}"].nunique() == 2 else "; one class only")
        rows.append(evaluate(f"CGT source: {source}", part[f"label_{source}"], part["flag"], note))
    conflict = ext[ext["label"] == -1]
    for source in ("eThor", "Zeus"):
        resolved = pd.concat([agreed, conflict.assign(label=conflict[f"label_{source}"])])
        resolved = resolved[resolved["label"].isin([0, 1])]
        rows.append(evaluate(f"CGT pooled, disagreements labelled as {source}", resolved["label"], resolved["flag"],
                             "sensitivity analysis"))
    # duplicates by opcode sequence: keep one contract per sequence, drop sequences with conflicting labels
    conflicting = agreed.groupby("fp_opseq")["label"].nunique()
    conflicting = set(conflicting[conflicting > 1].index)
    one_per_seq = agreed[~agreed["fp_opseq"].isin(conflicting)].drop_duplicates("fp_opseq")
    print(f"CGT agreed: {len(agreed)} contracts, {agreed['fp_opseq'].nunique()} distinct opcode sequences, "
          f"{len(conflicting)} sequence group(s) with conflicting labels")
    rows.append(evaluate("CGT pooled, one contract per opcode sequence", one_per_seq["label"], one_per_seq["flag"],
                         "sensitivity analysis: near-duplicates removed"))
    n_sources = agreed["sources"].str.count(";") + 1
    single, multi = agreed[n_sources == 1], agreed[n_sources >= 2]
    rows.append(evaluate("CGT pooled, single-source labels", single["label"], single["flag"],
                         "sensitivity analysis: label from one benchmark only"))
    rows.append(evaluate("CGT pooled, labels from two or more sources", multi["label"], multi["flag"],
                         "sensitivity analysis: label confirmed by two or more benchmarks"))
    with_rt = agreed[agreed["flag_runtime"].notna()]
    rows.append(evaluate("CGT pooled, flag on runtime bytecode", with_rt["label"], with_rt["flag_runtime"],
                         "sensitivity analysis"))
    for version, part in agreed.groupby("solc"):
        rows.append(evaluate(f"CGT pooled, solc {version}", part["label"], part["flag"], "by compiler version"))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(args.out, "external_flag_metrics.csv"), index=False)
    both = pd.concat([mq.assign(corpus="Messi-Q"), agreed.assign(corpus="CGT pooled")])
    vt = both.groupby(["corpus", "solc", "metadata", "label"]).size().unstack(fill_value=0)
    vt.to_csv(os.path.join(args.out, "compiler_versions.csv"))
    # why the flag behaves differently: contract size, and how often the flag fires on safe contracts by size
    bins = [0, 2000, 5000, 10000, np.inf]
    both["size_bin"] = pd.cut(both["bytes"], bins, labels=["<=2 kB", "2-5 kB", "5-10 kB", ">10 kB"])
    size = both.groupby(["corpus", "size_bin", "label"], observed=False)["flag"].agg(["size", "mean"]).reset_index()
    size.columns = ["corpus", "size_bin", "label", "n", "flag_rate"]
    size.to_csv(os.path.join(args.out, "flag_rate_by_size.csv"), index=False)
    print(both.groupby(["corpus", "label"])["bytes"].median().rename("median_bytes"))
    call = both.groupby(["corpus", "label"]).apply(
        lambda g: pd.Series({"n": len(g), "share_with_call": g["has_call"].mean(),
                             "n_with_call": int(g["has_call"].sum()),
                             "flag_rate_given_call": g.loc[g["has_call"] == 1, "flag"].mean()}), include_groups=False)
    call.to_csv(os.path.join(args.out, "flag_rate_with_call.csv"))
    print(call.round(3))
    print(size.round(3).to_string(index=False))
    pd.set_option("display.width", 200)
    cols = ["set", "n_vulnerable", "n_safe", "TP", "FP", "recall", "fpr", "precision", "balanced_accuracy", "mcc", "mcc_lo", "mcc_hi"]
    print(metrics[cols].round(3).to_string(index=False))
    print(vt)


if __name__ == "__main__":
    main()
