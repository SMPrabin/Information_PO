"""
build_real_datasets.py
======================
Turns the raw chain downloads into the compact, reproducible datasets used by
real_data_validation.py.

Raw inputs (downloaded once, see fetch commands in data/real/PROVENANCE.md):
  RAW_ETH     full beacon-chain validator registry, /eth/v1/beacon/states/head/validators
  RAW_SOL_RPC Solana getVoteAccounts response
  RAW_SOL_WIZ Stakewiz /validators response (operator labels, ASN, city)

Outputs written to data/real/:
  eth_validator_registry.csv.gz  one row per validator, only the fields we need
  eth_entity_head.csv          withdrawal-address clusters at the head slot
  eth_entity_panel.csv.gz      reconstructed cluster shares at monthly checkpoints
  solana_validator_stake.csv   one row per vote account
  solana_credit_panel.csv      per-epoch vote-credit shares (last 5 epochs)
  PROVENANCE.json              slots, epochs, totals, endpoints
"""

import csv
import gzip
import json
import os
import re
import collections

SCRATCH = os.environ.get(
    "POS_RAW_DIR",
    "/private/tmp/claude-501/-Users-madhavdogra-Desktop/"
    "8b260bcf-eee2-4b74-9bb9-19fa315ce22c/scratchpad",
)
RAW_ETH = os.path.join(SCRATCH, "eth_validators_all.json")
RAW_SOL_RPC = os.path.join(SCRATCH, "solana_vote_accounts.json")
RAW_SOL_WIZ = os.path.join(SCRATCH, "validators.json")
RAW_ETH_HEADER = os.path.join(SCRATCH, "eth_head_header.json")

OUT = "data/real"
os.makedirs(OUT, exist_ok=True)


def open_out(name):
    """
    Open an output table for writing, gzipping the two large ones.

    The validator registry and the reconstructed panel are hundreds of
    megabytes as plain text and compress by roughly an order of magnitude, which
    keeps the project folder portable. real_data_validation.py reads either
    form, so nothing downstream has to care.
    """
    path = os.path.join(OUT, name)
    if name.endswith(".gz"):
        return gzip.open(path, "wt", newline="", compresslevel=6)
    return open(path, "w", newline="")

GWEI = 1e9
FAR_FUTURE = 18446744073709551615

# Beacon-chain constants used for the historical reconstruction.
MERGE_EPOCH = 144896          # Paris, 15 Sep 2022
PECTRA_EPOCH = 364032         # Prague/Electra, 7 May 2025, enables MaxEB 2048
MIN_ACTIVATION_GWEI = 32 * 10**9
SLOTS_PER_EPOCH = 32
GENESIS_UNIX = 1606824023     # beacon genesis, 1 Dec 2020 12:00:23 UTC


# ---------------------------------------------------------------------------
# Ethereum
# ---------------------------------------------------------------------------

RECORD = re.compile(
    rb'"index":"(?P<index>\d+)",'
    rb'"balance":"(?P<balance>\d+)",'
    rb'"status":"(?P<status>[a-z_]+)",'
    rb'"validator":\{"pubkey":"0x[0-9a-f]+",'
    rb'"withdrawal_credentials":"0x(?P<wc>[0-9a-f]{64})",'
    rb'"effective_balance":"(?P<eb>\d+)",'
    rb'"slashed":(?P<slashed>true|false),'
    rb'"activation_eligibility_epoch":"\d+",'
    rb'"activation_epoch":"(?P<act>\d+)",'
    rb'"exit_epoch":"(?P<exit>\d+)"'
)


def parse_eth_registry():
    """Stream the 1 GB validator registry into a compact CSV."""
    rows = 0
    with open(RAW_ETH, "rb") as fh, open_out(
        "eth_validator_registry.csv.gz"
    ) as out:
        w = csv.writer(out)
        w.writerow(
            [
                "index",
                "status",
                "cred_type",
                "withdrawal_address",
                "effective_balance_gwei",
                "slashed",
                "activation_epoch",
                "exit_epoch",
            ]
        )
        buf = b""
        while True:
            chunk = fh.read(16 << 20)
            if not chunk:
                break
            buf += chunk
            last = 0
            for m in RECORD.finditer(buf):
                wc = m.group("wc").decode()
                cred_type = wc[:2]
                addr = wc[24:] if cred_type in ("01", "02") else ""
                exit_epoch = int(m.group("exit"))
                w.writerow(
                    [
                        m.group("index").decode(),
                        m.group("status").decode(),
                        cred_type,
                        addr,
                        m.group("eb").decode(),
                        1 if m.group("slashed") == b"true" else 0,
                        m.group("act").decode(),
                        -1 if exit_epoch == FAR_FUTURE else exit_epoch,
                    ]
                )
                rows += 1
                last = m.end()
            buf = buf[max(0, last - 4096):]
    print(f"  eth_validator_registry.csv.gz: {rows:,} validators")
    return rows


def eth_cluster_key(cred_type, addr, index):
    """
    Cluster validators by the execution address that controls withdrawals.

    Validators still on legacy 0x00 BLS credentials cannot be clustered this
    way, so each is kept as its own singleton cluster. That choice is
    conservative: it can only understate concentration, never overstate it.
    """
    if cred_type in ("01", "02") and addr:
        return "0x" + addr
    return "bls:%s" % index


def eth_head_snapshot():
    """Cluster-level stake at the head slot, active validators only."""
    agg = collections.Counter()
    count = collections.Counter()
    n_active = 0
    with gzip.open(os.path.join(OUT, "eth_validator_registry.csv.gz"), "rt") as fh:
        for r in csv.DictReader(fh):
            if r["status"] != "active_ongoing":
                continue
            key = eth_cluster_key(r["cred_type"], r["withdrawal_address"], r["index"])
            eb = int(r["effective_balance_gwei"])
            agg[key] += eb
            count[key] += 1
            n_active += 1

    total = sum(agg.values())
    with open_out("eth_entity_head.csv") as out:
        w = csv.writer(out)
        w.writerow(["rank", "cluster", "validators", "stake_eth", "share"])
        for i, (k, v) in enumerate(agg.most_common(), start=1):
            w.writerow([i, k, count[k], f"{v / GWEI:.4f}", f"{v / total:.10f}"])
    print(
        f"  eth_entity_head.csv: {len(agg):,} clusters, "
        f"{n_active:,} active validators, {total / GWEI:,.0f} ETH"
    )
    return {
        "clusters": len(agg),
        "active_validators": n_active,
        "total_stake_eth": total / GWEI,
    }


def eth_panel(head_epoch, step=8192):
    """
    Reconstruct cluster-level stake shares at monthly checkpoints from the
    Merge to the head epoch.

    The registry gives, for every validator that ever activated, its
    activation epoch, its exit epoch and its current effective balance. A
    validator is counted as active at checkpoint E when
    activation_epoch <= E < exit_epoch. Two documented approximations are
    needed because the registry stores only present-day balances:

      1. Exited validators report an effective balance of 0, so they are
         credited with the 32 ETH minimum they must have held while active.
      2. Before the Electra fork the maximum effective balance was 32 ETH, so
         balances are capped at 32 ETH for checkpoints earlier than that fork.

    Both approximations bias the reconstruction toward the uniform
    distribution, which makes the measured concentration a lower bound.
    """
    records = []
    with gzip.open(os.path.join(OUT, "eth_validator_registry.csv.gz"), "rt") as fh:
        for r in csv.DictReader(fh):
            act = int(r["activation_epoch"])
            if act == FAR_FUTURE or act > head_epoch:
                continue  # never activated / still pending
            ex = int(r["exit_epoch"])
            records.append(
                (
                    act,
                    head_epoch + 1 if ex < 0 else ex,
                    int(r["effective_balance_gwei"]),
                    eth_cluster_key(
                        r["cred_type"], r["withdrawal_address"], r["index"]
                    ),
                )
            )

    checkpoints = list(range(MERGE_EPOCH, head_epoch + 1, step))
    if checkpoints[-1] != head_epoch:
        checkpoints.append(head_epoch)

    with open_out("eth_entity_panel.csv.gz") as out:
        w = csv.writer(out)
        w.writerow(["epoch", "unix_time", "cluster", "stake_eth"])
        for E in checkpoints:
            ts = GENESIS_UNIX + E * SLOTS_PER_EPOCH * 12
            agg = collections.Counter()
            for act, ex, eb, key in records:
                if act > E or ex <= E:
                    continue
                stake = eb if eb > 0 else MIN_ACTIVATION_GWEI
                if E < PECTRA_EPOCH:
                    stake = min(stake, MIN_ACTIVATION_GWEI)
                agg[key] += stake
            for k, v in agg.items():
                w.writerow([E, ts, k, f"{v / GWEI:.4f}"])
            print(f"    epoch {E:>7}: {len(agg):>7,} clusters, "
                  f"{sum(agg.values()) / GWEI:>12,.0f} ETH")
    print(f"  eth_entity_panel.csv.gz: {len(checkpoints)} checkpoints")
    return checkpoints


# ---------------------------------------------------------------------------
# Solana
# ---------------------------------------------------------------------------

def solana_datasets():
    rpc = json.load(open(RAW_SOL_RPC))["result"]
    accounts = [(v, False) for v in rpc["current"]] + [
        (v, True) for v in rpc["delinquent"]
    ]

    wiz = {}
    if os.path.exists(RAW_SOL_WIZ):
        for v in json.load(open(RAW_SOL_WIZ)):
            wiz[v["vote_identity"]] = v

    total = sum(v["activatedStake"] for v, _ in accounts)
    epoch = max(
        (e[0] for v, _ in accounts for e in v["epochCredits"]), default=0
    )

    with open_out("solana_validator_stake.csv") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "rank",
                "vote_pubkey",
                "node_pubkey",
                "name",
                "activated_stake_sol",
                "share",
                "commission",
                "delinquent",
                "asn",
                "city",
                "country",
                "version",
            ]
        )
        ordered = sorted(accounts, key=lambda x: -x[0]["activatedStake"])
        for i, (v, dq) in enumerate(ordered, start=1):
            meta = wiz.get(v["votePubkey"], {})
            w.writerow(
                [
                    i,
                    v["votePubkey"],
                    v["nodePubkey"],
                    (meta.get("name") or "").replace(",", " ")[:48],
                    f"{v['activatedStake'] / GWEI:.4f}",
                    f"{v['activatedStake'] / total:.10f}",
                    v["commission"],
                    int(dq),
                    meta.get("asn", ""),
                    (meta.get("ip_city") or "").replace(",", " "),
                    (meta.get("ip_country") or "").replace(",", " "),
                    meta.get("version", ""),
                ]
            )
    print(
        f"  solana_validator_stake.csv: {len(accounts):,} vote accounts, "
        f"{total / GWEI:,.0f} SOL, epoch {epoch}"
    )

    # Per-epoch vote credits earned, the only short history the RPC exposes.
    with open_out("solana_credit_panel.csv") as out:
        w = csv.writer(out)
        w.writerow(["epoch", "vote_pubkey", "credits_earned"])
        for v, _ in accounts:
            for e, end, start in v["epochCredits"]:
                w.writerow([e, v["votePubkey"], end - start])
    print("  solana_credit_panel.csv: written")

    return {
        "vote_accounts": len(accounts),
        "delinquent": len(rpc["delinquent"]),
        "total_stake_sol": total / GWEI,
        "epoch": epoch,
    }


# ---------------------------------------------------------------------------

REGISTRY = os.path.join(OUT, "eth_validator_registry.csv.gz")


def count_registry_rows():
    n = 0
    with gzip.open(REGISTRY, "rt") as fh:
        for _ in csv.DictReader(fh):
            n += 1
    return n


def main():
    print("Building real datasets")
    print("-" * 60)

    head_slot = head_epoch = None
    if os.path.exists(RAW_ETH_HEADER):
        hdr = json.load(open(RAW_ETH_HEADER))
        head_slot = int(hdr["data"]["header"]["message"]["slot"])
        head_epoch = head_slot // SLOTS_PER_EPOCH
    else:
        prev = os.path.join(OUT, "PROVENANCE.json")
        if os.path.exists(prev):
            old = json.load(open(prev))
            head_slot = old["ethereum"].get("head_slot")
            head_epoch = old["ethereum"].get("head_epoch")

    print("Ethereum")
    # The raw registry download is a one-gigabyte point-in-time snapshot that a
    # public beacon node will not serve again once the slot has aged out, so it
    # is not kept in the project. Everything downstream of it is derived from
    # eth_validator_registry.csv.gz, which is kept, and that file is enough to
    # rebuild the head snapshot and the historical panel on its own.
    if os.path.exists(RAW_ETH):
        n_val = parse_eth_registry()
    elif os.path.exists(REGISTRY):
        n_val = count_registry_rows()
        print(f"  raw download absent, reusing eth_validator_registry.csv.gz "
              f"({n_val:,} validators)")
    else:
        raise SystemExit(
            f"need either the raw download at {RAW_ETH} or the parsed registry "
            f"at {REGISTRY}; see data/real/PROVENANCE.md for the fetch commands"
        )
    eth_head = eth_head_snapshot()
    if head_epoch is None:
        # Fall back to the newest activation epoch seen in the registry.
        head_epoch = 0
        with gzip.open(os.path.join(OUT, "eth_validator_registry.csv.gz"), "rt") as fh:
            for r in csv.DictReader(fh):
                a = int(r["activation_epoch"])
                if a != FAR_FUTURE:
                    head_epoch = max(head_epoch, a)
    checkpoints = eth_panel(head_epoch)

    print("Solana")
    # Same situation as Ethereum: getVoteAccounts answers for the current epoch
    # only, so the raw response cannot be re-fetched for epoch 1,009. The two
    # derived tables are small enough to keep, and they are reused when the raw
    # response is gone.
    if os.path.exists(RAW_SOL_RPC):
        sol = solana_datasets()
    else:
        stake_csv = os.path.join(OUT, "solana_validator_stake.csv")
        if not os.path.exists(stake_csv):
            raise SystemExit(
                f"need either the raw response at {RAW_SOL_RPC} or the parsed "
                f"table at {stake_csv}; see data/real/PROVENANCE.md"
            )
        prev = os.path.join(OUT, "PROVENANCE.json")
        sol = json.load(open(prev))["solana"] if os.path.exists(prev) else {}
        n = sum(1 for _ in csv.DictReader(open(stake_csv)))
        print(f"  raw response absent, reusing solana_validator_stake.csv "
              f"({n} vote accounts)")

    prov = {
        "collected_for_paper": "Riemannian Security Analysis of Proof-of-Stake Consensus",
        "ethereum": {
            "endpoint": "https://ethereum-beacon-api.publicnode.com"
                        "/eth/v1/beacon/states/head/validators",
            "head_slot": head_slot,
            "head_epoch": head_epoch,
            "registry_rows": n_val,
            "clustering": "withdrawal execution address (0x01/0x02 credentials); "
                          "legacy 0x00 validators kept as singletons",
            "panel_checkpoints": checkpoints,
            "panel_step_epochs": 8192,
            **eth_head,
        },
        "solana": {
            "endpoint": "https://api.mainnet-beta.solana.com getVoteAccounts",
            "labels_endpoint": "https://api.stakewiz.com/validators",
            **sol,
        },
    }
    json.dump(prov, open(os.path.join(OUT, "PROVENANCE.json"), "w"), indent=2)
    print("-" * 60)
    print("  PROVENANCE.json written")


if __name__ == "__main__":
    main()
