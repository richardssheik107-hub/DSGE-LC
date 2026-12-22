"""Local confirmation of the first and last positive-volume updates. Not an order-book replay."""
import hashlib
import mmap
from pathlib import Path

from .record import close, require


def classify(parts, row):
    stamp = parts[1][11:19].decode()
    price, amount, money = map(float, parts[2:5])
    require("08:00:00" <= stamp <= "16:00:00" and stamp >= row["previous"] and
            amount >= 0 and money >= 0 and ((amount == 0 and money == 0) or (amount > 0 and price > 0)),
            "Snapshot fields")
    row["previous"] = stamp
    row["seen"] += 1
    if not amount:
        return
    if not row["traded"]:
        row["open"] = price
    row["traded"] += 1
    row["volume"] += amount
    row["turnover"] += money
    row["at_min"] = min(row["at_min"], price)
    row["at_max"] = max(row["at_max"], price)
    row["different"] += int(price*amount != money)
    row["last"], row["final"] = stamp, price
    if stamp <= "15:00:00":
        row["early_final"], row["early_clock"] = price, stamp
    else:
        row["late_volume"] += amount
    if stamp < "10:00:00":
        row["before"], row["before_price"] = stamp, price
    if stamp >= "10:11:00" and not row["after"]:
        row["after"], row["after_price"] = stamp, price


def read_window(folder, meta, contract, days, reference):
    path = folder.parent.parent/"data_tick/futures"/(contract+".csv")
    require(path.name == meta["filename"] and path.stat().st_size == int(meta["bytes"]), "Snapshot size")
    output = {d: dict(previous="", seen=0, traded=0, volume=0., turnover=0., before="", after="",
                      at_min=float("inf"), at_max=0., different=0,
                      before_price=None, after_price=None, late_volume=0., early_final=None, early_clock="") for d in days}
    with path.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as mem:
        require(hashlib.sha256(mem).hexdigest() == meta["sha256"], "Snapshot digest")
        header = mem.readline().decode("utf-8-sig").strip().split(",")
        require(header[:5] == ["StockID", "date", "price", "vol", "amount"], "Snapshot schema")
        token = contract.lower().encode()+b","+days[0][:7].encode()+b"-"
        start = mem.find(token)
        require(start > 0 and mem[start-1:start] == b"\n", "Snapshot start")
        mem.seek(start)
        prior = ""
        while True:
            line = mem.readline()
            if not line.startswith(token):
                break
            parts = line.split(b",", 5)
            key = parts[1][:10].decode()
            if key > days[-1]:
                break
            require(prior <= key and key in output, "Sorted snapshot day")
            prior = key
            classify(parts, output[key])
    for d, item in output.items():
        check = reference[contract, d]
        require(item["seen"] == int(check["tick_count"]) and item["traded"] > 0 and item["early_final"], "Snapshot coverage")
        close(item["volume"], float(check["vol"]))
        close(item["turnover"], float(check["amount"]))
    return output
