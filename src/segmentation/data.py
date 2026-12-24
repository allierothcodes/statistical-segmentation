"""UCI Online Retail II acquisition and customer-window construction."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import urllib.request
import pandas as pd
from openpyxl import load_workbook

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
SHA = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
FEATURES = ["recency", "frequency", "spend", "breadth"]

def acquire(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "retail.zip"
    if not archive.exists():
        tmp = archive.with_suffix(".tmp")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("UCI archive checksum changed; inspect provenance before proceeding")
    workbook = directory / "online_retail_II.xlsx"
    with ZipFile(archive) as z, z.open(workbook.name) as f:
        workbook.write_bytes(f.read())
    return workbook

def read_transactions(workbook):
    audit = Counter()
    rows = []
    book = load_workbook(workbook, read_only=True, data_only=True)
    for sheet in book:
        for invoice, stock, _, quantity, date, price, customer, country in sheet.iter_rows(min_row=2, values_only=True):
            audit["raw_rows"] += 1
            if customer is None:
                audit["missing_customer"] += 1
            elif country != "United Kingdom":
                audit["non_uk"] += 1
            elif (not isinstance(quantity,(int,float)) or not isinstance(price,(int,float))
                  or quantity <= 0 or price <= 0 or str(invoice).upper().startswith("C")
                  or not hasattr(date,"year") or stock is None or invoice is None):
                audit["invalid_or_nonpurchase"] += 1
            elif date.year not in (2010,2011) or date.month > 11:
                audit["outside_windows"] += 1
            else:
                audit["retained_rows"] += 1
                rows.append((str(int(customer)), str(invoice), str(stock), date, quantity * price))
    book.close()
    return pd.DataFrame(rows, columns=["customer","invoice","stock","date","line_spend"]), dict(audit)

def customer_window(transactions, year):
    date = pd.to_datetime(transactions.date)
    subset = transactions.loc[date.dt.year.eq(year)].copy()
    subset["date"] = pd.to_datetime(subset.date)
    cutoff = pd.Timestamp(year,7,1)
    end = pd.Timestamp(year,12,1)
    base = subset[subset.date < cutoff]
    future = subset[(subset.date >= cutoff) & (subset.date < end)]
    grouped = base.groupby("customer")
    d = grouped.agg(frequency=("invoice","nunique"), spend=("line_spend","sum"),
                    breadth=("stock","nunique"), last=("date","max"))
    d["recency"] = (cutoff - d.pop("last")).dt.total_seconds()/86400
    d["basket"] = d.spend / d.frequency
    d["future_spend"] = future.groupby("customer").line_spend.sum().reindex(d.index,fill_value=0)
    d["future_frequency"] = future.groupby("customer").invoice.nunique().reindex(d.index,fill_value=0)
    d["repeat"] = (d.future_frequency > 0).astype(int)
    return d.sort_index()

def prepare(directory):
    directory = Path(directory)
    tx, audit = read_transactions(acquire(directory))
    for year in (2010,2011):
        d = customer_window(tx, year)
        d.to_csv(directory / f"customers_{year}.csv")
        audit[f"customers_{year}"] = len(d)
    (directory / "audit.json").write_text(json.dumps(audit,indent=2))
    return audit
