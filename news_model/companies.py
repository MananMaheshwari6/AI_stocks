"""
Finds NIFTY 50 companies in a headline.

Matching is case-sensitive on purpose ("Titan" the company, not "titan"), and
ambiguous short names need a hint that the headline is about the share.
"""

import re

import pandas as pd

TATA_MOTORS_DEMERGER = pd.Timestamp("2025-10-14")

NAMES = {
    "ADANIENT": r"Adani Enterprises?|Adani Ent",
    "ADANIPORTS": r"Adani Ports?",
    "APOLLOHOSP": r"Apollo Hospitals?",
    "ASIANPAINT": r"Asian Paints?",
    "AXISBANK": r"Axis Bank",
    "BAJAJ-AUTO": r"Bajaj Auto(?! Finance| Credit)",
    "BAJFINANCE": r"Bajaj Finance",
    "BAJAJFINSV": r"Bajaj Finserv",
    "BEL": r"Bharat Electronics|BEL",
    "BHARTIARTL": r"Bharti Airtel|Airtel(?! Africa| Payments)",
    "BSE": r"BSE Ltd|BSE Limited|BSE(?= shares?\b| stock (?:price|jump|surge|fall|rall|up|down)| Q[1-4])",
    "CIPLA": r"Cipla",
    "COALINDIA": r"Coal India",
    "DRREDDY": r"Dr\.? ?Reddy['’]?s?(?: Lab\w*)?|DRL",
    "EICHERMOT": r"Eicher Motors?|Royal Enfield",
    "ETERNAL": r"Zomato|Eternal (?:shares?|stock|Ltd|Q[1-4]|board)",
    "GRASIM": r"Grasim",
    "HCLTECH": r"HCL ?Tech(?:nologies)?",
    "HDFCBANK": r"HDFC Bank",
    "HDFCLIFE": r"HDFC Life",
    "HINDALCO": r"Hindalco",
    "HINDUNILVR": r"Hindustan Unilever|HUL",
    "ICICIBANK": r"ICICI Bank",
    "INDIGO": r"IndiGo|InterGlobe Aviation",
    "INFY": r"Infosys",
    "ITC": r"ITC(?! claim| refund| fraud| credit| Hotels| Maurya| Grand)",
    "JIOFIN": r"Jio Financial|Jio Fin\b",
    "JSWSTEEL": r"JSW Steel",
    "KOTAKBANK": r"Kotak Mahindra Bank|Kotak Bank",
    "LT": r"Larsen (?:&|and) Toubro|L&T(?! Fin| Tech| Info| Mutual| Mindtree| MF)",
    "M&M": r"Mahindra (?:&|and) Mahindra(?! Fin)|M&M(?! Fin)",
    "MARUTI": r"Maruti(?: Suzuki)?",
    "MAXHEALTH": r"Max Health(?:care)?",
    "NESTLEIND": r"Nestl[eé] India|Nestl[eé]",
    "NTPC": r"NTPC(?! Green)",
    "ONGC": r"ONGC|Oil (?:&|and) Natural Gas Corp\w*",
    "POWERGRID": r"Power ?Grid(?: Corp\w*)?",
    "RELIANCE": r"RIL|(?<!Self )(?<!Self-)(?<!Anil Ambani's )(?<!Anil Ambani’s )Reliance(?! Power| Infra| R-?Infra| Capital| Cap| General| Home| Comm"
                r"| Naval| Nippon| Health| Sec| Group| ADA| Defen| Broadcast| Asset| Mutual| MF| Life| NU| Big| Nav| on| upon| Growth|-Nippon)",
    "SBILIFE": r"SBI Life",
    "SBIN": r"State Bank of India|SBI(?! Life| Card| Mutual| MF| Fund| Sec| Cap| General| Research| Report| Ecowrap)",
    "SHRIRAMFIN": r"Shriram (?:Finance|Transport)",
    "SUNPHARMA": r"Sun Pharma\w*(?! Advanced)",
    "TATACONSUM": r"Tata Consumer|Tata Global Beverages",
    "TATASTEEL": r"Tata Steel",
    "TCS": r"TCS(?! on | rate| rule| under| collect)|Tata Consultancy",
    "TECHM": r"Tech Mahindra",
    "TITAN": r"Titan(?: Company)?(?! sub| implosion| tragedy)",
    "TMPV": r"Tata Motors",
    "TRENT": r"Trent(?! Boult| Alexander| Bridge)",
    "ULTRACEMCO": r"Ultra ?[Tt]ech(?: Cement)?",
}
# After the demerger the name "Tata Motors" belongs to the truck company, which is not in the NIFTY 50
TMPV_LATER = r"TMPV|Tata Motors (?:PV|Passenger)\w*"


def _compile(pattern: str) -> re.Pattern:
    return re.compile(rf"(?<![\w&-])(?:{pattern})(?![\w&])")


PATTERNS = {symbol: _compile(p) for symbol, p in NAMES.items()}
PATTERNS_LATER = {**PATTERNS, "TMPV": _compile(TMPV_LATER)}


def find(headline: str, date: pd.Timestamp | None = None) -> dict[str, str]:
    """{symbol: name as written} for every NIFTY 50 company in the headline."""
    later = date is not None and date >= TATA_MOTORS_DEMERGER
    found = {}
    for symbol, pattern in (PATTERNS_LATER if later else PATTERNS).items():
        match = pattern.search(headline)
        if match:
            found[symbol] = match.group(0)
    return found
