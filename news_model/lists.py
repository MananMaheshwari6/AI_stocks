"""Recognise headlines that only list companies ("Stocks to watch: Infosys, SBI, ITC")."""

import re

IS_LIST = re.compile(
    r"stocks? (?:to watch|in (?:the )?news|in (?:the )?focus|on (?:the )?radar)|hot stocks|brokerages? (?:view|take|on)"
    r"|stocks in (?:the )?f&o ban|\bresults? (?:today|tomorrow)|to (?:report|announce) .*(?:results|earnings|numbers)", re.IGNORECASE)
HAS_DIRECTION = re.compile(
    r"\b(?:gain|gains|gainers?|rise|rises|rall\w+|jump\w*|surge\w*|soar\w*|zoom\w*|up|high|highs|record|buy|bullish|top|best|"
    r"wins?|bags?|strong|upgrade\w*|fall|falls|fell|drop\w*|slip\w*|slump\w*|tank\w*|plunge\w*|down|lows?|sell|bearish|"
    r"losers?|lose|drags?|laggards?|weak|downgrade\w*|cut|cuts|miss|beats?|profit|loss|after|post)\b|%", re.IGNORECASE)


def is_plain_list(headline: str) -> bool:
    return bool(IS_LIST.search(headline)) and not HAS_DIRECTION.search(headline)
