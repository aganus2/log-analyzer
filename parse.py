import re
import sys

import pandas as pd

from data import canon_level, mask_text

# --- leading timestamps (tried repeatedly, so "ts ts" prefixes are fine) ---
_TS = [
    r"\[?[A-Z][a-z]{2} [A-Z][a-z]{2}\s+\d{1,2} \d{2}:\d{2}:\d{2}(?:\.\d+)? \d{4}\]?",   # apache error
    r"\[?\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?",  # ISO-ish
    r"\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+",        # android logcat
    r"\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}",       # spark
    r"\d{6} \d{6}(?: \d+)?",                      # hdfs
    r"\[\d{2}\.\d{2} \d{2}:\d{2}:\d{2}\]",        # proxifier
    r"\d{8}-\d{2}:\d{2}:\d{2}:\d+",               # healthapp
    r"\d{2}:\d{2}:\d{2}(?:[.,]\d+)?",             # bare time
]
TS_RE = re.compile(r"^\s*(?:" + "|".join(_TS) + r")\s*")
SYSLOG_RE = re.compile(r"^\s*[A-Z][a-z]{2}\s+\d{1,2} \d{2}:\d{2}:\d{2}\s+")
HOST_PROG_RE = re.compile(r"^(?P<host>\S+)\s+(?P<prog>[^\s:\[]+(?:\([^)]*\))?)(?:\[\d+\])?:\s*")
ANDROID_RE = re.compile(r"^\d+\s+\d+\s+(?P<lvl>[VDIWEF])\s+(?P<comp>[^:\s]+)\s*:\s*")
# BGL: "label epoch date node timestamp node type component LEVEL msg"
BGL_RE = re.compile(r"^\S+ \d{9,10} \d{4}\.\d{2}\.\d{2} \S+ \d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+ \S+ \S+ (?P<comp>\S+) ")
FILE_PREFIX_RE = re.compile(r"^\S+\.log(?:\.\d+)?\.\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2}\s+")  # openstack

LEVELS = "TRACE|DEBUG|VERBOSE|INFO|NOTICE|WARN|WARNING|ERROR|ERR|CRIT|CRITICAL|FATAL|SEVERE|EMERG|ALERT"
_LEVEL_RE = re.compile(rf"(?P<pre>^|[\s\[|(])(?P<lvl>{LEVELS})(?P<post>[\]\s|):]|$)", re.I)
HEAD = 60  # only look for a level near the start of the message


def _find_level(text: str, allow_title: bool):
    """First level token in the head of `text`. Accepts [any-case] bracketed, UPPER,
    and (if a header was stripped) Title case like Windows' 'Info'."""
    for m in _LEVEL_RE.finditer(text[:HEAD]):
        tok = m.group("lvl")
        bracketed = m.group("pre").strip() in ("[", "(") and m.group("post") in ("]", ")")
        if bracketed or tok.isupper() or (allow_title and tok.istitle()):
            return m, bracketed
    return None, False


def parse_line(raw: str) -> dict:
    text = raw.rstrip("\r\n").strip()
    level, component, stripped = None, None, False

    # 1) header: timestamp (+ host/program for syslog)
    text = FILE_PREFIX_RE.sub("", text)
    if SYSLOG_RE.match(text):
        text = SYSLOG_RE.sub("", text, count=1)
        stripped = True
        hp = HOST_PROG_RE.match(text)
        if hp:
            component = hp.group("prog")
            text = text[hp.end():]
    else:
        bgl = BGL_RE.match(text)
        if bgl:
            component = bgl.group("comp")
            text = text[bgl.end():]
            stripped = True
        for _ in range(3):
            m = TS_RE.match(text)
            if not m:
                break
            text = text[m.end():]
            stripped = True

    text = re.sub(r"^[\s,|\-:]+", "", text)

    # 2) android "pid tid L Tag: msg"
    am = ANDROID_RE.match(text)
    if am:
        level, component = am.group("lvl"), am.group("comp")
        text = text[am.end():]
    else:
        # 3) stated level somewhere near the start
        m, bracketed = _find_level(text, allow_title=stripped)
        if m:
            level = m.group("lvl")
            end = m.end() if bracketed else m.end("lvl")
            text = (text[:m.start()] + " " + text[end:]).strip()
            text = re.sub(r"^[\s,|\-:]+", "", text)

    return {"content": text.strip(), "stated_level": level, "component": component}


def read_log(path, max_lines=None) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue
            rec = parse_line(raw)
            rec.update(line_no=i, raw=raw.rstrip("\r\n"))
            rows.append(rec)
            if max_lines and len(rows) >= max_lines:
                break
    df = pd.DataFrame(rows, columns=["line_no", "raw", "content", "stated_level", "component"])
    df["content_clean"] = df["content"].map(mask_text)
    return df


def summarize(df: pd.DataFrame) -> str:
    canon = df["stated_level"].map(canon_level)
    n = len(df)
    have = canon.notna().sum()
    dist = canon.value_counts().to_dict()
    return f"{n} lines, stated level on {have} ({have / max(n, 1):.0%}): {dist}"


SAMPLES = [  # (raw line, expected level, text that must NOT survive in content)
    ("[Sun Dec 04 04:47:44 2005] [notice] workerEnv.init() ok /etc/httpd/conf/workers2.properties", "notice", "2005"),
    ("[Mon Dec 05 12:00:01 2005] [error] [client 1.2.3.4] File does not exist: /var/www/x", "error", "2005"),
    ("Dec 10 06:55:46 LabSZ sshd[24200]: Failed password for root from 1.2.3.4 port 22 ssh2", None, "LabSZ"),
    ("2015-10-18 18:01:47,978 INFO [main] org.apache.hadoop.mapreduce.v2.app.MRAppMaster: Created", "INFO", "2015"),
    ("17/06/09 20:10:40 WARN executor.Executor: Lost task 3", "WARN", "17/06"),
    ("081109 203615 148 INFO dfs.DataNode$PacketResponder: Received block", "INFO", "203615"),
    ("03-17 16:13:38.811  1702  2395 D WindowManager: printFreezingDisplayLogsopening app", "D", "16:13"),
    ("2016-09-28 04:30:30, Info                  CBS    Loaded Servicing Stack", "Info", "04:30"),
    ("2015-07-29 17:41:41,536 - ERROR [main:QuorumPeerConfig@101] - Bad config", "ERROR", "2015"),
    ("nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi [req-1] GET /v2", "INFO", "2017"),
    ("Error opening file", None, "zzzz"),   # message that just starts with "Error": not a level
]


def selftest():
    for raw, lvl, gone in SAMPLES:
        r = parse_line(raw)
        assert r["stated_level"] == lvl, (raw, r)
        assert gone not in r["content"], (raw, r)
        print(f"{str(r['stated_level']):7} | {r['content'][:70]}")
    print("parse selftest ok")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "--selftest":
        d = read_log(sys.argv[1])
        print(summarize(d))
        print(d[["line_no", "stated_level", "content_clean"]].head(15).to_string())
    else:
        selftest()
