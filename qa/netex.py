"""Facts from SNCF station-accessibility NeTEx XML (StopPlace / Quay / EquipmentPlace / Lift|Escalator|TravelatorEquipment),
the equipment-status CSV (Id_Gare;Id_equipement;Nom;Localisation;Etat de fonctionnement) and the station-hours CSV
(UIC;Gare;Jour de la semaine;Horaire en jour normal;Horaire en jour ferie).

facts(paths, question, context) -> [(text, label)]: the lead fact answers the question directly.
"""
from __future__ import annotations

import csv
import io
import re
import unicodedata
import xml.etree.ElementTree as ET

NS = "{http://www.netex.org.uk/netex}"
GUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
FLAGS = ["WheelchairAccess", "StepFreeAccess", "EscalatorFreeAccess", "LiftFreeAccess", "MobilityImpairedAccess"]
DAYS = {"lundi": "Monday", "mardi": "Tuesday", "mercredi": "Wednesday", "jeudi": "Thursday", "vendredi": "Friday",
        "samedi": "Saturday", "dimanche": "Sunday"}
EN_DAY = {v.lower(): k for k, v in DAYS.items()}
STATE_MEANING = {"OK": "functional", "KO": "not functional", "Inconnu": "state unknown"}
_CACHE = {}


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    return re.sub(r"\s+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip().lower()


def _t(el, tag):
    x = el.find(NS + tag)
    return x.text.strip() if x is not None and x.text else ""


def _loc(el):
    c = el.find(NS + "Centroid")
    if c is None:
        return None
    lon, lat = c.find(f"{NS}Location/{NS}Longitude"), c.find(f"{NS}Location/{NS}Latitude")
    try:
        return float(lon.text), float(lat.text)
    except (AttributeError, TypeError, ValueError):
        return None


def _flags(el):
    lim = el.find(f"{NS}AccessibilityAssessment")
    out = {}
    if lim is None:
        return out
    out["MobilityImpairedAccess"] = _t(lim, "MobilityImpairedAccess")
    al = lim.find(f"{NS}limitations/{NS}AccessibilityLimitation")
    if al is not None:
        for f in FLAGS[:-1]:
            out[f] = _t(al, f)
    return out


def load_netex(path: str):
    if path in _CACHE:
        return _CACHE[path]
    root = ET.parse(path).getroot()
    ts = root.find(NS + "PublicationTimestamp")
    stations = []
    for sp in root.iter(NS + "StopPlace"):
        g = GUID.search(sp.get("id", ""))
        st = {"id": sp.get("id", ""), "guid": g.group(0).lower() if g else "", "name": _t(sp, "Name"), "loc": _loc(sp),
              "flags": _flags(sp), "type": _t(sp, "StopPlaceType"), "quays": [], "equipment": []}
        q = sp.find(NS + "quays")
        for qu in (q if q is not None else []):
            st["quays"].append({"id": qu.get("id", ""), "name": _t(qu, "Name"), "flags": _flags(qu), "loc": _loc(qu)})
        eps = sp.find(NS + "equipmentPlaces")
        for ep in (eps if eps is not None else []):
            loc = _loc(ep)
            pe = ep.find(NS + "placeEquipments")
            for eq in (pe if pe is not None else []):
                st["equipment"].append({"id": eq.get("id", "").lower(), "kind": eq.tag.replace(NS, "").replace("Equipment", ""),
                                        "status": eq.get("status", ""), "name": _t(eq, "Name"),
                                        "description": _t(eq, "Description"), "loc": loc})
        stations.append(st)
    path_links = sum(1 for e in root.iter() if e.tag.replace(NS, "") in ("PathLink", "SitePathLink", "NavigationPath"))
    out = {"stations": stations, "timestamp": ts.text if ts is not None else "", "path_links": path_links}
    _CACHE[path] = out
    return out


def _read_csv(path: str):
    raw = open(path, "rb").read().decode("utf-8-sig", errors="replace")
    delim = ";" if raw.splitlines()[0].count(";") >= raw.splitlines()[0].count(",") else ","
    rows = list(csv.reader(io.StringIO(raw), delimiter=delim))
    return rows[0], rows[1:]


def load_status(path: str):
    head, rows = _read_csv(path)
    h = [_fold(x) for x in head]
    ie = next(i for i, x in enumerate(h) if "equipement" in x and x.startswith("id"))
    ig = next((i for i, x in enumerate(h) if "gare" in x and x.startswith("id")), None)
    iname = next((i for i, x in enumerate(h) if x.startswith("nom")), None)
    istate = next(i for i, x in enumerate(h) if "etat" in x)
    iloc = next((i for i, x in enumerate(h) if x.startswith("localisation")), None)
    out = {}
    for n, r in enumerate(rows, start=2):
        if len(r) <= max(ie, istate):
            continue
        out[r[ie].strip().lower()] = {"line": n, "gare": r[ig] if ig is not None else "", "name": r[iname] if iname is not None else "",
                                      "loc": r[iloc] if iloc is not None else "", "state": r[istate].strip()}
    return out


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _intervals(text: str):
    """'06:35-18:50' or several intervals separated by '/', ';', ',' or ' et ' -> [(start, end)] in minutes."""
    out = []
    for a, b in re.findall(r"(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})", text or ""):
        s, e = _minutes(a), _minutes(b)
        if e <= s:
            e += 24 * 60
        out.append((s, e))
    return out


def _union_len(iv):
    total, cur = 0, None
    for s, e in sorted(iv):
        if cur is None or s > cur[1]:
            if cur:
                total += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        total += cur[1] - cur[0]
    return total


def _hm(mins: int) -> str:
    sign = "-" if mins < 0 else ""
    mins = abs(mins)
    return f"{sign}{mins // 60} h {mins % 60:02d} min ({sign}{mins} minutes)"


def _named_station(question: str, names):
    q = _fold(question)
    best = None
    for n in names:
        f = _fold(n)
        if len(f) >= 4 and re.search(r"(?<![\w-])" + re.escape(f) + r"(?![\w-])", q):
            if best is None or len(f) > len(_fold(best)):
                best = n
    return best


def _quoted(question: str):
    return [m.strip() for m in re.findall(r"[“\"']([^”\"']{3,80})[”\"']", question)]


def hours_facts(path: str, question: str):
    head, rows = _read_csv(path)
    h = [_fold(x) for x in head]
    ig = next(i for i, x in enumerate(h) if x == "gare" or x.startswith("gare"))
    iday = next(i for i, x in enumerate(h) if "jour de la semaine" in x or x.startswith("jour"))
    inorm = next(i for i, x in enumerate(h) if "normal" in x)
    ihol = next(i for i, x in enumerate(h) if "feri" in x)
    name = _named_station(question, {r[ig] for r in rows if len(r) > ig})
    if not name:
        return []
    mine = [(n, r) for n, r in enumerate(rows, start=2) if len(r) > ihol and r[ig] == name]
    qf = _fold(question)
    want = [fr for fr, en in DAYS.items() if fr in qf or en.lower() in qf]
    out = []
    for n, r in mine:
        day = _fold(r[iday])
        if want and day not in want:
            continue
        nl, hl = _union_len(_intervals(r[inorm])), _union_len(_intervals(r[ihol]))
        diff = hl - nl
        verdict = ("longer" if diff > 0 else "shorter" if diff < 0 else "the same length")
        close_n = max((e for _, e in _intervals(r[inorm])), default=0)
        close_h = max((e for _, e in _intervals(r[ihol])), default=0)
        later = "later" if close_h > close_n else "earlier" if close_h < close_n else "at the same time"
        out.append(f"ANSWER {name} {DAYS.get(day, r[iday])} ({r[iday]}, station-hours.csv line {n}): normal day {r[inorm]} = "
                   f"{_hm(nl)}; listed holiday (jour férié) {r[ihol]} = {_hm(hl)}; the holiday {DAYS.get(day, r[iday])} "
                   f"closes {later} but its opening interval is {verdict}: holiday minus normal = {_hm(diff)}")
    if not want:  # whole week summary
        out = [f"{name}: " + "; ".join(f"{DAYS.get(_fold(r[iday]), r[iday])} normal {r[inorm]} / holiday {r[ihol]}"
                                         for _, r in mine)]
    return [(t, "hours") for t in out]


def facts(paths, question: str, context: str = ""):
    xmls = sorted([(n, p) for n, p in paths if n.lower().endswith(".xml") and "netex" in n.lower()])
    status = next((p for n, p in paths if n.lower().startswith("equipment-status")), None)
    hours = next((p for n, p in paths if "hours" in n.lower() and n.lower().endswith(".csv")), None)
    out = []
    if hours:
        out += hours_facts(hours, question)
    if not xmls:
        return out
    # edition comparison: equipment ids added / disappeared
    if len(xmls) >= 2 and re.search(r"\badded\b|\bdisappear|\bremoved\b|\bnet change\b|\bgrew\b|\bbetween the two editions\b",
                                    question, re.I):
        (n_old, p_old), (n_new, p_new) = xmls[0], xmls[-1]
        A, B = load_netex(p_old), load_netex(p_new)
        ea = {e["id"]: e for s in A["stations"] for e in s["equipment"]}
        eb = {e["id"]: e for s in B["stations"] for e in s["equipment"]}
        added, gone = sorted(set(eb) - set(ea)), sorted(set(ea) - set(eb))
        out.append((f"ANSWER equipment IDs ({n_old} -> {n_new}): {len(added)} added (only in {n_new}), {len(gone)} disappeared "
                    f"(only in {n_old}), net change = {len(eb) - len(ea):+d} ({len(ea)} -> {len(eb)} equipment IDs; "
                    f"{len(set(ea) & set(eb))} in both). The net change is not the number of installations: "
                    f"{len(added) + len(gone)} IDs changed in total.", n_new))
        kinds = lambda xs, d: ", ".join(f"{k} {sum(1 for i in xs if d[i]['kind'] == k)}" for k in ("Lift", "Escalator", "Travelator")
                                        if any(d[i]["kind"] == k for i in xs))
        if added or gone:
            out.append((f"by type: added {kinds(added, eb) or 'none'}; disappeared {kinds(gone, ea) or 'none'}", n_new))
        return out
    n_new, p_new = xmls[-1]
    data = load_netex(p_new)
    st_status = load_status(status) if status else {}
    by_name = {}
    for s in data["stations"]:
        by_name.setdefault(s["name"], []).append(s)
    station = _named_station(question, by_name)
    # a named equipment item ("ASC.PMR 1013 ASA5"): exact name match, preferring the named station
    for qname in _quoted(question):
        hits = [(s, e) for s in data["stations"] for e in s["equipment"] if _fold(e["name"]) == _fold(qname)]
        if station:
            hits = [h for h in hits if h[0]["name"] == station] or hits
        for s, e in hits[:3]:
            row = st_status.get(e["id"])
            state = (f"equipment-status.csv line {row['line']} (Id_equipement {e['id']}): Etat de fonctionnement = {row['state']} "
                     f"({STATE_MEANING.get(row['state'], row['state'])})") if row else \
                f"no equipment-status.csv row for Id_equipement {e['id']}"
            verdict = ""
            if row and row["state"] != "OK":
                verdict = (f"ANSWER: NO - the XML status=\"{e['status']}\" is the equipment record's status, not its working "
                           f"state; the status CSV reports {row['state']} ({STATE_MEANING.get(row['state'], row['state'])}) for this "
                           f"lift, so it cannot be recommended as working. ")
            elif row:
                verdict = (f"ANSWER: the status CSV reports OK (functional) for this {e['kind'].lower()}; the state is updated hourly "
                           f"and is not contractual. ")
            out.append((f"{verdict}{e['kind']} '{e['name']}' at StopPlace {s['name']} ({n_new}, {e['kind']}Equipment id {e['id']}, "
                        f"status=\"{e['status']}\", description '{e['description']}'); {state}", "status" if row else n_new))
    if station:
        for s in by_name[station][:1]:
            fl = ", ".join(f"{k}={v}" for k, v in s["flags"].items() if v)
            out.append((f"StopPlace {s['name']} ({n_new}, id {s['id']}): station-level {fl}", n_new))
            qf = [(q["name"], q["flags"].get("WheelchairAccess", ""), q["flags"].get("StepFreeAccess", "")) for q in s["quays"]]
            if qf:
                bad = [f"{n} (WheelchairAccess={w or 'not given'}, StepFreeAccess={sf or 'not given'})" for n, w, sf in qf
                       if w != "true" or sf != "true"]
                out.append((f"{len(qf)} quays at {s['name']}: " + (f"{len(bad)} not assessed step-free/wheelchair-accessible: "
                            + "; ".join(bad[:8]) if bad else "every quay has WheelchairAccess=true and StepFreeAccess=true"), n_new))
            if s["equipment"]:
                states = []
                for e in s["equipment"]:
                    row = st_status.get(e["id"])
                    states.append((e, row["state"] if row else "no status row"))
                cnt = {}
                for _, st in states:
                    cnt[st] = cnt.get(st, 0) + 1
                ko = [f"{e['kind']} '{e['name']}' ({e['description']}) = {st}" for e, st in states if st != "OK"]
                out.append((f"{len(states)} lift/escalator equipment items at {s['name']} in the XML (all status=\"active\": "
                            f"{sum(1 for e, _ in states if e['status'] == 'active')}); equipment-status.csv states: "
                            + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items()))
                            + (". Not working or unknown: " + "; ".join(ko[:6]) if ko else ""), "status" if status else n_new))
            if re.search(r"\broute\b|\bend-to-end\b|\bpath\b|\bguarantee|\bpromise", question, re.I):
                n_bad = sum(1 for e in s["equipment"] if (st_status.get(e["id"]) or {}).get("state") != "OK")
                out.insert(0, (f"ANSWER: NO - the station WheelchairAccess flag is a station-level assessment, not a verified route: "
                               f"{n_new} has {data['path_links']} path/link elements connecting entrances, equipment and quays, so "
                               f"no end-to-end route can be traced; equipment points are only located by centroids"
                               + (f"; {n_bad} of {len(s['equipment'])} lifts/escalators at {s['name']} are not reported OK "
                                  f"in equipment-status.csv" if s["equipment"] else ""), n_new))
    return out
