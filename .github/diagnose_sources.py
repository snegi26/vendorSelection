"""Temporary: aggregate statistics on the live lists. Prints no names from the lists."""
import asyncio, itertools, json, random, sys, time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from vendor_screening.evidence import sanctions_lists as sl
from vendor_screening.evidence import LocalSanctionsMatcher, VendorProfile
folder = Path(sys.argv[1]); files = json.loads((folder / "manifest.json").read_text())["files"]
entries = []
for s in sl.SOURCES:
    if s.source_id not in files: continue
    raw = (folder / files[s.source_id]["path"]).read_bytes(); p = sl.parse_source(s, raw); entries += p.entries
    print("==", s.source_id, "people", sum(e.entity_type == "individual" for e in p.entries), "aliases", sum(len(e.aliases) for e in p.entries), "weak", sum(len(e.weak_aliases) for e in p.entries), "with numbers", sum(bool(e.registrations) for e in p.entries), "non-latin aliases", sum(not a.isascii() for e in p.entries for a in e.aliases))
    root = sl._parse_xml(raw, {"us": "sdnList", "eu": "export", "un": "CONSOLIDATED_LIST", "ca": "data-set"}[s.source_id[:2]])
    if s.source_id.startswith("us"):
        print(" record count", [(e.tag, e.text) for e in root.find("publshInformation")], "types", Counter(sl._text(n, "sdnType") for n in root.iter("sdnEntry")))
        ids = [i for n in root.iter("sdnEntry") if sl._text(n, "sdnType") == "Entity" for i in n.iterfind("idList/id")]
        print(" id types", Counter(sl._text(i, "idType") for i in ids).most_common(45))
        print(" unmapped countries", Counter(sl._text(i, "idCountry") for i in ids if sl._text(i, "idCountry") not in sl._US_COUNTRY_CODES).most_common(60))
        print(" categories", Counter(sl._text(a, "category") for a in root.iter("aka")), "aka types", Counter(sl._text(a, "type") for a in root.iter("aka")))
    if s.source_id.startswith("eu"):
        print(" subject codes", Counter((n.get("code"), n.get("classificationCode")) for n in root.iter("subjectType")))
        print(" id codes", Counter((i.get("identificationTypeCode"), i.get("countryIso2Code") == "00") for i in root.iter("identification")).most_common(30))
        print(" strong", Counter(n.get("strong") for n in root.iter("nameAlias")))
        print(" reg-number remarks in addresses", sum("egist" in (r.text or "") for a in root.iter("address") for r in a.iter("remark")), "in entity remarks", sum("egistration number" in (r.text or "") for e in root.iter("sanctionEntity") for r in e.findall("remark")))
    if s.source_id.startswith("un"):
        print(" quality", Counter(sl._text(a, "QUALITY") for a in itertools.chain(root.iter("INDIVIDUAL_ALIAS"), root.iter("ENTITY_ALIAS"))))
m = LocalSanctionsMatcher(tuple(entries)); r = random.Random(7)
print("== listed names", len(m._names), "single short words", sum(len(n.words) == 1 and not w for _, n, w in m._names))
def rate(label, names, role):
    hits, why, t = 0, Counter(), time.time()
    for n in names:
        x = m._match_name(n, m.loaded_lists, subject_role=role, is_individual=role != "vendor")
        if x:
            hits += 1; s_ = {k.words for e, k, w in m._names if e.name == x.entity_name and not w}
            why["identical" if x.match_type == "confirmed" else "contained" if x.score == 1 else "similar"] += 1
    print(f"{label}: {hits} of {len(names)} flagged {dict(why)}; {(time.time() - t) / len(names):.2f} s each")
A = "Maple Northern Pacific Summit Riverside Lakeview Granite Cedar Harbour Prairie Atlantic Pioneer Heritage Crescent Evergreen Silver Golden Blue Red Capital".split()
B = "Software Consulting Logistics Foods Bakery Plumbing Construction Marketing Analytics Design Engineering Transport Trading Energy Health Media Security Landscaping Printing Electric".split()
C = "Inc|Ltd|Corp|Group Inc|Services Ltd|Solutions Inc|Canada Inc|Partners LLP|International Inc|".split("|")
rate("invented companies", [f"{r.choice(A)} {r.choice(B)} {r.choice(C)}" for _ in range(300)], "vendor")
big = "Shopify|Royal Bank of Canada|Air Canada|Loblaw Companies|Canadian Tire|Microsoft|Amazon Web Services|Google Cloud|Salesforce|Oracle|SAP|IBM|Deloitte|KPMG|Accenture|Telus|Rogers Communications|Bell Canada|Bombardier|CGI|OpenText|Cisco Systems|Dell Technologies|Adobe|ServiceNow|Snowflake|Databricks|Atlassian|Slack Technologies|Zoom Communications|FedEx|Purolator|Canada Post|Sun Life|Manulife|Scotiabank|TD Bank|Hydro One|Enbridge|Suncor Energy|Magna International|Siemens|Bosch|Schneider Electric|Honeywell|3M|Staples|Grand and Toy|Iron Mountain|Aramark|Sodexo|Compass Group".split("|")
rate("well-known companies", big, "vendor")
F = "James Mary John Patricia Robert Jennifer Michael Linda David Elizabeth William Susan Wei Priya Ahmed Fatima Mohamed Ali Maria Jose Olga Ivan Chen Raj Yuki".split()
L = "Smith Johnson Brown Tremblay Roy Singh Patel Wong Lee Nguyen Khan Ahmed Hassan Garcia Martin Gagnon Ivanov Petrov Kim Chen Wilson Campbell MacDonald Silva Cohen".split()
rate("common people", [f"{r.choice(F)} {r.choice(L)}" for _ in range(300)], "director")
