"""Zenodo downloads and OpenAlex mention counts for MTSEB candidate datasets."""
import json, sys, time, urllib.parse, urllib.request

def get(url):
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mtseb-dataset-review"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:
            time.sleep(2 * (i + 1)); err = e
    return {"error": str(err)}

out = open(sys.argv[2], "w")
out.write("task\tdataset\trecord\tdownloads\tunique_downloads\tviews\tversion_downloads\topenalex_mentions\n")
for line in open(sys.argv[1]):
    task, name, base, rec = line.rstrip("\n").split("\t")
    z = get(f"https://zenodo.org/api/records/{rec}")
    s = z.get("stats", {})
    if task == "classification":
        q = f'"{base}" AND ("UCR" OR "UEA") AND "time series"'
    else:
        q = f'"{base}" AND "time series"'
    o = get("https://api.openalex.org/works?per_page=1&select=id&search=" + urllib.parse.quote(q))
    row = [task, name, rec, s.get("downloads", ""), s.get("unique_downloads", ""), s.get("views", ""),
           s.get("version_downloads", ""),
           o.get("meta", {}).get("count", o.get("error", ""))]
    out.write("\t".join(map(str, row)) + "\n"); out.flush()
    time.sleep(0.3)
out.close()
