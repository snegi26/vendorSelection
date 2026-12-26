# Sample data

**Every company, person and number here is invented. This data protects against nobody.** The service
refuses it unless `SANCTIONS_ALLOW_SAMPLE=true`, and always refuses it in `auto` mode.

| Path | Contents |
|---|---|
| `sanctions/*.xml` | Small lists in the layouts used by Canada, the US (two files), the EU and the UN |
| `sanctions/manifest.json` | What the loader reads first: file names, hashes and check times |
| `vendors.jsonl` | 19 vendors to screen against those lists, with the expected result and why |

`tests/test_sanctions_lists.py` screens every vendor and compares the result.

To try the service with it:

```bash
SANCTIONS_FOLDER=data/sample/sanctions SANCTIONS_ALLOW_SAMPLE=true
```

After editing an XML file, update its `sha256` in the manifest.
