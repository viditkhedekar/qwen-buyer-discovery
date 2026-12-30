# Qwen Buyer Discovery

A local research agent that finds UK buyer projects for industrial refrigeration and packaging automation suppliers. Qwen chooses searches, ranks candidates, reads selected public sources and proposes leads with evidence. Each lead identifies a buyer, site, project, status and next check.

The two niches are the starting source set. The agent currently searches Find a Tender, Invest Northern Ireland and industry publications. It distinguishes confirmed open bids from projects that need a procurement check. It checks source references, exact quotes and equipment terms before returning a lead.

## Run locally

The prototype uses Apple Silicon, Python 3.12, curl and the 4-bit Qwen3-4B-Instruct-2507 checkpoint via MLX. The first run downloads the model from Hugging Face. Subsequent runs can use the cached weights.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python qwen_discover.py --niche both
```

Use `--niche refrigeration` or `--niche "packaging automation"` to run one search. To skip evidence you already have, pass its URL with `--exclude`. You can repeat that option. The command writes JSON to stdout, so you can redirect it to a file or pass it to a job that appends leads to your own sheet.

The standalone public release provides discovery and JSON output. Schedule execution and Google Sheets writes in your own environment. Keep an eye on quiet runs and check open bid deadlines against the procurement source before acting.

## What the pilot found

In a local pilot, Qwen surfaced U-Bake’s planned investment in robotic packing and expanded freezing capacity. Both work packages were marked **Verify** because Invest Northern Ireland’s announcement gives the equipment scope without confirming whether suppliers have been appointed. [Source announcement](https://www.investni.com/media-centre/news/u-bake-invest-ps16-million-grow-production)

## What is included

- `qwen_discover.py` runs Qwen and the source adapters.
- `scan_fts.py` scans the UK Find a Tender public OCDS feed. You can also run it separately with `python3 scan_fts.py`.
- `requirements.txt` pins the main runtime packages.

Evidence checks reduce unsupported outputs. They cannot guarantee that every lead is relevant or that a buyer is still procuring. Coverage depends on the connected source catalog. This uses the public Qwen base checkpoint. The earlier 0.6B classification experiment is outside this release.

The project code is MIT licensed. The [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) has its own Apache 2.0 licence. Find a Tender data is published under the [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
