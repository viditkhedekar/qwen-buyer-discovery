# Qwen Buyer Discovery

Find companies with a current reason to buy what you sell. Give the agent a service and a target market. It searches public sources, reads the results, and returns buyer projects with evidence and a concrete next step.

It starts with **industrial refrigeration** and **packaging automation**. These are example seller profiles. You can search globally, scope the search to a market, or supply a different service and equipment terms.

## What you get

| Field | What it tells you |
| --- | --- |
| Buyer, site and country | Who is investing and where the work is happening |
| Project and signal date | What changed and when the source reported it |
| Status and bid deadline | Whether a supported tender explicitly shows an open bid, or procurement status needs checking |
| Source and scope evidence | The original notice or article and the text linking it to the seller's service |
| Why it fits and next check | The relevant potential work package and the first thing to verify |

**Verify** can mean a factory has announced a line upgrade without identifying its equipment supplier. **Open bid** requires an active tender from the supported procurement feed and a deadline in the future. In the CSV export, dated open bids switch to **Deadline passed** once their deadline expires.

## How it works

1. **Find records.** The agent starts with industry feeds and uses Qwen to choose additional searches for the seller's service. It searches recent articles, funding announcements and supported tender records.
2. **Research buyers.** Qwen selects which pages to read and looks for a named buyer, a project site, a dated event and specific equipment or work.
3. **Check evidence.** The runner checks that the cited source was opened, that the evidence line exists on that page and contains a configured equipment term. It rejects stale records and scopes such as generic investments with no supported connection to the seller.
4. **Keep the list fresh.** With persistent state enabled, each pass saves previously unseen projects in SQLite. It can also refresh a CSV and write one JSON line per pass for downstream integrations.

The evidence check verifies the selected line and its equipment match. Review project fit and procurement status before acting. The model can miss relevant projects or infer the wrong package from an announcement.

## Requirements

- **Apple Silicon Mac** with macOS, Python 3.12, and curl.
- **Qwen3-4B-Instruct-2507**, a 4-bit checkpoint served locally through MLX. The first run downloads the weights from Hugging Face. Later runs can use the cached model.
- Internet access to search the source catalog. The packaged sources are public and the agent uses no paid LLM API.
- A machine that stays awake for continuous operation. If you stop the process or the machine sleeps, the next run resumes from saved state when restarted.

The agent uses the public Qwen instruction checkpoint. The separate 0.6B classifier experiment is outside this project.

## Setup

```sh
git clone https://github.com/viditkhedekar/qwen-buyer-discovery.git
cd qwen-buyer-discovery
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python qwen_discover.py --help
```

### Run once

```sh
# Search the connected sources across markets.
.venv/bin/python qwen_discover.py

# Focus on a service and a market.
.venv/bin/python qwen_discover.py --niche "packaging automation" --region "North America"
```

The market guides Qwen's selection. It does not add new data providers. Some markets have much better coverage than others.

### Search a different niche

```sh
.venv/bin/python qwen_discover.py \
  --seller "Commercial rooftop solar installation for factories and warehouses" \
  --equipment-pattern 'rooftop solar|solar PV|photovoltaic panels' \
  --region "Europe"
```

Choose equipment terms that describe what you supply. A precise match such as `case packer|robotic packing` is more useful than a broad term like `investment`. Custom profiles use the same source catalog, so pick a niche that shows up there or add relevant sources.

### Keep it running

```sh
.venv/bin/python qwen_discover.py \
  --niche both \
  --watch-minutes 60 \
  --state buyer-leads.sqlite \
  --csv buyer-leads.csv
```

The first pass runs immediately. After each pass, the command waits for the interval and checks again. SQLite keeps discoveries across restarts. Known source URLs and duplicate project IDs are skipped within each seller and market. A second announcement about the same project can still look new if its title or site changes. In watch mode, stdout contains one JSON object per pass, including when the pass finds zero results.

Run it under your service manager if you want it to restart after login or recover after a crash. The public CLI writes SQLite, CSV and JSON. For Google Sheets, pass the JSON to a separate append or update job using your own Sheets credentials.

## Source coverage

- **Industry reporting** from Food Dive, Packaging World and Refrigerated & Frozen Foods.
- **Company announcements** through the food and beverage press release feed from PR Newswire.
- **Industry site searches** from Cold Chain News, the British Frozen Food Federation and IN Food.
- **Public investment and procurement signals** from Invest Northern Ireland and the Find a Tender OCDS feed where applicable. The included tender adapter covers one jurisdiction. You can add other feeds or procurement adapters as coverage expands.

The agent cannot search all websites and does not use signed-in databases. Feed publication delays, source limits and site errors can produce a quiet run. Source errors are included in the JSON report.

## Sample results

In the local pilot, Qwen identified these two equipment packages from a single buyer announcement. Both are examples of **Verify**. The funding announcement names the work but gives no open bid or equipment supplier appointment.

| Buyer | Site | Seller profile | What was found | Next check |
| --- | --- | --- | --- | --- |
| U-Bake | Derry/Londonderry, Northern Ireland | Refrigeration | Planned increase in freezing capacity at the bakery | Check the required freezing equipment and whether a supplier has been selected |
| U-Bake | Derry/Londonderry, Northern Ireland | Packaging automation | Planned robotic packing alongside a high-speed production line | Check the integration scope and whether that package is still available |

[U-Bake investment announcement](https://www.investni.com/media-centre/news/u-bake-invest-ps16-million-grow-production)

An unrelated printing-machine project surfaced in the same search and was rejected when the source did not support either equipment scope. The example shows how one investment can matter to two different sellers. It does not establish that a bid is open.

## Ranking experiment

The [Qwen 0.6B ranking experiment](experiments/ranking-v3/) compares a supervised adapter and an RL adapter on held-out candidate lists. It includes both checkpoints and the evaluation reports. The supervised checkpoint performed better on the fresh procurement holdout and the smaller announcement challenge. The discovery CLI continues to use Qwen3-4B Instruct.

## Project files

- `qwen_discover.py` handles search planning, retrieval, evidence checks and the command-line interface.
- `scan_fts.py` reads the public Find a Tender feed.
- `lead_store.py` stores discovered projects and exports a CSV.
- `requirements.txt` pins the main MLX runtime packages.

The project code is [MIT licensed](LICENSE). The [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) has its own Apache 2.0 licence. [Find a Tender data](https://data.open-contracting.org/en/publication/41) is published under the Open Government Licence.
