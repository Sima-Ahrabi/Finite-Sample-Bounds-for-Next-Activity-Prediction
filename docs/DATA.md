# Input data

All event logs are public datasets from 4TU.ResearchData. They are not redistributed here; download
them from the DOIs below and keep to their terms of use.

## Initial temporal benchmark (11 files, converted into `bpi_events/`)

Convert each file with

```bash
python -I scripts/convert_xes.py <XES file> ../bpi_events/<CSV name>
```

The CSV columns are `case, activity, lifecycle, resource, timestamp, file_order` (the position of
the event in the file, used to keep the file order within equal timestamps). The SHA-256 hashes
below are those of the XES files as downloaded; a converted `.csv.gz` file has a different hash at
every conversion because gzip stores a time stamp, but its uncompressed content is the same.

| Log | XES file | SHA-256 of the XES file | CSV name | DOI |
|---|---|---|---|---|
| BPI 2012 | `BPI_Challenge_2012.xes.gz` | `5cd9cc16b9bcb20bd4aae45666a5d87479ddbf47e6371618b6ad217174cecdf3` | `bpi2012.csv.gz` | 10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f |
| BPI 2015, municipality 1 | `BPIC15_1.xes` | `7591f70d4a4d536ead76a56c2fa493fbe22bf2ec7e06c8ddd29da79bd666e516` | `bpi2015_m1.csv.gz` | 10.4121/uuid:31a308ef-c844-48da-948c-305d167a0ec1 (collection) |
| BPI 2015, municipality 2 | `BPIC15_2.xes` | `fd7704bd3c473afe04cf003ea3220a24d6dcd521fa6c639fb8475dd0826201a6` | `bpi2015_m2.csv.gz` | same collection |
| BPI 2015, municipality 3 | `BPIC15_3.xes` | `920985874a9ccba1f86aba138e796a4ce9a37f06f90d311fcb4c27dfca7dd6b7` | `bpi2015_m3.csv.gz` | same collection |
| BPI 2015, municipality 4 | `BPIC15_4.xes` | `f508c083b972821de17d47a335f0905d108f1b9654a4db0aed9dc8c4ef8f0494` | `bpi2015_m4.csv.gz` | same collection |
| BPI 2015, municipality 5 | `BPIC15_5.xes` | `48ca302b19b5aa4964cd85b67a306e484655159ab2b55cf3c487ee7eb66d51ed` | `bpi2015_m5.csv.gz` | same collection |
| BPI 2017 | `BPI Challenge 2017.xes.gz` | `183c5e5189282779c811c78c33ff936351b3dd201165d612211fc220936f8249` | `bpi2017.csv.gz` | 10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b |
| BPI 2019 | `BPI_Challenge_2019.xes` | `af63bc687fc4152f2123b05c3af7772b37ef3fce2d3f67f812666c9e356baae7` | `bpi2019.csv.gz` | 10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1 |
| BPI 2020, Travel Permit Data | `PermitLog.xes.gz` | `9e23befe5394c13caff4428c00a6cee08647b1749f270a78cd05d99f861c5a8b` | `bpi2020_tpd.csv.gz` | 10.4121/uuid:52fb97d4-4588-43c9-9d04-3604d4613b51 (collection) |
| BPI 2020, Prepaid Travel Costs | `PrepaidTravelCost.xes.gz` | `d2b0f458fe33b808d7134fd464c051364280e2a56c1ee2136419947f103f26f7` | `bpi2020_ptc.csv.gz` | same collection |
| BPI 2020, Request for Payment | `RequestForPayment.xes.gz` | `028e2d645153190200b2ea998747efa02cf1beb6f83db62598963cf391f114b1` | `bpi2020_rfp.csv.gz` | same collection |

The BPI 2020 Domestic and International Declarations logs are not used. The CSV names are the ones
the code expects (`LOG_FILES` in `pred_limit/benchmark.py`).

## Held-out validation (4 logs, converted into `stageD_events/`)

```bash
python -I scripts/convert_xes.py <XES file> ../stageD_events/<CSV name>
python -I scripts/extract_trace_attribute.py "BPI Challenge 2018.xes.gz" ../stageD_events/bpi2018_applicants.csv applicant year
```

| Log | Original file | CSV name | DOI |
|---|---|---|---|
| BPI Challenge 2013, incidents | `BPI_Challenge_2013_incidents.xes.gz` | `bpi2013i.csv.gz` | 10.4121/uuid:500573e6-accc-4b0c-9576-aa5468b10cee |
| BPI Challenge 2018 | `BPI Challenge 2018.xes.gz` | `bpi2018.csv.gz`, `bpi2018_applicants.csv` | 10.4121/uuid:3301445f-95e8-4ff0-98a4-901f1f204972 |
| Road Traffic Fine Management Process | `Road_Traffic_Fine_Management_Process.xes.gz` | `rtfm.csv.gz` | 10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5 |
| Sepsis Cases | `Sepsis Cases - Event Log.xes.gz` | `sepsis.csv.gz` | 10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460 |

The frozen plan `analysis/PREREGISTRATION_stageD_v5.md` lists the SHA-256 hash of the content of each
converted file (the uncompressed content for `.csv.gz` files). `run_local_validation.py`,
`run_all_steps_heldout.py` and `run_case_level_sensitivity.py` refuse to run if a file differs.
`bpi2018_applicants.csv` maps each BPI 2018 case to the applicant identifier given in the public log.

## Notes on preprocessing

- An event is labelled with its activity and, where the log records it, its lifecycle transition.
- Exact duplicate events (same case, label, timestamp and resource) are removed, keeping the first.
  In the held-out validation, cases with at most two events are removed before this step.
- Events are ordered by timestamp, keeping the file order within equal timestamps; the held-out
  validation also uses two keyed random orders of tied events (`ORDERS` in `run_stageD_v5.py`).
- After the last event of a retained case, the prediction target is a special end-of-sequence label;
  its target time is the timestamp of that last event (`all_point_examples` in
  `pred_limit/benchmark.py`).
