# Structured search: how studies of the Ames housing data evaluate their models

Run on November 27, 2026 (UTC) by one reader, for the literature review of the Assignment 8 paper. The paper reports the
search with the items of the PRISMA 2020 statement that apply to a search by one reader (Page et al., 2021). This file
gives everything needed to repeat it.

## Question

In studies published from 2019 through 2026 that fit a predictive model of sale price to the Ames housing data, how is
the model evaluated: with what validation design, with preprocessing fitted where, with what statement of uncertainty
for comparisons between models, with what test beyond a random split, and is the code linked?

## Sources and queries

| Source | Field searched | Query | Records returned |
|---|---|---|---|
| OpenAlex | title and abstract | `ames housing`, publication year after 2018 | 84 (all) |
| OpenAlex | title and abstract | `ames house price`, publication year after 2018 | 48 (all) |
| Crossref | title | `ames housing price prediction`, published from 2019 | first 60 by relevance, of 589,134 matches |

Exact request URLs:

- `https://api.openalex.org/works?filter=title_and_abstract.search:ames+housing,publication_year:%3E2018&select=doi,title,publication_year,type,cited_by_count&per-page=100`
- `https://api.openalex.org/works?filter=title_and_abstract.search:ames+house+price,publication_year:%3E2018&select=doi,title,publication_year,type,cited_by_count&per-page=100`
- `https://api.crossref.org/works?query.title=ames+housing+price+prediction&filter=from-pub-date:2019&rows=60&select=DOI,title,type,issued,container-title`

The Crossref query matches any of its words, so only the first 60 results by relevance were taken; this is a limit of
the search, and it is why Crossref-only records are screened more strictly (rule E2 below). The three answers are saved
as received in `responses/` (JSON).

## Eligibility

Inclusion: a journal article or a paper in conference proceedings, in English, published from 2019 through 2026, that
fits at least one predictive model of sale price to the Ames housing data (the Kaggle competition file or the full file
of De Cock, 2011).

Exclusion at the title stage, applied in this order by `screen_search.py`:

| Rule | Reason | Records |
|---|---|---|
| E1 | Not a journal article or proceedings paper (book chapters, preprints, data sets, reports, theses, peer reviews) | 32 |
| E1 | Publication year outside 2019 through 2026 (one record, dated 2027) | 1 |
| E5 | Title not in English | 3 |
| E2 | Title names another housing market | 9 |
| E3 | Title is not about the prediction or valuation of house prices | 27 |
| E2 | Crossref-only record whose title does not name Ames (the data cannot be known from the title) | 32 |

Exclusion at the full-text stage: no model of sale price is fitted (one record, a review).

## Flow

192 records identified (84 + 48 + 60) -> 149 after duplicates were removed (matched on DOI, or on the normalized title
when there is no DOI) -> 104 excluded on title -> 45 sought for retrieval, in a random order with seed 7255 so that
the order could not favor any kind of record -> 27 not read -> 18 read in full -> 1 excluded -> **17 included**.

Not read (27): no DOI (2); on IEEE Xplore (12: ten pages returned no text to the reader used, and two further records
that resolve to the same site were not fetched); behind a publisher's paywall (4); site or file problems such as an
unreadable PDF, a server error, or a page that refused automated access (9). No attempt
was made to obtain these by other routes. Three of the unread records have abstracts that name another city or data
set beside Ames (Melbourne; Hyderabad; a set of five public benchmarks), so the finding that no included study tests
a second data set does not extend to them.

## Coding

Each included study was coded on the features below by reading its methods and results. The codes are in `audit.csv`.
As a check on the reading, each saved article text was searched for the terms that bear on each code; the article
texts are not redistributed with this package.

| Feature | Codes |
|---|---|
| Validation design | single random split; k-fold cross-validation; none (the model is fitted and scored on all rows); not reported |
| Resampling repeated | yes; no |
| Where preprocessing was fitted | inside a pipeline, on training rows only; on all rows before the split; no split; not reported |
| Uncertainty of model comparisons | statistical test or interval for a difference between models; spread across folds only; standard errors of coefficients only; none |
| Test beyond a random split | later period or second data set; competition leaderboard; none |
| Code | link to the code given; none |
| Metrics | every error or fit measure reported for the models |

Results (n = 17) are in `search_summary.json` and in Table 1 of the paper. With 0 of 17 studies testing a later period
or a second data set, the exact one-sided 95% upper bound for the share of comparable studies that do is
1 - 0.05^(1/17) = 16.2%.

## Limits

One reader screened and coded; no second coder checked the codes. Two databases were searched, and the Crossref query
was cut at 60 results. Twenty-seven of the 45 eligible records could not be read, and the 17 that could be read come
mostly from open-access proceedings and journals, which may differ from the paywalled ones. The codes describe what
each report states; a study that did something without reporting it is coded "not reported".

## Files

- `responses/` : the three API answers as received
- `parse_search.py` : merges and de-duplicates the records -> `search_records.json`
- `screen_search.py` : applies the title rules -> `screening.csv`, `retrieval_order.json`
- `audit_table.py` : holds the outcome for each of the 45 records and the codes of the 17 included studies; writes
  `audit.csv` and `search_summary.json`, the file from which the paper's Table 1 is filled

To repeat the tabulation: `python3 parse_search.py && python3 screen_search.py && python3 audit_table.py`. The three
scripts reproduce the five output files exactly from the saved answers.
