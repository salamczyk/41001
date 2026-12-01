"""Builds eda_crime_reporting.ipynb (run with the project venv; output path is argv[1])."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Exploratory analysis: likelihood that a crime is reported in Chicago (2001–2026)

**Data:** City of Chicago, *Crimes – 2001 to Present* (`ijzp-q8t2`), downloaded 2026-11-08 via `scripts/get_crimes.sh`
and converted to Parquet with `scripts/to_parquet.py`. Every row is a crime incident **reported** to CPD.

**Outcome (Y).** The data contains only reported crimes, so the share of *all* crimes that get reported is not observable
here (that needs a victimization survey such as the NCVS). What we can model is the **likelihood that a crime is reported
in a given place and time**:

> **Y = 1 if at least one crime is reported in a given police beat during a given hour, else 0.**

The unit of observation is a **beat-hour** (~275 active beats × ~9,400 days × 24 hours ≈ 64M cells). Y counts *all*
reported crimes regardless of arrest; arrest happens after the report, so it is not used as a same-period predictor
(only its lagged value is).

**Candidate Xs.** Time (hour, day of week, month, year), place (police district), and the beat's recent history
(reported crimes and arrest rate over the prior 28 days).

Sections: 1) data overview · 2) missing observations · 3) distributions of key variables · 4) constructing Y ·
5) which Xs look predictive (one at a time) · 6) multivariate check · 7) summary.
""")

code(r"""
import duckdb, numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.ticker as mtick
from pathlib import Path

PARQUET = Path('data/crimes_2001_present.parquet')
con = duckdb.connect()
con.sql(f"CREATE VIEW cr AS SELECT * FROM '{PARQUET}'")
q = lambda s: con.sql(s).df()

# Chart style: thin marks, recessive axes, one hue (blue) for single series, sequential blue for heatmaps.
BLUE, ORANGE, INK, INK2, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df'
SEQ = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
plt.rcParams.update({
    'figure.figsize': (9, 3.6), 'figure.dpi': 110, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlecolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.axisbelow': True, 'lines.linewidth': 2, 'font.size': 9,
})
pd.set_option('display.width', 140, 'display.max_columns', 30)

def hbar(df, label, value, title, fmt='{:,.0f}', xlabel=None, pct=False):
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(d) + 0.8))
    ax.barh(d[label].astype(str), d[value], color=BLUE, height=0.7)
    ax.grid(axis='y', visible=False)
    if pct: ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    for y, v in enumerate(d[value]):
        ax.text(v, y, ' ' + fmt.format(v), va='center', color=INK2, fontsize=8)
    ax.set_title(title); ax.set_xlabel(xlabel or '')
    ax.margins(x=0.12)
    plt.show()
""")

# ---------------------------------------------------------------- 1. overview
md("## 1. Data overview")
code(r"""
overview = q('''SELECT COUNT(*) AS rows, COUNT(DISTINCT id) AS unique_ids, MIN(date) AS first_incident,
                       MAX(date) AS last_incident, COUNT(DISTINCT beat) AS beats, COUNT(DISTINCT primary_type) AS crime_types
                FROM cr''')
display(overview)
display(q("DESCRIBE cr")[['column_name', 'column_type']].set_index('column_name').T)
""")

# ---------------------------------------------------------------- 2. missingness
md("""
## 2. Missing observations

Share of rows with a null value in each column, then the same by year for the columns that have meaningful gaps.
""")
code(r"""
cols = [c for c in q("DESCRIBE cr")['column_name']]
miss = q('SELECT ' + ', '.join(f'AVG(("{c}" IS NULL)::INT) AS "{c}"' for c in cols) + ' FROM cr').T
miss.columns = ['share_missing']
miss['rows_missing'] = (miss['share_missing'] * overview.loc[0, 'rows']).round().astype(int)
miss = miss.sort_values('share_missing', ascending=False)
display(miss.style.format({'share_missing': '{:.2%}', 'rows_missing': '{:,}'}))
""")
code(r"""
miss_year = q('''SELECT year,
        AVG((community_area IS NULL)::INT) AS community_area, AVG((ward IS NULL)::INT) AS ward,
        AVG((latitude IS NULL)::INT) AS latitude_longitude, AVG((location_description IS NULL)::INT) AS location_description
    FROM cr GROUP BY year ORDER BY year''').set_index('year')
display(miss_year.style.format('{:.1%}').background_gradient(cmap='Blues', vmin=0, vmax=1))
""")
code(r"""
# Hidden "missingness": placeholder timestamps. Exact-hour times and the 1st of the month are over-represented.
t = q('''SELECT strftime(date, '%H:%M') AS time_of_day, COUNT(*) AS n FROM cr GROUP BY 1 ORDER BY n DESC LIMIT 6''')
t['share'] = t['n'] / overview.loc[0, 'rows']
d = q('''SELECT day(date) AS day_of_month, COUNT(*) AS n FROM cr GROUP BY 1 ORDER BY 1''')
display(t.style.format({'n': '{:,}', 'share': '{:.2%}'}))
fig, ax = plt.subplots()
ax.bar(d['day_of_month'], d['n'], color=BLUE, width=0.75)
ax.set_title('Reported crimes by day of month: the 1st is inflated (date unknown → recorded as the 1st)')
ax.set_xlabel('Day of month'); ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f'{v/1e3:,.0f}k'))
ax.grid(axis='x', visible=False); plt.show()
""")
md("""
**Takeaways on missingness**

- `community_area` and `ward` are missing for ~7% of rows, almost entirely in **2001** (and part of 2002): those fields were
  not recorded before then. Analyses by community area or ward should start in 2002/2003, or use `beat`/`district`, which are complete.
- `latitude`/`longitude` (and `x/y_coordinate`) are missing for ~1.2% of rows, spread over all years; the city withholds
  coordinates for some sensitive offenses and fails to geocode others. Not random: missingness is concentrated in specific crime types.
- `beat` is never missing; `district` is missing for only 47 rows, so the beat-hour panel below loses essentially nothing.
- **Placeholder times/dates** are a quieter form of missingness: 12:00 AM, 12:00 PM and the 1st of the month are heaped,
  because unknown times/dates (common for theft and fraud) default to those values. That inflates the midnight and noon hours below.
""")

# ---------------------------------------------------------------- 3. distributions
md("## 3. Distributions of key variables (incident level)")
code(r"""
yr = q("SELECT year, COUNT(*) AS n, AVG(arrest::INT) AS arrest_rate FROM cr GROUP BY 1 ORDER BY 1")
fig, ax = plt.subplots()
ax.plot(yr['year'], yr['n'], color=BLUE, marker='o', markersize=4)
ax.set_title('Reported crimes per year (2026 is partial, through Oct 31)')
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f'{v/1e3:,.0f}k')); ax.set_ylim(0)
plt.show()
fig, ax = plt.subplots()
ax.plot(yr['year'], yr['arrest_rate'], color=BLUE, marker='o', markersize=4)
ax.set_title('Share of reported crimes with an arrest'); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0)); ax.set_ylim(0)
plt.show()
""")
code(r"""
types = q('''SELECT primary_type, COUNT(*) AS n, AVG(arrest::INT) AS arrest_rate FROM cr
             GROUP BY 1 ORDER BY n DESC''')
types['share'] = types['n'] / types['n'].sum()
top = types.head(15)
hbar(top, 'primary_type', 'share', 'Top 15 crime types (share of all reported crimes)', fmt='{:.1%}', pct=True)
print(f"{len(types)} crime types; top 5 = {types['share'].head(5).sum():.0%} of reports; top 15 = {top['share'].sum():.0%}")
""")
code(r"""
loc = q('''SELECT COALESCE(location_description, '(missing)') AS location_description, COUNT(*) AS n FROM cr
           GROUP BY 1 ORDER BY n DESC''')
loc['share'] = loc['n'] / loc['n'].sum()
hbar(loc.head(15), 'location_description', 'share', 'Top 15 location types', fmt='{:.1%}', pct=True)
print(f"{len(loc)} distinct location descriptions (many are spelling variants of the same place)")
""")
code(r"""
flags = q('''SELECT AVG(arrest::INT) AS arrest, AVG(domestic::INT) AS domestic FROM cr''')
display(flags.style.format('{:.1%}'))
""")
code(r"""
hr = q("SELECT hour(date) AS hour, COUNT(*) AS n FROM cr GROUP BY 1 ORDER BY 1")
dow = q("SELECT isodow(date) AS dow, COUNT(*) AS n FROM cr GROUP BY 1 ORDER BY 1")
mon = q("SELECT month(date) AS month, COUNT(*) AS n FROM cr WHERE year < 2026 GROUP BY 1 ORDER BY 1")
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
axs[0].bar(hr['hour'], hr['n'] / hr['n'].sum(), color=BLUE, width=0.75); axs[0].set_title('By hour of day'); axs[0].set_xticks(range(0, 24, 3))
axs[1].bar(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], dow['n'] / dow['n'].sum(), color=BLUE, width=0.7); axs[1].set_title('By day of week')
axs[2].bar(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], mon['n'] / mon['n'].sum(), color=BLUE, width=0.7); axs[2].set_title('By month (2001–2025)'); axs[2].tick_params(axis='x', labelsize=7.5)
for a in axs: a.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0)); a.grid(axis='x', visible=False)
plt.tight_layout(); plt.show()
""")
code(r"""
dist = q('''SELECT district, COUNT(*) AS n FROM cr WHERE district IS NOT NULL GROUP BY 1 HAVING COUNT(*) > 1000 ORDER BY n DESC''')
dist['share'] = dist['n'] / dist['n'].sum()
hbar(dist, 'district', 'share', 'Reported crimes by police district (districts with >1,000 records)', fmt='{:.1%}', pct=True)
""")
md("""
**Takeaways on distributions**

- **Volume fell by more than half**: ~486k reports in 2001 → ~210k in 2021, a modest rebound to ~260k in 2023–24.
- **Arrest share fell** from ~30% (2001–07) to ~12% (2022) — so "crimes ending in arrest" and "crimes reported" diverge sharply over time.
- **Highly concentrated by type**: theft and battery alone are ~40% of reports; the top 5 types are ~2/3.
- **Location**: street, residence and apartment dominate; the field has many near-duplicate spellings and would need recoding before modeling.
- **Time**: a clear daily cycle (trough 4–6 AM, rise through the afternoon/evening), with heaping at midnight and noon from placeholder times;
  modest weekday and seasonal variation (summer peak, February trough — February is also short).
- **Place**: districts differ by up to ~4× in volume (6.7% vs. 1.8% of reports); a few non-standard district codes contain only a handful of records.
""")

# ---------------------------------------------------------------- 4. build Y
md("""
## 4. Constructing Y on a beat-hour panel

1. **Active beat-days.** Beat boundaries were redrawn (notably the 2012 consolidation), so a beat is only "at risk" between the
   first and last day it appears in the data. Every day in that span is a row, including days with zero reports.
2. **Reporting lag.** The last 7 days before the final record are dropped, since recent incidents are still being entered.
3. **Hours.** Each beat-day expands to 24 beat-hours; Y = 1 if any crime was reported in that beat and hour.
4. **Lagged features** (per beat, computed on the zero-filled daily series): reported crimes in the prior 28 days, and the
   share of those that ended in an arrest. These use only information available before the day in question.
5. **District** of a beat = its most common district code.
6. **Stray beat codes dropped:** 6 codes averaging < 0.5 reports/day over their span (typos, the airport-area beats 1650–1655, special code 6100) — 6,307 records, 0.07%.
""")
code(r"""
con.sql('''
CREATE OR REPLACE TABLE bounds AS
SELECT DATE '2001-01-01' AS start_day, (MAX(date)::DATE - 7) AS end_day FROM cr;

CREATE OR REPLACE TABLE beat_info AS
SELECT beat, MIN(date)::DATE AS first_day, MAX(date)::DATE AS last_day,
       MODE(district) AS district
FROM cr GROUP BY beat
-- drop stray / special beat codes: < 0.5 reports per day over their active span (6 codes, ~0.07% of records)
HAVING COUNT(*) / (date_diff('day', MIN(date)::DATE, MAX(date)::DATE) + 1.0) >= 0.5;

CREATE OR REPLACE TABLE beat_day AS
WITH grid AS (
    SELECT b.beat, b.district, d.day::DATE AS day
    FROM beat_info b, bounds,
         LATERAL (SELECT UNNEST(generate_series(GREATEST(b.first_day, bounds.start_day)::TIMESTAMP,
                                                LEAST(b.last_day, bounds.end_day)::TIMESTAMP, INTERVAL 1 DAY)) AS day) d
),
daily AS (
    SELECT beat, date::DATE AS day, COUNT(*) AS n, SUM(arrest::INT) AS n_arrest FROM cr GROUP BY 1, 2
)
SELECT g.beat, g.district, g.day, COALESCE(n, 0) AS n_day, COALESCE(n_arrest, 0) AS n_arrest_day,
       SUM(COALESCE(n, 0)) OVER w AS lag28_n,
       SUM(COALESCE(n_arrest, 0)) OVER w AS lag28_arrests,
       ROW_NUMBER() OVER (PARTITION BY g.beat ORDER BY g.day) AS day_index
FROM grid g LEFT JOIN daily USING (beat, day)
WINDOW w AS (PARTITION BY g.beat ORDER BY g.day ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING);

-- positive beat-hours
CREATE OR REPLACE TABLE pos AS
SELECT DISTINCT beat, date::DATE AS day, hour(date) AS hour FROM cr, bounds
WHERE date::DATE <= bounds.end_day AND beat IN (SELECT beat FROM beat_info);
''')
summary = q('''
SELECT (SELECT COUNT(*) FROM beat_day) AS beat_days,
       (SELECT COUNT(*) FROM beat_day) * 24 AS beat_hours,
       (SELECT COUNT(*) FROM pos) AS beat_hours_with_report,
       (SELECT COUNT(DISTINCT beat) FROM beat_day) AS beats,
       (SELECT end_day FROM bounds) AS panel_end
''')
summary['P(Y=1)'] = summary['beat_hours_with_report'] / summary['beat_hours']
display(summary.style.format({'beat_days': '{:,}', 'beat_hours': '{:,}', 'beat_hours_with_report': '{:,}', 'P(Y=1)': '{:.2%}'}))
print('Share of beat-days with no report at all:', f"{q('SELECT AVG((n_day = 0)::INT) AS z FROM beat_day').iloc[0,0]:.1%}")
""")
md("""
Distribution of Y's underlying count. Y is binary, but it helps to see how many reports a beat typically gets in a day.
""")
code(r"""
cnt = q('''SELECT LEAST(n_day, 15) AS n_day, COUNT(*) AS beat_days FROM beat_day GROUP BY 1 ORDER BY 1''')
fig, ax = plt.subplots()
ax.bar(cnt['n_day'], cnt['beat_days'] / cnt['beat_days'].sum(), color=BLUE, width=0.75)
ax.set_xticks(range(16)); ax.set_xticklabels([*map(str, range(15)), '15+'])
ax.set_title('Reported crimes per beat-day'); ax.set_xlabel('Reports in the beat that day')
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0)); ax.grid(axis='x', visible=False); plt.show()
""")

# ---------------------------------------------------------------- 5. univariate
md("""
## 5. Do the Xs look predictive of Y? (one at a time)

For each X we show **P(Y = 1)** within each of its values. Because the panel is ~64M cells, these rates are computed exactly
in SQL: positives come from `pos`, and the denominator is (number of beat-days in the group) × (hours in the group).

To put the Xs on a common scale we also report a **single-variable AUC**: score each beat-hour by the P(Y=1) of its X-group,
and ask how well that score separates hours with a report from hours without (0.5 = no information, 1.0 = perfect).
With millions of cells per group, in-sample vs out-of-sample makes no practical difference for these group-mean scores.
""")
code(r"""
def auc_from_groups(df, pos='pos', tot='tot'):
    # AUC of a score that is constant within groups, from grouped positives/totals (ties count half).
    d = df.assign(neg=df[tot] - df[pos], rate=df[pos] / df[tot]).sort_values('rate')
    P, N = d[pos].sum(), d['neg'].sum()
    neg_below = d['neg'].cumsum() - d['neg']
    return float(((d[pos] * (neg_below + 0.5 * d['neg'])).sum()) / (P * N))

def rate_by(expr_day, name, hour_level=False):
    # P(Y=1) by an X defined on the beat-day (expr_day) or on the hour (hour_level=True).
    if hour_level:
        tot = q('SELECT COUNT(*) AS bd FROM beat_day').iloc[0, 0]
        g = q('SELECT hour AS x, COUNT(*) AS pos FROM pos GROUP BY 1 ORDER BY 1'); g['tot'] = tot
    else:
        g = q(f'''WITH t AS (SELECT {expr_day} AS x, COUNT(*) * 24 AS tot FROM beat_day bd GROUP BY 1),
                       p AS (SELECT {expr_day} AS x, COUNT(*) AS pos FROM pos JOIN beat_day bd USING (beat, day) GROUP BY 1)
                  SELECT t.x, COALESCE(p.pos, 0) AS pos, t.tot FROM t LEFT JOIN p USING (x) ORDER BY t.x''')
    g['p'] = g['pos'] / g['tot']
    return g.rename(columns={'x': name})

R = {
    'hour':        rate_by(None, 'hour', hour_level=True),
    'day_of_week': rate_by('isodow(bd.day)', 'day_of_week'),
    'month':       rate_by('month(bd.day)', 'month'),
    'year':        rate_by('year(bd.day)', 'year'),
    'district':    rate_by('bd.district', 'district'),
    'beat':        rate_by('bd.beat', 'beat'),
}
""")
code(r"""
# Lagged features: bin on the beat-day table, then attach to positives. Deciles are computed once and stored.
con.sql('''
CREATE OR REPLACE TABLE beat_day_f AS
SELECT *, NTILE(10) OVER (ORDER BY lag28_n) AS lag_n_decile,
       CASE WHEN lag28_n >= 5 THEN LEAST(FLOOR(lag28_arrests / lag28_n * 10), 9) END AS lag_arrest_bin
FROM beat_day WHERE day_index > 28  -- full 28-day history available
''')
def rate_by_f(col, name):
    g = q(f'''WITH t AS (SELECT {col} AS x, COUNT(*) * 24 AS tot FROM beat_day_f GROUP BY 1),
                   p AS (SELECT f.{col} AS x, COUNT(*) AS pos FROM pos JOIN beat_day_f f USING (beat, day) GROUP BY 1)
              SELECT t.x, COALESCE(p.pos, 0) AS pos, t.tot FROM t LEFT JOIN p USING (x) WHERE t.x IS NOT NULL ORDER BY t.x''')
    g['p'] = g['pos'] / g['tot']; return g.rename(columns={'x': name})

R['prior_28d_reports'] = rate_by_f('lag_n_decile', 'decile')
R['prior_28d_arrest_rate'] = rate_by_f('lag_arrest_bin', 'arrest_rate_bin')
lag_edges = q('SELECT lag_n_decile AS decile, MIN(lag28_n) AS lo, MAX(lag28_n) AS hi FROM beat_day_f GROUP BY 1 ORDER BY 1')

auc = pd.DataFrame({'X': list(R), 'groups': [len(v) for v in R.values()],
                    'AUC (alone)': [auc_from_groups(v) for v in R.values()],
                    'min P(Y)': [v['p'].min() for v in R.values()], 'max P(Y)': [v['p'].max() for v in R.values()]})
auc = auc.sort_values('AUC (alone)', ascending=False).reset_index(drop=True)
display(auc.style.format({'AUC (alone)': '{:.3f}', 'min P(Y)': '{:.1%}', 'max P(Y)': '{:.1%}'}).bar(subset=['AUC (alone)'], color='#9ec5f4', vmin=0.5, vmax=0.8))
""")
code(r"""
fig, axs = plt.subplots(2, 3, figsize=(13, 6.4))
pct = mtick.PercentFormatter(1.0, decimals=None)
a = axs[0, 0]; d = R['hour']; a.plot(d['hour'], d['p'], color=BLUE, marker='o', markersize=3.5); a.set_title('Hour of day'); a.set_xticks(range(0, 24, 3))
a = axs[0, 1]; d = R['day_of_week']; a.bar(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], d['p'], color=BLUE, width=0.7); a.set_title('Day of week')
a = axs[0, 2]; d = R['month']; a.bar(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], d['p'], color=BLUE, width=0.7); a.set_title('Month'); a.tick_params(axis='x', labelsize=7.5)
a = axs[1, 0]; d = R['year']; a.plot(d['year'], d['p'], color=BLUE, marker='o', markersize=3.5); a.set_title('Year')
a = axs[1, 1]; d = R['prior_28d_reports'].merge(lag_edges, on='decile')
a.bar(d['decile'].astype(str), d['p'], color=BLUE, width=0.7); a.set_title("Beat's reports in prior 28 days (decile)")
a.set_xticks(range(10)); a.set_xticklabels([f"{int(l)}–{int(h)}" for l, h in zip(d['lo'], d['hi'])], rotation=45, ha='right', fontsize=7.5)
a = axs[1, 2]; d = R['prior_28d_arrest_rate']; a.bar([f"{int(b)*10}–{int(b)*10+10}%" for b in d['arrest_rate_bin']], d['p'], color=BLUE, width=0.7)
a.set_title("Beat's prior-28-day arrest rate"); a.tick_params(axis='x', rotation=45, labelsize=7.5)
for a in axs.flat: a.yaxis.set_major_formatter(pct); a.set_ylim(0)
for a in axs.flat[1:3]: a.grid(axis='x', visible=False)
fig.suptitle('P(at least one crime reported in a beat-hour), by each X', x=0.01, ha='left', fontweight='bold', fontsize=12)
plt.tight_layout(); plt.show()
""")
code(r"""
d = R['district'].query('tot > 24 * 3000').sort_values('p', ascending=False)
hbar(d, 'district', 'p', 'P(Y=1) by police district', fmt='{:.1%}', pct=True)
b = R['beat'].query('tot > 24 * 365')
print(f"Across {len(b)} beats, P(Y=1) ranges from {b['p'].min():.1%} to {b['p'].max():.1%} "
      f"(10th–90th percentile: {b['p'].quantile(.1):.1%}–{b['p'].quantile(.9):.1%})")
""")
code(r"""
# Interaction: hour × day of week (weekend nights stand out).
hd = q('''SELECT isodow(day) AS dow, hour, COUNT(*) AS pos FROM pos GROUP BY 1, 2''')
den = q('SELECT isodow(day) AS dow, COUNT(*) AS bd FROM beat_day GROUP BY 1')
hd = hd.merge(den, on='dow'); hd['p'] = hd['pos'] / hd['bd']
M = hd.pivot(index='dow', columns='hour', values='p')
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('seq_blue', SEQ)
fig, ax = plt.subplots(figsize=(11, 3.2))
im = ax.imshow(M.values, aspect='auto', cmap=cmap)
ax.set_yticks(range(7)); ax.set_yticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun']); ax.set_xticks(range(24)); ax.grid(False)
ax.set_xlabel('Hour of day'); ax.set_title('P(Y=1) by day of week × hour')
cb = fig.colorbar(im, ax=ax, format=pct, fraction=0.025); cb.outline.set_visible(False); plt.show()
""")

# ---------------------------------------------------------------- 6. multivariate
md("""
## 6. Multivariate check: logistic regression on a sample of beat-hours

The single-variable AUCs can overlap (e.g., high-crime beats are also the beats with many prior-28-day reports). A quick
logistic regression shows how much each block adds when the others are included.

- **Sample:** 60,000 random beat-days from 2002–2022 (training) and 30,000 from 2024–2026 (test), each expanded to 24 hours.
  Training and test are separated in time, so the test mimics predicting the future.
- **Features:** hour, day of week, month, district (one-hot); log(1 + prior-28-day reports); prior-28-day arrest rate; year (linear).
- This is an EDA check, not a final model: no tuning, no beat fixed effects, no interactions.
""")
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

def sample(lo, hi, n, seed):
    return q(f'''
    WITH s AS (SELECT * FROM beat_day_f WHERE day BETWEEN DATE '{lo}' AND DATE '{hi}'
               ORDER BY hash(beat, day, {seed}) LIMIT {n})  -- deterministic pseudo-random sample
    SELECT s.beat, s.district, s.day, h.hour, isodow(s.day) AS dow, month(s.day) AS month, year(s.day) AS year,
           s.lag28_n, LN(1 + s.lag28_n) AS log_lag_n,
           CASE WHEN s.lag28_n > 0 THEN s.lag28_arrests / s.lag28_n ELSE 0 END AS lag_arrest_rate,
           (p.beat IS NOT NULL)::INT AS y
    FROM s CROSS JOIN (SELECT UNNEST(range(24)) AS hour) h
    LEFT JOIN pos p ON p.beat = s.beat AND p.day = s.day AND p.hour = h.hour
    ORDER BY s.beat, s.day, h.hour''')

train = sample('2002-01-01', '2022-12-31', 60_000, 1)
test = sample('2024-01-01', '2026-12-31', 30_000, 2)
print(f'train {len(train):,} beat-hours (P(Y)={train.y.mean():.1%}) | test {len(test):,} (P(Y)={test.y.mean():.1%})')

blocks = {
    'time (hour, dow, month)':        (['hour', 'dow', 'month'], []),
    'place (district)':               (['district'], []),
    'beat history (prior 28 days)':   ([], ['log_lag_n', 'lag_arrest_rate']),
    'year trend':                     ([], ['year']),
}
def fit(cat, num):
    pre = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), cat)] * bool(cat) +
                            [('num', StandardScaler(), num)] * bool(num))
    m = make_pipeline(pre, LogisticRegression(max_iter=2000))
    m.fit(train[cat + num], train.y)
    p = m.predict_proba(test[cat + num])[:, 1]
    return roc_auc_score(test.y, p), log_loss(test.y, p), p.mean()

rows = []
for name, (cat, num) in blocks.items():
    rows.append(('only ' + name, *fit(cat, num)))
all_cat = sum((v[0] for v in blocks.values()), []); all_num = sum((v[1] for v in blocks.values()), [])
full_auc = fit(all_cat, all_num)
rows.append(('ALL features', *full_auc))
for name, (cat, num) in blocks.items():
    rows.append(('all except ' + name, *fit([c for c in all_cat if c not in cat], [c for c in all_num if c not in num])))
res = pd.DataFrame(rows, columns=['model', 'test AUC', 'test log-loss', 'mean predicted P'])
res['AUC lost when dropped'] = np.where(res.model.str.startswith('all except'), full_auc[0] - res['test AUC'], np.nan)
display(res.style.format({'test AUC': '{:.3f}', 'test log-loss': '{:.4f}', 'mean predicted P': '{:.1%}', 'AUC lost when dropped': '{:+.3f}'}, na_rep=''))
print(f'Actual P(Y) in test: {test.y.mean():.1%}')
""")
md("""
## 7. Regression models (SLR and MLR)

Y is binary, so these are **linear probability models**: OLS on a 0/1 outcome, where each coefficient is the change in
P(at least one report in the beat-hour), reported in **percentage points (pp)**. Coefficients are easy to read this way, but
fitted values can fall outside 0–1 and the errors are heteroskedastic by construction, so standard errors are
**clustered by beat** (hours within a beat are correlated, so ordinary OLS standard errors would be far too small).

**Data:** the 2002–2022 training sample from section 6 (60,000 random beat-days × 24 hours = 1.44M beat-hours, 300 beats).

- **SLR:** Y ~ prior-28-day reports per day (the beat's average daily reports over the previous 4 weeks).
- **MLR:** adds the prior-28-day arrest rate, time of day (six 4-hour blocks, reference = 4–8 AM), weekend, season
  (reference = winter), and a linear year trend (centered at 2010).
- **MLR + district:** adds 21 district dummies, to test whether place matters beyond the beat's recent volume.
""")
code(r'''
import statsmodels.formula.api as smf

m = train.copy()
m['y_pp'] = 100 * m['y']                                  # outcome in percentage points
m['lag_per_day'] = m['lag28_n'] / 28                      # beat's avg daily reports, prior 28 days
m['lag_arrest_rate_10'] = 10 * m['lag_arrest_rate']       # per 10-percentage-point change in arrest share
blocks4 = ['12-4am', '4-8am', '8am-12pm', '12-4pm', '4-8pm', '8pm-12am']
m['time_block'] = pd.Categorical([blocks4[h // 4] for h in m['hour']], categories=blocks4)
m['weekend'] = m['dow'].isin([6, 7]).astype(int)
m['season'] = pd.Categorical(m['month'].map({12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring', 5: 'spring',
                                             6: 'summer', 7: 'summer', 8: 'summer', 9: 'fall', 10: 'fall', 11: 'fall'}),
                             categories=['winter', 'spring', 'summer', 'fall'])
m['year_c'] = m['year'] - 2010
groups = m['beat'].astype('category').cat.codes
cl = dict(cov_type='cluster', cov_kwds={'groups': groups})

slr = smf.ols('y_pp ~ lag_per_day', data=m).fit(**cl)
f_mlr = ("y_pp ~ lag_per_day + lag_arrest_rate_10 + C(time_block, Treatment('4-8am')) + weekend"
         " + C(season, Treatment('winter')) + year_c")
mlr = smf.ols(f_mlr, data=m).fit(**cl)
mlr_d = smf.ols(f_mlr + " + C(district, Treatment('020'))", data=m).fit(**cl)   # reference: District 20 (Lincoln)
print(slr.summary(slim=True))
''')
code(r'''
print(mlr.summary(slim=True))
''')
code(r'''
def tidy(res, name):
    ci = res.conf_int()
    t = pd.DataFrame({'coef (pp)': res.params, 'cluster SE': res.bse, 't': res.tvalues, 'p-value': res.pvalues,
                      '95% CI low': ci[0], '95% CI high': ci[1]})
    t.index = (t.index.str.replace(r"C\(time_block, Treatment\('4-8am'\)\)\[T\.(.*)\]", r'time: \1 (vs 4-8am)', regex=True)
                      .str.replace(r"C\(season, Treatment\('winter'\)\)\[T\.(.*)\]", r'season: \1 (vs winter)', regex=True))
    t['sig.'] = pd.cut(t['p-value'], [-1, 0.001, 0.01, 0.05, 0.1, 1], labels=['***', '**', '*', '.', ''])
    return t

fmt = {'coef (pp)': '{:.3f}', 'cluster SE': '{:.3f}', 't': '{:.1f}', 'p-value': '{:.2g}', '95% CI low': '{:.3f}', '95% CI high': '{:.3f}'}
print('SLR'); display(tidy(slr, 'SLR').style.format(fmt))
print('MLR'); display(tidy(mlr, 'MLR').style.format(fmt))

# Joint (Wald) tests, using the clustered covariance
def joint(res, prefix):
    names = [n for n in res.params.index if n.startswith(prefix)]
    R = np.zeros((len(names), len(res.params)))
    for i, n in enumerate(names): R[i, list(res.params.index).index(n)] = 1
    w = res.wald_test(R, scalar=True, use_f=True)
    return len(names), float(w.statistic), float(w.pvalue)

jt = pd.DataFrame([('time of day (5 dummies)', *joint(mlr, 'C(time_block')),
                   ('season (3 dummies)', *joint(mlr, 'C(season')),
                   ('district, added to MLR (21 dummies)', *joint(mlr_d, 'C(district'))],
                  columns=['block', 'df', 'F', 'p-value'])
display(jt.style.format({'F': '{:.1f}', 'p-value': '{:.2g}'}))

fitstats = pd.DataFrame({
    'model': ['SLR', 'MLR', 'MLR + district'],
    'n': [int(r.nobs) for r in (slr, mlr, mlr_d)],
    'k (slopes)': [int(r.df_model) for r in (slr, mlr, mlr_d)],
    'R²': [r.rsquared for r in (slr, mlr, mlr_d)],
    'adj. R²': [r.rsquared_adj for r in (slr, mlr, mlr_d)],
})
display(fitstats.style.format({'n': '{:,}', 'R²': '{:.4f}', 'adj. R²': '{:.4f}'}))
print(f'fitted values outside [0, 100] pp: {((mlr.fittedvalues < 0) | (mlr.fittedvalues > 100)).mean():.2%} of beat-hours')
''')
md("""
### District effects in the MLR

Coefficients on the district dummies from the **MLR + district** model. The reference is **District 20 (Lincoln)**, which has the
lowest raw P(Y). Each coefficient is the difference in P(at least one report in a beat-hour), in pp, between a beat in that
district and a Lincoln beat **with the same recent report volume, time of day, weekend, season and year**. For comparison, the raw
(unadjusted) P(Y) for each district from section 5 is shown alongside.
""")
code(r'''
DISTRICT_NAMES = {'001': 'Central', '002': 'Wentworth', '003': 'Grand Crossing', '004': 'South Chicago', '005': 'Calumet',
                  '006': 'Gresham', '007': 'Englewood', '008': 'Chicago Lawn', '009': 'Deering', '010': 'Ogden',
                  '011': 'Harrison', '012': 'Near West', '014': 'Shakespeare', '015': 'Austin', '016': 'Jefferson Park',
                  '017': 'Albany Park', '018': 'Near North', '019': 'Town Hall', '020': 'Lincoln', '022': 'Morgan Park',
                  '024': 'Rogers Park', '025': 'Grand Central'}
pat = r"C\(district, Treatment\('020'\)\)\[T\.(\d+)\]"
dd = tidy(mlr_d, '')
dd = dd[dd.index.str.match(pat)].copy()
dd.insert(0, 'district', dd.index.str.extract(pat, expand=False))
dd.insert(1, 'name', dd['district'].map(DISTRICT_NAMES))
raw = R['district'].set_index('district')['p'] * 100
dd['raw P(Y) %'] = dd['district'].map(raw)
dd = dd.sort_values('coef (pp)', ascending=False).reset_index(drop=True)
print(f"Reference: District 20 (Lincoln), raw P(Y) = {raw['020']:.1f}%")
display(dd[['district', 'name', 'coef (pp)', 'cluster SE', 't', 'p-value', '95% CI low', '95% CI high', 'sig.', 'raw P(Y) %']]
        .style.format({**fmt, 'raw P(Y) %': '{:.1f}'}))
print(f"Significant at 5%: {(dd['p-value'] < 0.05).sum()} of {len(dd)} districts; "
      f"positive: {(dd['coef (pp)'] > 0).sum()}, negative: {(dd['coef (pp)'] < 0).sum()}")
c_lag = mlr_d.params['lag_per_day']
print(f"For scale: lag_per_day coefficient in this model = {c_lag:.2f} pp per extra daily report")

d = dd.iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 0.3 * len(d) + 1))
y = np.arange(len(d))
ax.errorbar(d['coef (pp)'], y, xerr=[d['coef (pp)'] - d['95% CI low'], d['95% CI high'] - d['coef (pp)']],
            fmt='o', color=BLUE, ecolor='#86b6ef', elinewidth=2, capsize=0, markersize=5)
ax.axvline(0, color=INK2, linewidth=1)
ax.set_yticks(y); ax.set_yticklabels([f"{a} {b}" for a, b in zip(d['district'], d['name'])])
ax.grid(axis='y', visible=False)
ax.set_xlabel('Difference in P(Y=1) vs. District 20 Lincoln, pp (95% CI, cluster-robust)')
ax.set_title('District effects, holding recent beat volume, time, season and year fixed')
plt.show()
''')

md("""
**Interpretation of district effects.**
- Districts are **jointly significant** (F = 6.4 on 21 df, p < 0.001). Individually, 16 of 21 differ from Lincoln at the 5% level,
  and **all 21 point estimates are positive**: once recent volume and time are held fixed, Lincoln (the North Side's lowest-report
  district) is still the lowest.
- The adjusted gaps are **small**: at most **+1.8 pp** (South Chicago), then Gresham (+1.6), Austin (+1.3), Chicago Lawn (+1.3),
  Calumet (+1.2) and Grand Crossing (+1.2). Compare the raw gaps: those districts sit at 14–16% vs. Lincoln's 7.2%, a 7–9 pp
  difference. **Most of the raw difference between districts is explained by their recent report volume**; what's left is about
  1–2 pp, the equivalent of roughly half an extra report per day in the beat.
- **Not significantly different from Lincoln:** Central (+0.07, p = 0.78), Town Hall (+0.15), Near West (+0.28), Jefferson Park
  (+0.31) and Wentworth (+0.31). Central is the notable case: its raw rate is 11.9%, but that is fully explained by its recent volume.
- Practically, adding all 21 district dummies raises R² only from 0.0410 to 0.0411. District is statistically significant but adds
  very little predictive power beyond the beat's recent volume.
""")

code(r'''
# Robustness: same MLR as a logit (average marginal effects, in pp), to check the LPM isn't misleading.
logit = smf.logit(f_mlr.replace('y_pp', 'y'), data=m).fit(disp=0, **cl)
ame = logit.get_margeff(at='overall').summary_frame()
ame = ame.rename(columns={'dy/dx': 'AME', 'Std. Err.': 'SE', 'Pr(>|z|)': 'p-value'})[['AME', 'SE', 'p-value']] * [100, 100, 1]
ame.index = tidy(mlr, '').index[1:]
cmp = ame.join(tidy(mlr, '')[['coef (pp)']].rename(columns={'coef (pp)': 'LPM coef (pp)'}))
display(cmp.style.format({'AME': '{:.3f}', 'SE': '{:.3f}', 'p-value': '{:.2g}', 'LPM coef (pp)': '{:.3f}'}))
''')
md("""
**Interpretation and statistical significance** (cluster-robust SEs, 300 beat clusters, n = 1.44M beat-hours)

- **SLR.** Each additional reported crime per day in the beat over the previous 4 weeks raises the probability of a report in a
  given hour by **3.17 pp** (SE 0.026, t = 121, p < 0.001; 95% CI 3.12–3.23). The intercept (1.8%) is the predicted probability
  for a beat with no recent reports. R² = 0.028.
- **MLR.** The lag effect barely changes (3.11 pp, p < 0.001), so it isn't standing in for time of day or season.
  - **Time of day** is the largest effect: compared with 4–8 AM, P rises by 4.8 pp (12–4 AM) to **10.2 pp (4–8 PM)**; all p < 0.001
    (joint F = 377 on 5 df).
  - **Season:** spring +0.50 pp and summer +0.33 pp vs. winter (p < 0.001); **fall is not significant** (−0.10 pp, p = 0.21). The
    seasonal effect is much smaller than in the raw rates because the prior-28-day count already tracks the season.
  - **Weekend:** −0.28 pp (p = 0.002), averaged over all hours. Weekend late nights are higher (section 5) but weekend daytime is lower.
  - **Year:** −0.03 pp per year (p < 0.001). Small, because most of the long-run decline is already captured by the beat's recent volume.
  - **Prior arrest rate:** +0.08 pp per 10-pp higher arrest share, p = 0.02, but **not robust**. An earlier (non-reproducible) random
    sample gave p = 0.17, and section 5 shows the relationship isn't linear. Treat it as weak evidence at most.
- **Statistical vs. practical significance.** With 1.44M observations almost every coefficient has p < 0.001, so significance alone
  says little. Effect sizes are more informative: time of day (≈10 pp) and recent beat volume (≈3 pp per daily report) matter;
  season, weekend and year are statistically detectable but small (< 0.5 pp).
- **Fit.** R² ≈ 0.04 is typical for a rare, hour-level 0/1 outcome. Whether any crime is reported in a specific hour is mostly
  unpredictable even though the predictors shift its probability substantially.
- **Model checks.** 2.6% of fitted values fall outside 0–100%, a known limitation of the linear probability model. A logit with the
  same predictors gives the same signs and similar average marginal effects; the year trend becomes insignificant (p = 0.19) and the
  arrest-rate effect becomes clearer (p < 0.001), so those two results depend on the model and should be stated cautiously.
""")

md("## 8. Summary")
code(r"""
best = auc.iloc[0]
print('Panel:', f"{summary.loc[0,'beat_hours']:,} beat-hours; P(Y=1) = {summary.loc[0,'P(Y=1)']:.1%}")
print('Single-variable AUC ranking:'); print(auc[['X', 'AUC (alone)']].to_string(index=False, float_format='{:.3f}'.format))
print('\nMultivariate (test, 2024–26):'); print(res[['model', 'test AUC']].to_string(index=False, float_format='{:.3f}'.format))
""")
md("""
**Distributions.** Reports are concentrated in a few types: theft (21%), battery (18%), criminal damage (11%), narcotics (9%) and
assault (7%) make up two-thirds of all reports. Most happen on the street (26%), in a residence (16%) or in an apartment (12%). Yearly
volume fell from ~486k in 2001 to ~210k in 2021, then rose a little. The share ending in arrest fell from ~30% to 12–16%.

**Missing observations.**
- `community_area` and `ward` (~7% of rows) are missing for **99% of 2001** and **27% of 2002**, and are essentially complete afterwards.
- Coordinates are missing for ~1.2% of rows, **not at random**: 8% for offenses involving children, 7% for sex offenses, 6% for
  deceptive practice, versus ~1% for theft. The city withholds or can't geocode these locations.
- `beat` is never missing and `district` is missing for 47 rows, so the beat-hour panel is essentially complete.
- **Heaped times and dates**: 12:00 AM, 12:00 PM and the 1st of the month are over-represented because unknown times and dates default
  to those values. This creates the spikes at midnight and noon in the hour-of-day chart.

**Y.** In 64.1M beat-hours (300 beats, Jan 2001 to Oct 24, 2026), at least one crime was reported in **12.0%**. Over a whole day,
11.4% of beat-days have no report at all.

**Do the Xs look predictive of Y?** Yes, but each one only modestly. Together they give a test AUC of about **0.64**, so they shift
the probability a lot without making any single beat-hour predictable.
- **The beat's recent volume is the strongest single X** (AUC 0.64). P(Y) rises steadily from 4% in the quietest decile of prior-28-day
  reports to 23% in the busiest. Dropping it costs the most AUC in the multivariate model (−0.04).
- **Hour of day** (AUC 0.60) is the strongest time variable: P(Y) is 4% at 5 AM versus 15–16% from mid-afternoon to evening. It is
  independent of place and adds about +0.037 AUC on top of everything else.
- **Place** (beat AUC 0.61, district 0.57) shows big differences (districts range from 7% to 16%). Almost all of that is already in
  the beat's recent volume, so district adds nothing once prior-28-day reports are in the model.
- **Year** (AUC 0.57): P(Y) halved from 17% (2001) to 8% (2020–21), tracking the decline in reported crime. As a linear trend it
  over-extrapolates the decline into 2024–26 (predicted 7.6% vs. actual 9.4%), so it adds nothing out of sample.
- **Month** (0.52) shows a mild summer peak (Jul 13% vs. Feb 11%). **Day of week** (0.51) carries almost no information on its own,
  but it interacts with hour: weekend late nights (Sat/Sun, 12–3 AM) run well above weekday late nights.
- **Prior-28-day arrest rate** (0.56) is non-monotonic: P(Y) rises up to a 50–80% arrest share, then drops. It mostly proxies for
  the beat's crime mix (beats heavy in narcotics or trespass have high arrest shares) rather than any deterrent effect.

**Caveats / next steps.** (1) Y measures *reported* crime, so changes in reporting or policing move Y even when underlying crime doesn't.
(2) Beat boundaries were redrawn in 2012; the active-span rule avoids false zeros from retired beats, but beats aren't perfectly
comparable across the break. (3) Heaped midnight/noon times inflate those hours. As a robustness check, drop exact-hour placeholder
records or model 4-hour blocks. (4) Possible extensions: crime-type-specific Ys (violent vs. property), beat fixed effects,
hour × weekday interactions, and a non-linear model (e.g., gradient boosting).
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, sys.argv[1])
print('wrote', sys.argv[1])
