import micropip
await micropip.install(["fiqua==0.6.0", "numanlib==0.6.0", "holidays==0.109", "plotly==7.2.0", "narwhals==2.30.0"], deps=False)

# The store slice is fetched with `requests`; patching routes it through the
# browser's own XMLHttpRequest, the only network access Pyodide has.
import pyodide_http

pyodide_http.patch_all()

import gzip
import tempfile
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import requests

# Browsers refuse to let a page set these two headers, and log an error for
# every request that tries to; `requests` sends both by default.
_DEFAULT_HEADERS = requests.utils.default_headers()
for _name in ("Accept-Encoding", "Connection"):
    del _DEFAULT_HEADERS[_name]
requests.sessions.default_headers = lambda: _DEFAULT_HEADERS.copy()

from fiqua.calculation import CalculationRunner
from fiqua.core import CurveId, CurveRequest, Interpolator, ParYieldCurve, Tenor, TermStructure, TermsOf
from fiqua.market import (
    TREASURY_CMT_TENORS,
    US_TREASURY,
    BondId,
    BondIdType,
    BondList,
    BondListEntry,
    BondListId,
    BondQuote,
    BondTerms,
    BondType,
    DataProviderRegistry,
    DummyMarketDataProvider,
    FetchedValue,
    MarketDataStore,
    PriceSide,
    ReferenceDataProvider,
)
from fiqua.rates import BondSelection, BootstrapSpec, CouponFrequency, ParTenorBasis, ParYieldSpec, RollConvention

# The published slice of fiqua's market data store, under the schema version
# fiqua 0.6.0 reads: a new fiqua pin can mean a new path.
STORE_URL = "https://raw.githubusercontent.com/FabioNicotra/fiqua-market-snapshots/main/store/v7/mirror.sqlite.gz"
TREASURIES = BondListId("UST")
CURRENCY = "USD"
ISSUER = "United States"
TABLE_LIST = "TABLE"
SIDES = {"bid": PriceSide.BID, "mid": PriceSide.MID}
BASES = {"cmt": ParTenorBasis.CONSTANT_MATURITY, "otr": ParTenorBasis.ON_THE_RUN}
# Each kind of Treasury the table offers, as its bond type and product name.
CURVE_TYPES = {
    "bill": (BondType.ZERO_COUPON, "Bill"),
    "note": (BondType.FIXED_COUPON, "Note"),
    "bond": (BondType.FIXED_COUPON, "Bond"),
}
CURVE_BOND_TYPES = {bond_type for bond_type, _ in CURVE_TYPES.values()}
DAY_COUNTS = dict(US_TREASURY.day_count_conventions)

# A par yield is read at a standard tenor only when the curve reaches it, up
# to this fraction past its last node: an on-the-run security matures a
# little short of its nominal term once it has aged since its auction, such
# as a 30-year bond a few months after it was issued.
PAR_TENOR_SLACK = 0.05
_TENORS_BY_LABEL = {str(tenor): tenor for tenor in TREASURY_CMT_TENORS}

# The store slice is downloaded once per page load and every read goes
# through it; terms read from it are kept by CUSIP.
_STORE = None
_TERMS = {}


class _TableReferenceDataProvider(ReferenceDataProvider):
    """Serves the contract terms of the rows in the table, keyed by row id."""

    route_types = frozenset({(TermsOf, BondId)})

    def __init__(self, terms):
        self._terms = terms

    def fetch(self, identifiers, lookups=None):
        """The terms of every requested row id the table holds."""
        return {
            identifier: FetchedValue(self._terms[identifier.instrument_id.bond_id])
            for identifier in identifiers
            if identifier.instrument_id.bond_id in self._terms
        }


def _get_store():
    """The published store slice as a `MarketDataStore`, downloaded and
    unzipped on the first call.

    Raises:
        requests.RequestException: If the download fails.
        OSError: If the file isn't gzipped.
    """
    global _STORE
    if _STORE is None:
        response = requests.get(STORE_URL, timeout=30)
        response.raise_for_status()
        path = Path(tempfile.mkdtemp(prefix="fiqua-store-")) / "mirror.sqlite"
        path.write_bytes(gzip.decompress(response.content))
        _STORE = MarketDataStore(path)
    return _STORE


def _fetch_bond_list(valuation_date, on_the_run=False):
    """The store's Treasury list priced on `valuation_date`, or with
    `on_the_run` only its on-the-run securities that carry a quote.

    Raises:
        ValueError: If the store has no list priced on that day.
    """
    bond_list = _get_store().get_value(TREASURIES, valuation_date)
    if bond_list is None:
        raise ValueError(f"The store has no Treasury prices for {valuation_date}.")
    if not on_the_run:
        return bond_list
    return [entry for entry in bond_list.bonds if entry.issue_rank == 1 and entry.quote is not None]


def _fetch_terms(cusips):
    """The store's `BondTerms` for each of `cusips` it holds, keyed by
    CUSIP."""
    missing = [cusip for cusip in cusips if cusip not in _TERMS]
    if missing:
        fetched, _ = _get_store().get_values([TermsOf(BondId(cusip, BondIdType.CUSIP)) for cusip in missing])
        _TERMS.update({identifier.instrument_id.bond_id: value.value for identifier, value in fetched.items()})
    return {cusip: _TERMS[cusip] for cusip in cusips if cusip in _TERMS}


def _to_row(entry, terms, kind):
    quote = entry.quote
    return {
        "id": entry.bond_id,
        "kind": kind,
        "tenor": None if entry.tenor is None else str(entry.tenor),
        "type": terms.product_name.lower(),
        "coupon": None if terms.coupon_rate is None else round(float(terms.coupon_rate) * 100, 6),
        "maturity": terms.maturity_date.isoformat(),
        "bid": None if quote is None else quote.bid,
        "mid": None if quote is None else quote.mid,
    }


def list_valuation_dates():
    """The days the store holds a priced Treasury list for, as ISO dates,
    newest first."""
    try:
        days = _get_store().get_observation_dates(TREASURIES)
    except Exception as exc:
        return {"success": False, "error": f"Couldn't read the Treasury store: {exc}"}
    return {"success": True, "dates": [day.isoformat() for day in reversed(days)]}


def load_day(valuation_date):
    """One row per on-the-run Treasury priced on `valuation_date` (an ISO
    date), sorted by maturity, with its stored terms and quote."""
    try:
        as_of = date.fromisoformat(valuation_date)
        entries = _fetch_bond_list(as_of, on_the_run=True)
        terms = _fetch_terms([entry.bond_id for entry in entries])
    except Exception as exc:
        return {"success": False, "error": str(exc)}
    rows = [
        _to_row(entry, terms[entry.bond_id], "otr")
        for entry in sorted(entries, key=lambda entry: entry.maturity_date)
        if entry.bond_id in terms
    ]
    return {"success": True, "rows": rows}


def lookup_cusip(cusip, valuation_date):
    """The row for the Treasury `cusip`, with its quote on `valuation_date`
    when the store prices it that day and empty prices otherwise."""
    cusip = cusip.strip().upper()
    try:
        as_of = date.fromisoformat(valuation_date)
        terms = _fetch_terms([cusip]).get(cusip)
        if terms is None:
            return {"success": False, "error": f"{cusip} isn't a Treasury in the store."}
        if terms.bond_type not in CURVE_BOND_TYPES:
            return {
                "success": False,
                "error": f"{cusip} is a {terms.product_name}; only bills, notes and bonds are curve nodes.",
            }
        if terms.maturity_date <= as_of:
            return {"success": False, "error": f"{cusip} matured on {terms.maturity_date}."}
        listed = {entry.bond_id: entry for entry in _fetch_bond_list(as_of).bonds}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
    entry = listed.get(cusip) or BondListEntry(
        bond_id=cusip,
        id_type=terms.id_type,
        bond_type=terms.bond_type,
        issuer=terms.issuer,
        coupon_rate=terms.coupon_rate or 0.0,
        maturity_date=terms.maturity_date,
        product_name=terms.product_name,
    )
    return {"success": True, "row": _to_row(entry, terms, "cusip")}


def _build_custom_terms(row, as_of, kind, maturity, coupon_rate):
    """The `BondTerms` of a hypothetical Treasury of `kind`: a bill issued
    on `as_of`, or a note or bond paying semiannual coupons on a regular
    schedule rolled back from `maturity`, accruing since its last coupon
    date on or before `as_of`."""
    bond_type, product_name = CURVE_TYPES[kind]
    identity = dict(
        bond_id=row["id"],
        id_type=BondIdType.OTHER,
        bond_type=bond_type,
        issuer=ISSUER,
        currency=CURRENCY,
        day_count_convention=DAY_COUNTS[bond_type],
        payment_calendar=US_TREASURY.payment_calendar,
        payment_convention=US_TREASURY.payment_convention,
        maturity_date=maturity,
        product_name=product_name,
    )
    if bond_type is BondType.ZERO_COUPON:
        return BondTerms(**identity, issue_date=as_of)
    roll = RollConvention.from_anchor(maturity)
    months_back = 6
    dated_date = roll.get_roll_date(maturity, -months_back)
    while dated_date > as_of:
        months_back += 6
        dated_date = roll.get_roll_date(maturity, -months_back)
    return BondTerms(
        **identity,
        issue_date=dated_date,
        dated_date=dated_date,
        coupon_rate=coupon_rate,
        coupons_per_year=US_TREASURY.coupons_per_year,
    )


def _build_entry(row, as_of):
    """The `BondListEntry` and `BondTerms` a table row describes.

    Raises:
        ValueError, TypeError, KeyError: If the row's values don't make a
            valid Treasury, quote or schedule.
    """
    maturity = date.fromisoformat(row["maturity"])
    if maturity <= as_of:
        raise ValueError(f"matures on {maturity}, not after the valuation date")
    bond_type, product_name = CURVE_TYPES[row["type"]]
    is_bill = bond_type is BondType.ZERO_COUPON
    if not is_bill and row["coupon"] is None:
        raise ValueError("needs a coupon")
    coupon_rate = 0.0 if is_bill else row["coupon"] / 100
    if row["kind"] == "custom":
        terms = _build_custom_terms(row, as_of, row["type"], maturity, coupon_rate)
    else:
        terms = replace(
            _TERMS[row["id"]],
            maturity_date=maturity,
            coupon_rate=None if is_bill else coupon_rate,
        )
    has_price = row["bid"] is not None or row["mid"] is not None
    quote = (
        BondQuote(currency=CURRENCY, bid=row["bid"], mid=row["mid"], observation_date=as_of, settlement_date=as_of)
        if has_price
        else None
    )
    # A row standing for a tenor is that tenor's on-the-run issue, the rank
    # the on-the-run par basis reads.
    tenor = _TENORS_BY_LABEL.get(row.get("tenor"))
    entry = BondListEntry(
        bond_id=row["id"],
        id_type=terms.id_type,
        bond_type=bond_type,
        issuer=terms.issuer,
        coupon_rate=coupon_rate,
        maturity_date=maturity,
        product_name=product_name,
        quote=quote,
        tenor=tenor,
        issue_rank=None if tenor is None else 1,
    )
    return entry, terms


def _get_curve_grid(node_times):
    """Plot times from one day to the last node, with each node time and a
    point just before it, so a forward that jumps at a node draws as a
    vertical step."""
    inner = node_times[:-1]
    edges = inner + [t - 1e-6 for t in inner]
    return np.unique(np.concatenate([np.linspace(1 / 365, node_times[-1], 600), edges]))


def _find_priced(entries, price_side):
    """The entries with a `price_side` price."""
    priced = []
    for entry in entries:
        try:
            entry.quote.resolve(price_side)
        except (AttributeError, ValueError):
            continue
        priced.append(entry)
    return priced


def _find_shared_maturity(entries):
    """A message naming two of `entries` that mature on the same day, or
    `None` when every maturity is distinct."""
    seen = {}
    for entry in entries:
        if entry.maturity_date in seen:
            return f"{seen[entry.maturity_date]} and {entry.bond_id} both mature on {entry.maturity_date}; a curve node needs its own maturity."
        seen[entry.maturity_date] = entry.bond_id
    return None


def _get_years(tenor):
    """`tenor`'s length in years."""
    return tenor.get_months() / 12


def _get_par_tenors(priced, as_of):
    """The standard tenors no further than `PAR_TENOR_SLACK` past the
    longest of `priced`."""
    if not priced:
        return ()
    longest = (max(entry.maturity_date for entry in priced) - as_of).days / 365
    return tuple(tenor for tenor in TREASURY_CMT_TENORS if _get_years(tenor) <= longest * (1 + PAR_TENOR_SLACK))


def _get_on_the_run_tenors(priced):
    """The tenors the on-the-run securities among `priced` stand for, in
    order."""
    return tuple(sorted({entry.tenor for entry in priced if entry.tenor is not None}))


def bootstrap(rows, valuation_date, side, basis):
    """The Treasury curve bootstrapped from `rows` priced on `side` ("bid"
    or "mid") as of `valuation_date`: zero rates and instantaneous forwards
    on a plot grid, each node with its zero rate and residual, and par
    yields on `basis`.

    On the "cmt" basis a par yield is read at each standard tenor the curve
    reaches, for a bond maturing exactly that tenor from `valuation_date`.
    On the "otr" basis it is read at each tenor a priced row's `tenor`
    names, for that row's own security; `par.missing` lists the tenors the
    "cmt" basis reaches that no such row stands for.

    Rates are in percent: zero rates and forwards continuously compounded,
    par yields semiannual. A row without a `side` price is left out of the
    curve, and its id is missing from `nodes`."""
    try:
        as_of = date.fromisoformat(valuation_date)
        price_side = SIDES[side]
        par_basis = BASES[basis]
        entries, terms = [], {}
        for row in rows:
            try:
                entry, row_terms = _build_entry(row, as_of)
            except (ValueError, TypeError, KeyError) as exc:
                return {"success": False, "error": f"{row['id']}: {str(exc).rstrip('.')}."}
            entries.append(entry)
            terms[row["id"]] = row_terms
    except Exception as exc:
        return {"success": False, "error": str(exc)}
    priced = _find_priced(entries, price_side)
    shared = _find_shared_maturity(priced)
    if shared:
        return {"success": False, "error": shared}

    # The edited table stands in for the store: fiqua's own curve builders
    # fetch the bond list and terms from these providers as they would from
    # any other source.
    providers = DataProviderRegistry(
        [
            DummyMarketDataProvider({BondListId(TABLE_LIST): FetchedValue(BondList(TABLE_LIST, as_of, tuple(entries)))}, as_of),
            _TableReferenceDataProvider(terms),
        ],
        routes={BondListId: DummyMarketDataProvider, (TermsOf, BondId): _TableReferenceDataProvider},
    )
    runner = CalculationRunner(as_of, providers=providers)
    curve_id = CurveId(CURRENCY, "UST", TermStructure, construction="TABLE", price_side=price_side)
    curve_request = CurveRequest(curve_id, BootstrapSpec(selection=BondSelection(bond_list=TABLE_LIST)))
    reached = _get_par_tenors(priced, as_of)
    tenors = reached if par_basis is ParTenorBasis.CONSTANT_MATURITY else _get_on_the_run_tenors(priced)
    # A cubic spline needs three points; a curve of bills alone may reach only
    # two standard tenors, which are joined linearly.
    par_request = None
    if len(tenors) >= 2:
        par_request = CurveRequest(
            replace(curve_id, kind=ParYieldCurve),
            ParYieldSpec(
                tenors=tenors,
                coupon_frequency=CouponFrequency.SEMI_ANNUAL,
                day_count_convention=DAY_COUNTS[BondType.FIXED_COUPON],
                interpolator=Interpolator.CUBIC_SPLINE if len(tenors) >= 3 else Interpolator.LINEAR,
                basis=par_basis,
                bond_list=TABLE_LIST if par_basis is ParTenorBasis.ON_THE_RUN else None,
            ),
        )
    runner.add([curve_request] + ([par_request] if par_request else []))
    runner.run()

    built = runner.market_object_results[curve_request.get_market_object_id()]
    if not built.built:
        return {"success": False, "error": built.error_msg}
    bootstrapped = built.market_object
    curve = bootstrapped.term_structure
    node_times = [node.maturity for node in bootstrapped.nodes]
    grid = _get_curve_grid(node_times)
    result = {
        "success": True,
        "nodes": [
            {
                "id": node.label,
                "t": node.maturity,
                "zero": curve.get_zero_rate(node.maturity).value * 100,
                "residual": residual,
            }
            for node, residual in zip(bootstrapped.nodes, bootstrapped.residuals)
        ],
        "grid": grid.tolist(),
        "zero": [curve.get_zero_rate(float(t)).value * 100 for t in grid],
        "forward": [curve.get_instantaneous_forward(float(t)).value * 100 for t in grid],
        "par": None,
        "par_error": None,
    }

    if par_request is None:
        if par_basis is ParTenorBasis.CONSTANT_MATURITY:
            result["par_error"] = "The curve reaches fewer than two standard tenors, too few for a par yield curve."
        else:
            result["par_error"] = "Fewer than two on-the-run securities are priced, too few for a par yield curve."
        return result
    par_built = runner.market_object_results[par_request.get_market_object_id()]
    if not par_built.built:
        result["par_error"] = par_built.error_msg
        return result
    par_curve = par_built.market_object
    par_tenors = par_request.spec.tenors
    par_times = [span.value for span in par_curve.points]
    par_grid = np.linspace(par_times[0], par_times[-1], 400)
    result["par"] = {
        "points": [
            {"tenor": str(tenor), "t": t, "value": value * 100}
            for tenor, t, value in zip(par_tenors, par_times, par_curve.points.values())
        ],
        "grid": par_grid.tolist(),
        "values": [par_curve.get_par_yield(float(t)).value * 100 for t in par_grid],
        "missing": [{"tenor": str(tenor), "t": _get_years(tenor)} for tenor in reached if tenor not in par_tenors],
    }
    return result
