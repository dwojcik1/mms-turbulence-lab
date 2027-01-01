"""
downloader.py - Data

MMS data from the Science Data Center at LASP (original CDF files) and NASA CDAWeb (subsets), OMNI from CDAWeb,
uploaded CDF files, and the availability of data. Datasets and files are cached on disk.
"""

import hashlib
import io
import json
import logging
import os
import pickle
import re
import tempfile
import threading
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree.ElementTree import ParseError

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from errors import LOAD_ERRORS, DamagedFile, DataError, NoData, Unreachable, combined, explained

CACHE_DIR = Path(os.environ.get('MMS_CACHE_DIR', '.cache/mms_data'))
CACHE_MAX_AGE_DAYS = int(os.environ.get('MMS_CACHE_MAX_AGE_DAYS', '30'))
CACHE_MAX_SIZE_MB = int(os.environ.get('MMS_CACHE_MAX_SIZE_MB', '5000'))
SDC_FILE_DIR = CACHE_DIR / "sdc_files"
SDC_FILE_CACHE_MB = int(os.environ.get('MMS_SDC_FILE_CACHE_MB', '2000'))
MAX_DOWNLOADS = int(os.environ.get('MMS_MAX_DOWNLOAD_WORKERS', '4'))      # at once, for the whole server
SDC_API = "https://lasp.colorado.edu/mms/sdc/public/files/api/v1"
HTTP_TIMEOUT = (10, 120)  # (connect, read) seconds
_FMT = '%Y-%m-%d %H:%M:%S'

log = logging.getLogger(__name__)

_thread_local = threading.local()
_downloads = threading.BoundedSemaphore(MAX_DOWNLOADS)
_cdaweb_requests = threading.BoundedSemaphore(3)      # a fourth one at a time is answered with "come back in 5 min"
_parsing = threading.Lock()       # one large file at a time: parsing several multiplies the peak memory
_file_locks: Dict[str, threading.Lock] = {}


class _ShortRetry(Retry):
    def get_retry_after(self, response):
        """A busy server can ask for a wait of minutes; the user would see a page that hangs."""
        wait = super().get_retry_after(response)
        return wait and min(wait, 10)


def _session() -> requests.Session:
    """A session per thread, which keeps its connections and retries failed requests."""
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.mount('https://', HTTPAdapter(max_retries=_ShortRetry(total=3, backoff_factor=0.5,
                                                                     status_forcelist=[500, 502, 503, 504])))
        _thread_local.session = session
    return _thread_local.session


def _save_url(url: str, path, **kwargs):
    with _downloads, _session().get(url, stream=True, timeout=HTTP_TIMEOUT, **kwargs) as response:
        response.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)


def in_parallel(fn, items) -> list:
    """[fn(item), ...] in the order of the items, computed in threads."""
    items = list(items)
    if len(items) < 2:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(MAX_DOWNLOADS, len(items))) as pool:
        return list(pool.map(fn, items))


# Disk cache of datasets

def _cache_path(params: dict) -> Path:
    key = hashlib.md5(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()
    return CACHE_DIR / f"{key}.pkl"


def _is_cached(path: Path) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < CACHE_MAX_AGE_DAYS * 86400


def _from_cache(path: Path):
    """The cached dataset, or None."""
    return _unpickled(path) if _is_cached(path) else None


def _unpickled(path: Path):
    """The content of a cache file, or None when it is damaged. It is deleted then, and the data are loaded again."""
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:      # a damaged pickle can raise any error, see the documentation of pickle
        log.warning("Damaged cache file deleted: %s", path, exc_info=True)
        path.unlink(missing_ok=True)
        return None


def _to_cache(path: Path, data):
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f'.{threading.get_ident()}.part')
        with open(tmp, 'wb') as f:
            pickle.dump(data, f)
        os.replace(tmp, path)
        _trim(CACHE_DIR, '*.pkl', CACHE_MAX_SIZE_MB)
    except OSError as e:
        log.warning("Not saved to the cache: %s", e)


def _trim(folder: Path, pattern: str, limit_mb: int):
    """Delete the oldest files of a folder until the rest fits, and parts of interrupted downloads."""
    try:
        for part in folder.glob('*.part'):
            if time.time() - part.stat().st_mtime > 3600:
                part.unlink(missing_ok=True)
        files = sorted((p.stat().st_mtime, p.stat().st_size, p) for p in folder.glob(pattern))
        excess = sum(size for _, size, _ in files) - limit_mb * 1024 ** 2
        for _, size, path in files:
            if excess <= 0:
                break
            path.unlink(missing_ok=True)
            excess -= size
    except OSError:
        pass


# Reading CDF files

TT2000_FILL = np.iinfo(np.int64).min


def _epoch_to_datetime64(epoch) -> np.ndarray:
    """CDF epochs as datetime64[ns], fast and exact.

    TT2000 is UTC plus a leap-second offset. The offset is taken from cdflib's encode() at both ends of the array;
    only when the two differ (a leap second in the data) is every sample encoded, which takes about a minute for 18
    min of burst FGM. cdfepoch.to_datetime() of cdflib 1.3.8 returns wrong dates for long arrays."""
    import cdflib
    epoch = np.asarray(epoch)
    if epoch.dtype == np.int64 and epoch.size:
        valid = epoch != TT2000_FILL
        if valid.any():
            ends = epoch[valid][[0, -1]]
            ends_utc = np.array(cdflib.cdfepoch.encode(ends), dtype='datetime64[ns]').view('int64')
            offsets = ends_utc - ends
            if offsets[0] == offsets[1]:
                out = (epoch + offsets[0]).view('datetime64[ns]')
                out[~valid] = np.datetime64('NaT')
                return out
    return np.array(cdflib.cdfepoch.encode(epoch), dtype='datetime64[ns]')


@contextmanager
def _reading(path, hint: str = ''):
    """Report a CDF that cannot be read as a DataError, with the cause in the log. cdflib has no error class of its
    own: where the file is damaged decides whether it raises a KeyError, a UnicodeDecodeError, a zlib.error, ..."""
    try:
        yield
    except DataError:
        raise
    except Exception as e:
        log.exception("Cannot read %s", path)
        raise DamagedFile(f"a data file is damaged or not a CDF file ({type(e).__name__})", hint) from e


def _find_epoch_var(cdf, zvars: List[str], data_var: str) -> Optional[str]:
    """Return the epoch variable of data_var, from its DEPEND_0 attribute if present."""
    dep = cdf.varattsget(data_var).get('DEPEND_0')
    if isinstance(dep, str) and dep in zvars:
        return dep
    for name in ('Epoch', 'epoch'):
        if name in zvars:
            return name
    return next((z for z in zvars if 'epoch' in z.lower()), None)


def _read_records(cdf, var: str, first: int, last: int) -> np.ndarray:
    """Records first..last of a variable, time always the first axis: cdflib drops that axis
    when there is a single record, so one vector sample would look like three scalar ones."""
    data = np.asarray(cdf.varget(var, startrec=first, endrec=last))
    if first == last and data.ndim <= len(cdf.varinq(var).Dim_Sizes):
        data = data[None]
    return data


def _window(times: np.ndarray, start: datetime, end: datetime):
    """(first, last) record between two times, or None."""
    idx = np.flatnonzero((times >= np.datetime64(start)) & (times <= np.datetime64(end)))
    return (int(idx[0]), int(idx[-1])) if idx.size else None


def _extract_cdf(path, variables: List[str], start: datetime, end: datetime):
    """(times, values) of variables on one time axis, side by side, cut to [start, end]; None when there are none."""
    import cdflib
    with _reading(path):
        cdf = cdflib.CDF(str(path))
        zvars = list(cdf.cdf_info().zVariables)
        if missing := set(variables) - set(zvars):       # exact names: a loose match could load the wrong variable
            raise NoData(f"the file does not hold {', '.join(sorted(missing))}",
                         "Choose another quantity or coordinate system, or another time: older files hold fewer variables.")
        epoch = cdf.varget(_find_epoch_var(cdf, zvars, variables[0]))
        if epoch is None or not len(epoch):
            return None
        times = _epoch_to_datetime64(epoch)
        if (window := _window(times, start, end)) is None:
            return None
        first, last = window
        blocks = []
        for var in variables:
            if len(epoch) == 1 and not len(cdf.varinq(var).Dim_Sizes):
                # CDAWeb writes a single vector sample as one scalar record per component
                blocks.append(np.asarray(cdf.varget(var)).reshape(1, -1))
            else:
                data = _read_records(cdf, var, first, last)
                blocks.append(data.reshape(len(data), -1))
        times = times[first:last + 1]
        ok = (times >= np.datetime64(start)) & (times <= np.datetime64(end))
        data = blocks[0] if len(blocks) == 1 else np.hstack(blocks)
        return (times, data) if ok.all() else (times[ok], data[ok])


def _join(chunks: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """One series from the pieces of several files, sorted by time and without duplicate samples."""
    chunks.sort(key=lambda c: c[0][0])
    times = chunks[0][0] if len(chunks) == 1 else np.concatenate([c[0] for c in chunks])
    values = chunks[0][1] if len(chunks) == 1 else np.concatenate([c[1] for c in chunks])
    chunks.clear()  # release the per-file arrays before any further copies
    step = np.diff(times.view('int64'))
    if (step > 0).all():
        return times, values
    if (step < 0).any():
        order = np.argsort(times, kind='stable')
        times, values = times[order], values[order]
        step = np.diff(times.view('int64'))
    keep = np.ones(len(times), dtype=bool)
    keep[1:] = step > 0
    return times[keep], values[keep]


# CDAWeb: subsets cut by the server, which suits survey data (SDC survey files span whole days)

def _cdaweb_file(variables, start, end, url: str):
    fd, path = tempfile.mkstemp(suffix='.cdf')
    os.close(fd)
    try:
        _save_url(url, path)
        return _extract_cdf(path, variables, start, end)
    finally:
        os.unlink(path)


def _load_via_cdaweb(dataset: str, variables, start, end):
    from cdasws import CdasWs

    def busy(progress, message, _):
        """Called before the client sleeps on "too many requests"; 1 gives up, so that the SDC is tried instead."""
        wait = re.search(r'Waiting (\d+)', message)
        return int(bool(wait) and int(wait[1]) > 15)
    try:
        with _cdaweb_requests:
            status, result = CdasWs(timeout=HTTP_TIMEOUT).get_data_file(dataset, variables, start, end,
                                                                        progressCallback=busy)
    except ParseError as e:
        raise Unreachable("the answer could not be read") from e
    if status == 204:
        raise Unreachable("the server is too busy")
    files = [d['Name'] for d in (result or {}).get('FileDescription', []) if d.get('Name')]
    if status >= 500:
        raise Unreachable(f"the server answered with error {status}")
    if not files:
        raise NoData("no data in this interval")
    chunks = [c for c in in_parallel(partial(_cdaweb_file, variables, start, end), files) if c]
    if not chunks:
        raise NoData("no samples in this interval")
    return _join(chunks)


# MMS SDC: original files, which suits burst data (one file for about 2.5 min)

_SDC_RETRY_AFTER = 60      # seconds: the form asks the SDC at every click, and each time would wait for a timeout
_sdc_down_until = 0.0


def sdc_is_down() -> bool:
    """Whether the SDC did not answer a moment ago."""
    return time.monotonic() < _sdc_down_until


def _ask_sdc(url: str, **kwargs) -> requests.Response:
    global _sdc_down_until
    if sdc_is_down():
        raise Unreachable("the MMS Science Data Center did not answer a moment ago")
    try:
        response = _session().get(url, timeout=(5, 30), **kwargs)
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        _sdc_down_until = time.monotonic() + _SDC_RETRY_AFTER
        raise
    response.raise_for_status()
    return response


_listings: Dict[str, tuple] = {}      # answers of the SDC, kept for a minute: one load asks the same several times


def _sdc_query(what: str, spec: dict, start: str, end: str) -> requests.Response:
    """Ask the SDC for file_info or file_names of one product; spec: probe, instrument, rate, level, descriptor."""
    params = {'sc_ids': f"mms{spec['probe']}", 'instrument_ids': spec['instrument'], 'data_rate_modes': spec['rate'],
              'data_levels': spec['level'], 'start_date': start, 'end_date': end}
    if spec.get('descriptor'):
        params['descriptors'] = spec['descriptor']
    key = f"{what} {params}"
    asked, response = _listings.get(key, (0.0, None))
    if time.monotonic() - asked > 60 or response is None:
        response = _ask_sdc(f"{SDC_API}/{what}/science", params=params)
        if len(_listings) > 200:
            _listings.clear()
        _listings[key] = (time.monotonic(), response)
    return response


def sdc_files(spec: dict, start: datetime, end: datetime) -> List[Tuple[str, int, str]]:
    """[(name, size, start time)] of the files that cover [start, end], the latest version of each."""
    latest = {}
    # Files are listed by their start: asked from the start of the day, one that began before the window is found too
    for f in _sdc_query('file_info', spec, f'{start:%Y-%m-%d}', f'{end:%Y-%m-%d-%H-%M-%S}').json().get('files', []):
        stem, _, version = f['file_name'][:-4].rpartition('_v')
        version = tuple(int(x) for x in version.split('.') if x.isdigit())
        if stem not in latest or version > latest[stem][0]:
            latest[stem] = (version, (f['file_name'], int(f.get('file_size') or 0), f['timetag']))
    files = sorted((f for _, f in latest.values()), key=lambda f: f[2])
    first = f'{start:%Y-%m-%dT%H:%M:%S}'
    # The last file before the window reaches into it, unless it is a burst file (a few minutes long) from long before
    oldest = f"{start - timedelta(minutes=10):%Y-%m-%dT%H:%M:%S}" if spec['rate'] == 'brst' else ''
    return [f for f in files if oldest <= f[2] <= first][-1:] + [f for f in files if f[2] > first]


def sdc_day_files(spec: dict, day: str) -> List[Tuple[str, int]]:
    """(start time, size) of every file of one product that starts on this UTC day."""
    d0 = datetime.strptime(day, '%Y-%m-%d')
    return [(tag, size) for _, size, tag in sdc_files(spec, d0, d0 + timedelta(days=1)) if tag[:10] == day]


def sdc_latest_date(spec: dict) -> Optional[str]:
    """Date of the newest public file of a product, or None."""
    today = datetime.now(timezone.utc).date()
    for days in (45, 200, 800):
        names = _sdc_query('file_names', spec, str(today - timedelta(days=days)), str(today + timedelta(days=1))).text
        if dates := re.findall(r'_(\d{8})(?:\d{6})?_v', names):
            d = max(dates)
            return f"{d[:4]}-{d[4:6]}-{d[6:]}"
    return None


def _sdc_fetch(file: tuple) -> Path:
    """Path of an SDC file in the local cache, downloaded when it is not there."""
    name, size, _ = file
    path = SDC_FILE_DIR / name
    with _file_locks.setdefault(name, threading.Lock()):       # two products can need the same file
        if path.exists() and size in (0, path.stat().st_size):
            os.utime(path)
            return path
        SDC_FILE_DIR.mkdir(parents=True, exist_ok=True)
        tmp, t0 = path.with_name(f"{name}.part"), time.monotonic()
        _save_url(f"{SDC_API}/download/science", tmp, params={'file': name})
        os.replace(tmp, path)
        _note_throughput(path.stat().st_size, time.monotonic() - t0)
    return path


def _sdc_chunks(spec: dict, start: datetime, end: datetime, read) -> list:
    """What read(path) returns for every file of the interval. Downloads run in parallel, files are read in turn."""
    files = sdc_files(spec, start, end)
    if not files:
        raise NoData("no files in this interval")
    paths, chunks, nothing = in_parallel(_sdc_fetch, files), [], NoData("no samples in this interval")
    for path in paths:
        try:
            with _parsing:
                chunk = read(path)
        except DamagedFile:
            path.unlink(missing_ok=True)       # downloaded again next time
            raise
        except NoData as e:                    # a file without this variable: the others may have it
            nothing = e
            continue
        if chunk:
            chunks.append(chunk)
    _trim(SDC_FILE_DIR, '*.cdf', SDC_FILE_CACHE_MB)
    if not chunks:
        raise nothing
    return chunks


def _load_via_sdc(spec: dict, variables, start, end):
    return _join(_sdc_chunks(spec, start, end, lambda path: _extract_cdf(path, variables, start, end)))


# Measured SDC download rate (bytes/s); 2.5 MB/s is usual, and it adapts to each new download
_throughput = {'bps': 2.5e6}
_FILE_OVERHEAD_S = 1.5   # query and connection set-up per file
_PARSE_BPS = 4e7         # reading CDF variables into arrays


def _note_throughput(nbytes: int, seconds: float):
    if nbytes > 2_000_000 and seconds > 0.2:
        _throughput['bps'] = 0.5 * _throughput['bps'] + 0.5 * nbytes / seconds


def download_estimate(specs: List[dict], start: datetime, end: datetime) -> Dict[str, float]:
    """Files a load would read: number, total size, size not yet in the local cache, expected seconds."""
    files = {name: size for listed in in_parallel(lambda s: sdc_files(s, start, end), specs) for name, size, _ in listed}
    todo = [size for name, size in files.items()
            if not ((path := SDC_FILE_DIR / name).exists() and path.stat().st_size == size)]
    total, missing = sum(files.values()), sum(todo)
    parallel = max(1, min(len(todo), MAX_DOWNLOADS)) ** 0.3      # streams share the link, so several gain little over one
    seconds = (len(todo) * _FILE_OVERHEAD_S / parallel + missing / (_throughput['bps'] * parallel)
               + total / _PARSE_BPS + (2.0 if todo else 0.0))
    return {'files': len(files), 'total': total, 'missing': missing, 'seconds': seconds}


def export_sdc_files(specs: List[dict], trange: List[str]) -> Tuple[str, bytes]:
    """(name, content) of the original SDC files behind the loaded data: one CDF, or a zip of several."""
    start, end = (datetime.strptime(t, _FMT) for t in trange)
    files = {f[0]: f for spec in specs for f in sdc_files(spec, start, end)}
    if not files:
        raise NoData("the SDC has no files for this interval")
    paths = in_parallel(_sdc_fetch, files.values())
    if len(paths) == 1:
        return paths[0].name, paths[0].read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:      # CDF files are compressed already
        for p in paths:
            zf.write(p, arcname=p.name)
    return f"mms_{start:%Y%m%d_%H%M%S}_{len(paths)}_files.zip", buf.getvalue()


# Loading

_CDAWEB_RETRY_AFTER = 300  # seconds without CDAWeb after it could not be reached, instead of a timeout every time
_cdaweb_down_until = 0.0


def _load_variables(dataset: Optional[str], spec: dict, variables: List[str], start, end):
    """(times, values, source) of variables on one time axis. Burst data and the small position files come from
    the SDC first, other data from CDAWeb first (dataset None: not there), and each is the other's fallback."""
    global _cdaweb_down_until
    sources = [('MMS SDC', lambda: _load_via_sdc(spec, variables, start, end))]
    if dataset:
        sources.insert(1 if spec['rate'] == 'brst' or spec['instrument'] == 'mec' else 0,
                       ('CDAWeb', lambda: _load_via_cdaweb(dataset, variables, start, end)))
    errors = []
    for name, load in sources:
        if name == 'CDAWeb' and time.monotonic() < _cdaweb_down_until:
            errors.append(Unreachable("CDAWeb: could not be reached a moment ago, and is asked again 5 minutes later"))
            continue
        try:
            return (*load(), name)
        except LOAD_ERRORS as e:
            if name == 'CDAWeb' and isinstance(e, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
                _cdaweb_down_until = time.monotonic() + _CDAWEB_RETRY_AFTER
            errors.append(explained(e, name))
    if len(errors) > 1 and all(isinstance(e, NoData) for e in errors):
        raise NoData("neither the MMS SDC nor CDAWeb has data in this interval")
    raise combined(errors)


def _fgm_cache(trange, probe: str, rate: str, coord: str) -> Path:
    return _cache_path({'instrument': 'fgm', 'trange': list(trange), 'probe': probe, 'data_rate': rate, 'level': 'l2',
                        'coord': coord})


def load_fgm(trange: List[str], probe: str, rate: str = 'srvy', coord: str = 'gse') -> pd.DataFrame:
    """FGM field of one spacecraft: columns Bx, By, Bz, Bt, or BL, BM, BN, Bt for coord 'lmn', the minimum variance
    frame of the interval."""
    path = _fgm_cache(trange, probe, rate, coord)
    df = _from_cache(path)
    if df is None:
        df = _to_lmn(load_fgm(trange, probe, rate, 'gsm')) if coord == 'lmn' else _download_fgm(trange, probe, rate, coord)
        _to_cache(path, df)
    df.attrs.update(kind='vector', label='B', unit='nT', coord=coord.upper())
    return df


def _to_lmn(gsm: pd.DataFrame) -> pd.DataFrame:
    """Minimum variance frame: L along the largest variance, N along the smallest, right-handed."""
    v = gsm[['Bx', 'By', 'Bz']].to_numpy()
    try:
        _, axes = np.linalg.eigh(np.cov(v[np.all(np.isfinite(v), axis=1)], rowvar=False))      # rising variance
    except np.linalg.LinAlgError as e:
        raise DataError("the field of this interval does not define an LMN frame", "Choose GSE or GSM coordinates, or a longer "
                        "interval.") from e
    n, m, l_ = axes.T
    if np.dot(np.cross(l_, m), n) < 0:
        n = -n
    df = pd.DataFrame(np.column_stack([v @ l_, v @ m, v @ n]), index=gsm.index, columns=['BL', 'BM', 'BN'])
    df['Bt'] = gsm['Bt'].to_numpy()
    df.attrs['source'] = gsm.attrs.get('source')
    return df


def _download_fgm(trange: List[str], probe: str, rate: str, coord: str) -> pd.DataFrame:
    start, end = (datetime.strptime(t, _FMT) for t in trange)
    var = f"mms{probe}_fgm_b_{coord}_{rate}_l2"
    spec = dict(probe=probe, instrument='fgm', rate=rate, level='l2')
    try:
        times, values, source = _load_variables(f"MMS{probe}_FGM_{rate.upper()}_L2", spec, [var], start, end)
    except DataError as e:
        raise e.about("FGM") from e
    df = pd.DataFrame(values, index=pd.DatetimeIndex(times, name='time'), columns=['Bx', 'By', 'Bz', 'Bt'][:values.shape[1]])
    if 'Bt' not in df:
        df['Bt'] = np.sqrt((df ** 2).sum(axis=1, skipna=False))
    df = df.replace(-1e31, np.nan)
    df.attrs['source'] = source
    return df


def _read_energies(cdf, zvars, spec, first, last) -> Optional[np.ndarray]:
    """Energy center of each channel: mean over telescopes/sensors and records."""
    energy = spec['energy']
    names = [z for z in zvars if re.match(energy, z)] if energy.startswith('^') else (
        [energy] if energy in zvars else [])
    tables = []
    for name in names:
        n_rec = cdf.varinq(name).Last_Rec + 1
        e = cdf.varget(name, startrec=first, endrec=last) if n_rec > last else cdf.varget(name)
        e = np.asarray(e, dtype=np.float64)
        tables.append(e.reshape(-1, e.shape[-1]) if e.ndim > 1 else e.reshape(1, -1))
    if not tables:
        return None
    width = min(t.shape[-1] for t in tables)
    stacked = np.concatenate([t[:, :width] for t in tables])
    stacked[stacked <= 0] = np.nan
    return np.nanmean(stacked, axis=0)


def _telescope_mean(v: np.ndarray) -> np.ndarray:
    """Mean over the telescopes of (time, energy, telescope), without the broken ones.

    A telescope is left out of a channel where it reads more than 5 times the typical telescope (hot), and wherever it
    has no counts once it is silent in a channel in which the others count (dead). The mean and not the median: with few
    counts most samples of a telescope are zero, and so is their median."""
    counts = (v > 0).sum(axis=0)
    level = np.nanmean(v, axis=0)
    typical = np.nanmedian(np.where(counts > 0, level, np.nan), axis=1, keepdims=True)
    enough = np.nanmedian(np.where(np.isfinite(level), counts, np.nan), axis=1, keepdims=True) >= 10
    hot = enough & (level > 5 * typical)
    dead = (enough & (counts == 0)).any(axis=0) & (counts == 0)
    return np.nanmean(np.where(hot | dead, np.nan, v), axis=2)


def _sunlit(cdf, name: str, zvars, first: int, last: int) -> np.ndarray:
    """Records of a FEEPS telescope in spin sectors that its file marks as bad, mostly because of sunlight."""
    mask = re.sub('intensity_sensorid', 'sector_mask_sensorid', name)
    sector = re.sub(r'_(top|bottom)_.*', '_spinsectnum', name)
    if mask == name or mask not in zvars or sector not in zvars:
        return np.zeros(last - first + 1, dtype=bool)
    return (np.asarray(cdf.varget(mask)).ravel() > 0)[np.asarray(_read_records(cdf, sector, first, last)).astype(int).ravel()]


def _extract_spectrogram(path, spec: dict, start: datetime, end: datetime):
    """Omnidirectional spectrum of one CDF, averaged over all matching telescopes or anodes.

    Returns (times, values[time, energy], energies), or None when there are none in [start, end].
    """
    import cdflib
    with _reading(path):
        cdf = cdflib.CDF(str(path))
        zvars = list(cdf.cdf_info().zVariables)
        # A species that the file does not hold is written as a variable without energies
        names = [z for z in zvars if re.match(spec['pattern'], z) and cdf.varinq(z).Dim_Sizes]
        epoch_var = _find_epoch_var(cdf, zvars, names[0]) if names else None
        epoch = cdf.varget(epoch_var) if epoch_var else None
        if epoch is None or not len(epoch):
            return None
        times = _epoch_to_datetime64(epoch)
        if (window := _window(times, start, end)) is None:
            return None
        # Several telescopes are judged by their counts, so a short window is read with its surroundings
        pad = 250 if len(names) > 1 else 0
        first, last = max(0, window[0] - pad), min(len(times) - 1, window[1] + pad)
        inside = slice(window[0] - first, window[1] - first + 1)
        times = times[first:last + 1]

        stack = []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            for name in names:
                v = _read_records(cdf, name, first, last).astype(np.float64)
                v[(v < 0) | (v >= 1e30)] = np.nan
                if v.ndim > 2:  # HPCA flux [time, anode, energy]: average the anodes
                    v = np.nanmean(v, axis=tuple(range(1, v.ndim - 1)))
                v = v.reshape(len(times), -1)
                v[_sunlit(cdf, name, zvars, first, last)] = np.nan
                stack.append(v)
            width = min(v.shape[1] for v in stack)
            values = stack[0] if len(stack) == 1 else _telescope_mean(np.stack([v[:, :width] for v in stack], axis=2))
        energies = _read_energies(cdf, zvars, spec, first, last)
        if energies is None or len(energies) < width:
            energies = np.arange(width, dtype=np.float64)
        values, energies = values[inside, :width], energies[:width]
        if spec.get('drop_last'):
            values, energies = values[:, :-1], energies[:-1]
        if spec.get('drop_first'):
            values, energies = values[:, 1:], energies[1:]
        return times[inside], values, energies


def _load_spectrogram(sdc: dict, spec: dict, start: datetime, end: datetime):
    try:
        chunks = _sdc_chunks(sdc, start, end, lambda path: _extract_spectrogram(path, spec, start, end))
    except LOAD_ERRORS as e:
        raise explained(e, "MMS SDC") from e
    width = min(values.shape[1] for _, values, _ in chunks)
    times, values = _join([(t, v[:, :width]) for t, v, _ in chunks])
    return times, values, chunks[0][2][:width]


def _format_energy(e: float, unit: str) -> str:
    if unit == 'eV' and e >= 1000:
        return f"{e / 1000:.3g} keV"
    return f"{e:.3g} {unit}"


def _product_cache(product, trange) -> Path:
    return _cache_path({'product': product.sdc, 'vars': product.variables, 'key': product.key, 'spec': product.spectrogram,
                        'trange': list(trange), 'kind': product.kind, 'v': 4 if product.kind == 'spectrogram' else 3})


def plasma_data_cached(products, trange, probe: str) -> bool:
    """Whether the FGM survey field and the products are in the cache already, so that loading them needs no download."""
    return all(_is_cached(p) for p in [_fgm_cache(trange, probe, 'srvy', 'gse')] + [_product_cache(p, trange) for p in products])


def load_product(product, trange: List[str]) -> pd.DataFrame:
    """Load one catalog Product into a DataFrame."""
    path = _product_cache(product, trange)
    df = _from_cache(path)
    if df is not None and (product.kind == 'spectrogram' or set(product.columns) <= set(df.columns)):
        return df
    start, end = (datetime.strptime(t, _FMT) for t in trange)
    if product.kind == 'spectrogram':
        times, values, energies = _load_spectrogram(product.sdc, product.spectrogram, start, end)
        unit, names = product.spectrogram.get('energy_unit', 'keV'), []
        for name in (_format_energy(float(e), unit) for e in energies):
            while name in names:  # keep column names unique
                name += "'"
            names.append(name)
        df = pd.DataFrame(values, index=pd.DatetimeIndex(times, name='time'), columns=names, copy=False)
        df.attrs.update(source='MMS SDC', energies=[float(e) for e in energies], energy_unit=unit)
    else:
        times, values, source = _load_variables(product.cdaweb, product.sdc, product.variables, start, end)
        if values.dtype.kind != 'f':
            values = values.astype(np.float64)
        values[np.abs(values) >= 1e30] = np.nan
        data = {c: values[:, i] for i, c in enumerate(product.columns)}
        if product.kind == 'vector':
            mag = {'B': 'Bt', 'E': 'Et', 'R': 'R'}.get(product.label, 'Vt')
            data[mag] = np.sqrt(np.einsum('ij,ij->i', values[:, :3], values[:, :3]))
        df = pd.DataFrame(data, index=pd.DatetimeIndex(times, name='time'), copy=False)
        df.attrs['source'] = source
    df.attrs.update(kind=product.kind, label=product.label, unit=product.unit, coord=product.coord)
    _to_cache(path, df)
    return df


def load_products(products, trange: List[str], errors: Optional[list] = None) -> Dict[str, pd.DataFrame]:
    """Load several products; keep the ones that load, fail only if none do. The reasons of
    those that did not load are added to errors."""
    def load(product):
        try:
            return load_product(product, trange)
        except LOAD_ERRORS as e:
            return explained(e, product.key)
    loaded, errors = in_parallel(load, products), [] if errors is None else errors
    errors += [x for x in loaded if isinstance(x, DataError)]
    out = {p.key: x for p, x in zip(products, loaded) if not isinstance(x, DataError)}
    if not out:
        raise combined(errors)
    return out


# Uploaded files

def _cdf_times(cdf, var: str) -> np.ndarray:
    epoch = np.asarray(cdf.varget(var))
    if epoch.dtype == np.float64:       # CDF_EPOCH: milliseconds since year 0
        ms = np.where((epoch > 6.2e13) & (epoch < 7.0e13), epoch - 62167219200000.0, np.nan)
        out = np.full(len(ms), np.datetime64('NaT'), dtype='datetime64[ns]')
        ok = np.isfinite(ms)
        out[ok] = (np.round(ms[ok] * 1e3).astype('int64') * 1000).view('datetime64[ns]')
        return out
    return _epoch_to_datetime64(epoch)


_FRAMES = ('GSE', 'GSM', 'SM', 'GEO', 'DSL', 'DBCS', 'LMN')


def read_cdf(raw: bytes) -> Dict[str, pd.DataFrame]:
    """Time series of an uploaded CDF file as {variable: DataFrame}: every variable with one, three or four values per
    time, each on its own time axis. Three components, with or without the magnitude after them, make a vector."""
    import cdflib
    fd, path = tempfile.mkstemp(suffix='.cdf')
    try:
        with os.fdopen(fd, 'wb') as tmp:
            tmp.write(raw)
        with _reading("the uploaded file", "Download the file again from where you got it, "
                                            "and check that it opens in another program, such as Autoplot."):
            cdf = cdflib.CDF(path)
            info = cdf.cdf_info()
        names = list(info.zVariables) + list(info.rVariables)
        times, out = {}, {}
        for v in names:
            try:
                with _reading(f"{v} of the uploaded file"):
                    tvar = _find_epoch_var(cdf, names, v)
                    if tvar is None or tvar == v:
                        continue
                    if tvar not in times:
                        times[tvar] = _cdf_times(cdf, tvar)
                    arr = np.asarray(cdf.varget(v))
                    atts = cdf.varattsget(v)
            except DataError:       # a variable without records or a damaged one: the others can still be used
                continue
            t = times[tvar]
            if arr.dtype.kind not in 'fiu' or arr.ndim not in (1, 2) or len(arr) != len(t) or len(t) < 3 \
                    or 'epoch' in v.lower():
                continue
            arr = arr.astype(np.float64)
            fill = atts.get('FILLVAL')
            if fill is not None:
                arr[np.isclose(arr, float(np.asarray(fill).ravel()[0]))] = np.nan
            arr[np.abs(arr) >= 1e30] = np.nan
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            kind = 'scalar'
            if arr.ndim == 1:
                cols = [v]
                arr = arr[:, None]
            elif arr.shape[1] in (3, 4):
                mag = np.sqrt((arr[:, :3] ** 2).sum(axis=1))
                if arr.shape[1] == 3:
                    arr = np.column_stack([arr, mag])
                if np.nanmedian(np.abs(arr[:, 3] - mag)) <= 0.02 * np.nanmedian(mag):
                    kind, cols = 'vector', ['X', 'Y', 'Z', 'Magnitude']
                else:                   # four numbers that are not a vector, such as a quaternion
                    cols = ['1', '2', '3', '4']
            else:
                continue
            df = pd.DataFrame(arr, columns=cols, index=pd.DatetimeIndex(t, name='time'))
            df = df[df.index.notna()].sort_index()
            df = df[~df.index.duplicated()]
            if len(df) < 3 or not np.isfinite(df.to_numpy()).any():
                continue
            unit, coord = str(atts.get('UNITS', '') or '').strip(), ''
            if unit.split(' ')[-1].upper() in _FRAMES:       # 'nT GSE', as this app and others write it
                unit, coord = unit.rpartition(' ')[0].strip(), unit.split(' ')[-1].upper()
            df.attrs.update(kind=kind, label=v, unit=unit, instrument='CDF', rate='', probe='', level='', coord=coord)
            out[v] = df
        if not out:
            raise NoData("the file has no time series with one value or a 3-component vector per time",
                         "Choose another CDF file, or load the data from the SDC with the form.")
        return out
    finally:
        os.unlink(path)


# Mission events (burst segments, survey regions, mode changes)

SDC_EVENTS = "https://lasp.colorado.edu/mms/sdc/public/service/latis/mms_events_view.csv"


def sdc_events(start: datetime, end: datetime) -> pd.DataFrame:
    """Events from the SDC events database that start in [start, end).

    Columns: start, end (datetime64), type, sc ('mms' for the whole formation
    or 'mms1'..'mms4') and description, the SITL comment for burst segments.
    The same service backs mms_load_brst_segments / mms_load_sroi_segments in PySPEDAS.
    """
    query = ("?start_time_utc,end_time_utc,event_type,sc_id,description"
             f"&start_time_utc>={start:%Y-%m-%dT%H:%M:%S}&start_time_utc<{end:%Y-%m-%dT%H:%M:%S}")
    r = _ask_sdc(SDC_EVENTS + query)
    # Not clean CSV: a comment can hold commas, quotes and line breaks. A record starts with its two times
    time_ = r'(\d{4}-\d\d-\d\dT[\d:.]+)Z?'
    parts = re.split(rf'^{time_},{time_},([^,\n]*),([^,\n]*),?', r.text, flags=re.MULTILINE)[1:]
    records = [(*parts[k:k + 4], ' '.join(parts[k + 4].split()).strip('" ')) for k in range(0, len(parts), 5)]
    df = pd.DataFrame(records, columns=['start', 'end', 'type', 'sc', 'description'])
    for c in ('start', 'end'):
        df[c] = pd.to_datetime(df[c], format='ISO8601')
    return df.sort_values('start', ignore_index=True)


def burst_intervals(events: pd.DataFrame) -> pd.DataFrame:
    """Merge back-to-back burst segments that share a SITL comment into one interval."""
    seg = events[events['type'] == 'burst_segment'].sort_values('start')
    out = []
    for row in seg.itertuples(index=False):
        if out and row.description == out[-1]['comment'] and row.start <= out[-1]['end'] + pd.Timedelta(seconds=1):
            out[-1]['end'] = max(out[-1]['end'], row.end)
            out[-1]['segments'] += 1
        else:
            out.append({'start': row.start, 'end': row.end, 'segments': 1, 'comment': row.description})
    return pd.DataFrame(out, columns=['start', 'end', 'segments', 'comment'])


# OMNI solar wind (CDAWeb)

CDAWEB_REST = "https://cdaweb.gsfc.nasa.gov/WS/cdasr/1/dataviews/sp_phys/datasets"
# 1-min OMNI, time-shifted to the bow shock nose (King and Papitashvili 2005)
OMNI_VARS = {
    'F': 'B', 'BX_GSE': 'Bx', 'BY_GSM': 'By_GSM', 'BZ_GSM': 'Bz_GSM', 'flow_speed': 'V',
    'Vx': 'Vx', 'Vy': 'Vy', 'Vz': 'Vz', 'proton_density': 'n', 'T': 'T', 'Pressure': 'Pdyn',
    'Beta': 'beta', 'Mach_num': 'M_A', 'Mgs_mach_num': 'M_ms', 'BSN_x': 'BSN_x', 'BSN_y': 'BSN_y',
    'BSN_z': 'BSN_z', 'SYM_H': 'SYM_H',
}
OMNI_DIR = CACHE_DIR / 'omni'


def _omni_day(day: datetime) -> Optional[pd.DataFrame]:
    """One UTC day of 1-min OMNI from the CDAWeb REST service, fill values as NaN. None when there are no data."""
    import cdflib
    t0 = day.strftime('%Y%m%dT000000Z')
    t1 = (day + timedelta(days=1)).strftime('%Y%m%dT000000Z')
    url = f"{CDAWEB_REST}/OMNI_HRO_1MIN/data/{t0},{t1}/{','.join(OMNI_VARS)}"
    try:
        with _cdaweb_requests:
            r = _session().get(url, params={'format': 'cdf'}, headers={'Accept': 'application/json'}, timeout=HTTP_TIMEOUT)
        if r.status_code != 404:
            r.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise explained(e, "OMNI solar wind at CDAWeb") from e
    if r.status_code == 404:  # CDAWeb answers 404 for a range with no data
        return None
    files = [f['Name'] for f in r.json().get('FileDescription', []) if f.get('Name')]
    if not files:
        return None
    fd, tmp_path = tempfile.mkstemp(suffix='.cdf')
    os.close(fd)
    try:
        _save_url(files[0], tmp_path)
        with _reading(f"OMNI of {day:%Y-%m-%d}"):
            cdf = cdflib.CDF(tmp_path)
            zvars = set(cdf.cdf_info().zVariables)
            times = _epoch_to_datetime64(cdf.varget('Epoch'))
            cols = {}
            for var, name in OMNI_VARS.items():
                if var not in zvars:
                    continue
                v = np.asarray(cdf.varget(var), dtype=np.float64)
                fill = cdf.varattsget(var).get('FILLVAL')
                if fill is not None:
                    v[np.isclose(v, float(np.asarray(fill).ravel()[0]))] = np.nan
                v[np.abs(v) >= 9.99e4] = np.nan   # fill values are runs of 9s
                cols[name] = v
    finally:
        os.unlink(tmp_path)
    df = pd.DataFrame(cols, index=pd.DatetimeIndex(times, name='time'))
    for name in ('B', 'Bx', 'By_GSM', 'Bz_GSM', 'BSN_x', 'BSN_y', 'BSN_z'):
        if name in df:
            df.loc[df[name].abs() >= 9999, name] = np.nan
    for name, bad in (('n', 999), ('Pdyn', 99), ('M_A', 999), ('M_ms', 99), ('V', 9999), ('T', 9.99e6)):
        if name in df:
            df.loc[df[name] >= bad, name] = np.nan
    return df


def _omni_cached(day: datetime) -> Optional[pd.DataFrame]:
    """One day of OMNI from the disk cache or CDAWeb; None when it is not published yet. The last 60 days are fetched
    again after 12 hours, since OMNI runs one to two months behind and fills in late."""
    path = OMNI_DIR / f"omni_1min_{day:%Y%m%d}.pkl"
    recent = (datetime.now() - day).days < 60
    if path.exists() and (not recent or time.time() - path.stat().st_mtime < 12 * 3600):
        if (df := _unpickled(path)) is not None:
            return df
    df = _omni_day(day)
    if df is None:
        return None
    OMNI_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    return df


def load_omni(start: datetime, end: datetime) -> pd.DataFrame:
    """1-min OMNI solar wind and indices for [start, end]."""
    days = pd.date_range(start.date(), end, freq='D').to_pydatetime()
    frames = [df for df in in_parallel(_omni_cached, days) if df is not None]
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype='float64') for c in OMNI_VARS.values()},
                            index=pd.DatetimeIndex([], name='time'))
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated()].loc[np.datetime64(start):np.datetime64(end)]
