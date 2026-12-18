"""Building inventory for Amman: OpenStreetMap footprints (osmnx) mapped to the RC
archetypes, or a synthetic test city of the same structure for development runs.

Archetype assignment (documented assumptions, varied in sensitivity analyses):
  * storeys from OSM 'building:levels' where tagged; otherwise sampled from the
    empirical distribution of tagged buildings in the same area;
  * 1-3 storeys -> A1 (low-rise, pre-code), 4-6 -> A2 (pre-code) or A3 (code),
    7+ -> A4 (code); share of code-designed mid-rise = P_CODE_MID;
  * occupants = footprint area x storeys / AREA_PER_PERSON.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .hazard import to_xy

ARCH_IDS = ['A1-2S-pre', 'A2-4S-pre', 'A3-4S-code', 'A4-8S-code']
P_CODE_MID = 0.45
AREA_PER_PERSON = 30.0

# Greater Amman core bounding box (west, south, east, north)
AMMAN_BBOX = (35.80, 31.88, 36.02, 32.05)


def assign_archetypes(levels, rng, p_code_mid=P_CODE_MID):
    lv = np.asarray(levels)
    k = np.where(lv <= 3, 0, np.where(lv >= 7, 3, 1))
    mid = k == 1
    k[mid] = np.where(rng.random(mid.sum()) < p_code_mid, 2, 1)
    return k


def from_osm(bbox=AMMAN_BBOX, rng=None):
    import osmnx as ox
    rng = np.random.default_rng(0) if rng is None else rng
    west, south, east, north = bbox
    gdf = ox.features_from_bbox((west, south, east, north), tags={'building': True})
    gdf = gdf[gdf.geometry.geom_type.isin(['Polygon', 'MultiPolygon'])].copy()
    g_m = gdf.to_crs(epsg=32636)                      # UTM 36N
    area = g_m.geometry.area.values
    cent = gdf.geometry.representative_point()
    lon, lat = cent.x.values, cent.y.values
    lv_raw = pd.to_numeric(gdf.get('building:levels', pd.Series(index=gdf.index, dtype=float)), errors='coerce').values
    tagged = np.isfinite(lv_raw) & (lv_raw >= 1) & (lv_raw <= 40)
    levels = lv_raw.copy()
    if tagged.sum() > 50:
        pool = np.round(lv_raw[tagged]).astype(int)
        levels[~tagged] = rng.choice(pool, (~tagged).sum())
    else:
        levels[~tagged] = rng.choice([1, 2, 3, 4, 4, 5, 5, 6, 8], (~tagged).sum())
    df = pd.DataFrame(dict(lon=lon, lat=lat, area_m2=area, levels=np.round(levels).astype(int),
                           levels_tagged=tagged))
    df = df[(df.area_m2 > 30) & (df.area_m2 < 20000)].reset_index(drop=True)
    return df


NON_OCCUPIED = {'roof', 'carport', 'garage', 'garages', 'shed', 'construction', 'ruins', 'kiosk', 'hut',
                'container', 'greenhouse', 'service', 'transformer_tower', 'water_tower', 'bunker',
                'parking', 'storage_tank', 'toilets', 'cabin', 'tent'}
LOW_TYPES = {'house', 'detached', 'villa', 'bungalow', 'semidetached_house', 'farm', 'terrace'}


def from_osm_csv(path, rng=None):
    """Inventory from scripts/extract_amman_buildings.py output.
    Untagged storeys are sampled from tagged buildings in the same stratum
    (building-type group x footprint-area tercile)."""
    rng = np.random.default_rng(0) if rng is None else rng
    d = pd.read_csv(path, low_memory=False)
    d = d[~d.building.isin(NON_OCCUPIED)]
    d = d[(d.area_m2 > 30) & (d.area_m2 < 20000)].reset_index(drop=True)
    grp = np.where(d.building.isin(LOW_TYPES), 'low', 'other')
    q = np.quantile(d.area_m2, [1 / 3, 2 / 3])
    abin = np.digitize(d.area_m2, q)
    strat = pd.Series(grp).astype(str) + '_' + pd.Series(abin).astype(str)
    lv = d.levels.values.astype(float)
    tagged = d.levels_tagged.values.astype(bool)
    for st in strat.unique():
        m = (strat == st).values
        pool = np.round(lv[m & tagged]).astype(int)
        if len(pool) < 30:
            pool = np.round(lv[tagged]).astype(int)
        need = m & ~tagged
        lv[need] = rng.choice(pool, need.sum())
    d['levels'] = np.clip(np.round(lv), 1, 40).astype(int)
    d['stratum'] = strat.values
    return d[['lon', 'lat', 'area_m2', 'levels', 'levels_tagged', 'building', 'stratum']]


def synthetic(n=20000, rng=None, bbox=AMMAN_BBOX):
    """Clustered synthetic inventory for code development (NOT used for results)."""
    rng = np.random.default_rng(1) if rng is None else rng
    west, south, east, north = bbox
    centres = np.c_[rng.uniform(west, east, 12), rng.uniform(south, north, 12)]
    c = centres[rng.integers(0, 12, n)]
    lon = np.clip(c[:, 0] + rng.normal(0, 0.02, n), west, east)
    lat = np.clip(c[:, 1] + rng.normal(0, 0.015, n), south, north)
    levels = rng.choice([1, 2, 3, 4, 4, 5, 5, 6, 8, 10], n)
    area = np.exp(rng.normal(np.log(250), 0.6, n))
    return pd.DataFrame(dict(lon=lon, lat=lat, area_m2=area, levels=levels, levels_tagged=False))


def finalize(df, rng, grid_km=0.6, p_code_mid=P_CODE_MID):
    df = df.copy()
    df['k'] = assign_archetypes(df.levels.values, rng, p_code_mid)
    df['arch'] = [ARCH_IDS[i] for i in df.k]
    df['occ'] = np.maximum(1.0, df.area_m2 * df.levels / AREA_PER_PERSON)
    x, y = to_xy(df.lon.values, df.lat.values)
    df['x'], df['y'] = x, y
    gx = np.floor((x - x.min()) / grid_km).astype(int)
    gy = np.floor((y - y.min()) / grid_km).astype(int)
    key = gx * 10000 + gy
    uniq, node = np.unique(key, return_inverse=True)
    df['node'] = node
    gxy = np.c_[(uniq // 10000 + 0.5) * grid_km + x.min(), (uniq % 10000 + 0.5) * grid_km + y.min()]
    return df, gxy
