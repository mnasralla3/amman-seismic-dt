"""Extract building footprints inside the Amman study box from a Geofabrik Jordan
OpenStreetMap extract (.osm.pbf; data (c) OpenStreetMap contributors, ODbL 1.0).

Usage: python scripts/extract_amman_buildings.py <jordan.osm.pbf>
Writes data/amman_buildings.csv (centroid lon/lat, footprint area m2, levels, tags)."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
import osmium
from shapely import wkb
from shapely.ops import transform
from pyproj import Transformer
from dtwin.city import AMMAN_BBOX

W, S, E, N = AMMAN_BBOX
to_utm = Transformer.from_crs('EPSG:4326', 'EPSG:32636', always_xy=True).transform
fab = osmium.geom.WKBFactory()


class Buildings(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def area(self, a):
        tags = a.tags
        if 'building' not in tags:
            return
        try:
            g = wkb.loads(fab.create_multipolygon(a), hex=True)
        except Exception:
            return
        c = g.representative_point()
        if not (W <= c.x <= E and S <= c.y <= N):
            return
        self.rows.append(dict(lon=c.x, lat=c.y, area_m2=transform(to_utm, g).area,
                              levels_raw=tags.get('building:levels'), building=tags.get('building'),
                              height_raw=tags.get('height')))


if __name__ == '__main__':
    src = sys.argv[1]
    h = Buildings()
    h.apply_file(src, locations=True, idx='flex_mem')
    df = pd.DataFrame(h.rows)
    lv = pd.to_numeric(df.levels_raw, errors='coerce')
    ht = pd.to_numeric(df.height_raw.astype(str).str.replace('m', '').str.strip(), errors='coerce')
    lv = lv.where(lv.notna(), np.round(ht / 3.2))
    df['levels'] = lv
    df['levels_tagged'] = lv.between(1, 40)
    out = os.path.join(ROOT, 'data', 'amman_buildings_raw.csv')
    df.to_csv(out, index=False)
    print(len(df), 'buildings;', int(df.levels_tagged.sum()), 'with levels/height tag ->', out)
