from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.geometry import Point


@dataclass(frozen=True)
class LayerSpec:
    key: str
    label: str
    relpath: Path


LAYER_SPECS: list[LayerSpec] = [
    LayerSpec(
        key="takuchi",
        label="宅地造成等工事規制区域",
        relpath=Path("takuchi") / "岡山県_宅地造成等工事規制区域.shp",
    ),
    LayerSpec(
        key="tokutei",
        label="特定盛土等規制区域",
        relpath=Path("tokutei") / "岡山県_特定盛土等規制区域.shp",
    ),
]

"""
dagaフォルダに格納されているのは岡山県のShapefileデータで、宅地区域と特定盛土区域のレイヤが投影座標系で格納されている。
コマンドライン引数では緯度経度を受け取り、それを投影座標系に変換して、宅地区域と特定盛土区域のポリゴンに該当するかを判定する。
"""
# Shapfileを読み込んで、GeoDataFrameに変換し、Pythonが読み込める形にする。
def _load_layer(shp_path: Path, *, target_epsg: int | None = None) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(shp_path)
    """
    Shapefileを読み込んで、GeoPandasのGeoDataFrameに変換する。
    ------------------------------------------------------------
    Shaepefileとは、地理空間データ(地図上の位置情報)を保存する形式で、ESRIが策定した事実上の標準で、
    GISソフトヤGeoPandasで広く使われている。
    Shapefileの必須ファイル
    - .shp: データ本体 : ジオメトリを格納
    - .shx: インデックス: .shpへの高速アクセス用索引
    - .dbf: 属性データ: 各ポリゴンに付随する属性を格納
    """

    if gdf.empty:
        return gdf
    """
    GeoDataFrameに変換できなかった場合は早期リターン
    """

    # .prjがあれば通常は自動で入る。無い場合は判定できないのでエラーにする。
    if gdf.crs is None:
        raise ValueError(f"CRSが不明です（.prjが無い可能性）: {shp_path}")
    """
    CRSはどんな座標なのかを決めるもの
    これが無ければ座標変換ができない
    """
    # 念のためgeometryが無い行を除外
    gdf = gdf[gdf.geometry.notna()].copy()
    return gdf
    """
    geometryが欠損している行を除外して、クリーンなデータを返す。
    gdf.geometry.notna()でgeometry列がNoneでない行をTrueにするブール配列
    結果としてgeometryが存在する行だけが残り、元のデータを変更せずに新しいGeoDataFrameを作成する。
    """


def _point_in_crs(latitude: float, longitude: float, target_crs) -> Point:
    """
    コマンドライン引数で渡された緯度経度を、投影座標系に変換したPointを返す。
    """
    s = gpd.GeoSeries([Point(float(longitude), float(latitude))], crs="EPSG:4326").to_crs(target_crs)
    return s.iloc[0]


def _candidate_rows_by_sindex(gdf: gpd.GeoDataFrame, geom) -> gpd.GeoDataFrame:
    """
    空間インデックスで候補を絞り込む
    ------------------------------------------------------------
    区域は点Aから点Dに囲まれた四角形の中に存在する。
    ポリゴンとはそういった囲まれた区域のこと。
    空間インデックスは各ポリゴンを階層的に管理している。
    これにより、捜索対象のポリゴンを空間インデックスによって絞り込める。
    """
    try:
        sindex = gdf.sindex 
        """
        gdfに格納されている空間インデックスを取得する。
        """
        idx = sindex.query(geom, predicate="intersects")
        """
        空間インデックスを使って、交差する可能性のあるポリゴンのインデックスを取得している。
        """
        return gdf.iloc[idx]
    except Exception:
        return gdf
    """
    空間インデックスが取得できなかった場合は全件返す
    """

def point_in_layer(
    gdf: gpd.GeoDataFrame,
    *,
    latitude: float,
    longitude: float,
) -> tuple[bool, gpd.GeoDataFrame]:
    """
   コマンドライン引数で受け取った座標が、宅地造成区域や特定盛土区域の中にあるかを判定する。
    """
    point = _point_in_crs(latitude, longitude, gdf.crs)
    """
    コマンドライン引数で受け取った緯度経度を、投影座標系に変換したPointを取得する。
    """

    candidates = _candidate_rows_by_sindex(gdf, point)
    """
    空間インデックスを使って、受け取った座標の近くにあるポリゴンだけを候補として抽出する。 
    """
    if candidates.empty:
        return False, candidates

    # covers: 境界上も True（contains は境界上が False になりやすい）
    mask = candidates.geometry.covers(point)
    """
    候補のポリゴンが、受け取った座標を含むかを判定する。
    """
    matched = candidates[mask]
    return (not matched.empty), matched


def within_radius_in_layer(
    gdf: gpd.GeoDataFrame,
    *,
    latitude: float,
    longitude: float,
    radius_m: float,
) -> tuple[bool, gpd.GeoDataFrame]:
    """
    点から半径 radius_m(m) 以内にレイヤのジオメトリがあるか。
    - 投影座標系（メートル）ならそのまま計算
    - 地理座標系（度）なら EPSG:3857 に一旦変換（簡易）
    """
    work = gdf
    if getattr(work.crs, "is_geographic", False):
        work = work.to_crs(epsg=3857)

    point = _point_in_crs(latitude, longitude, work.crs)
    buf = point.buffer(float(radius_m))

    candidates = _candidate_rows_by_sindex(work, buf)
    if candidates.empty:
        return False, candidates

    matched = candidates[candidates.geometry.intersects(buf)]
    return (not matched.empty), matched


def _safe_record(gdf_row: Any) -> dict[str, Any]:
    """
    GeoDataFrameの1行をJSON向けdictにする（geometryは除外）。
    """
    d = dict(gdf_row)
    d.pop("geometry", None)
    return d


def run(
    latitude: float,
    longitude: float,
    *,
    data_dir: Path,
    as_json: bool,
    radius_m: float,
) -> int:
    results: dict[str, Any] = {
        "input": {"latitude": latitude, "longitude": longitude},
        "radius_m": radius_m,
        "matched": {},
    }

    any_hit = False
    near_hits: dict[str, bool] = {}
    for spec in LAYER_SPECS:
        shp_path = data_dir / spec.relpath
        if not shp_path.exists():
            raise FileNotFoundError(f"Shapefileが見つかりません: {shp_path}")

        # 距離判定（m）に使うため、まずは元のCRS（平面直角等）を維持して読み込む
        gdf = _load_layer(shp_path, target_epsg=None)
        hit, matched = point_in_layer(gdf, latitude=latitude, longitude=longitude)
        near_hit, near_matched = within_radius_in_layer(
            gdf,
            latitude=latitude,
            longitude=longitude,
            radius_m=radius_m,
        )
        any_hit = any_hit or hit
        near_hits[spec.key] = near_hit

        entry: dict[str, Any] = {
            "hit": hit,
            "count": int(len(matched)),
            "within_radius_hit": near_hit,
            "within_radius_count": int(len(near_matched)),
        }
        if hit:
            # 代表1件だけ属性を出す（必要なら全件に変更可能）
            entry["example_properties"] = _safe_record(matched.iloc[0])

        results["matched"][spec.key] = {
            "label": spec.label,
            **entry,
        }

    near_takuchi = bool(near_hits.get("takuchi", False))
    near_tokutei = bool(near_hits.get("tokutei", False))
    if near_takuchi and near_tokutei:
        near_summary = "宅地・特定どちらも該当"
    elif near_takuchi:
        near_summary = "宅地のみ"
    elif near_tokutei:
        near_summary = "特定のみ"
    else:
        near_summary = "どちらも該当なし"

    if as_json:
        results["within_radius_summary"] = near_summary
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        # 要件の3行出力
        print(
            f"- 宅地造成等工事規制区域: {'該当あり' if results['matched']['takuchi']['hit'] else '該当なし'}"
        )
        print(f"- 特定盛土等規制区域: {'該当あり' if results['matched']['tokutei']['hit'] else '該当なし'}")
        print(f"- 半径{int(radius_m)}m以内 : {near_summary}")

    return 0 if any_hit else 2


def main(argv: list[str] | None = None) -> int:
    # Windowsコンソール等での文字化け対策（可能な範囲でUTF-8に寄せる）
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    p = argparse.ArgumentParser(
        description="入力した緯度経度が、岡山県の宅地造成等工事規制区域 / 特定盛土等規制区域に該当するか判定します。",
    )
    p.add_argument("latitude", type=float, help="緯度（例: 34.6619）")
    p.add_argument("longitude", type=float, help="経度（例: 133.9350）")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Shapefileを格納している data ディレクトリ（デフォルト: ./data）",
    )
    p.add_argument("--json", action="store_true", help="JSON形式で出力")
    p.add_argument(
        "--radius-m",
        type=float,
        default=500.0,
        help="半径(m)以内の近傍判定（デフォルト: 500）",
    )

    args = p.parse_args(argv)

    if not (-90.0 <= args.latitude <= 90.0):
        print("エラー: 緯度は -90〜90 の範囲で指定してください", file=sys.stderr)
        return 1
    if not (-180.0 <= args.longitude <= 180.0):
        print("エラー: 経度は -180〜180 の範囲で指定してください", file=sys.stderr)
        return 1

    try:
        return run(
            args.latitude,
            args.longitude,
            data_dir=args.data_dir,
            as_json=args.json,
            radius_m=args.radius_m,
        )
    except Exception as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
