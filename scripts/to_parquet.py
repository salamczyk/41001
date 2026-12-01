"""Convert the crimes CSV to Parquet with proper types (run once after get_crimes.sh)."""
import sys, duckdb
src, dst = sys.argv[1], sys.argv[2]
duckdb.sql(f"""
COPY (
  SELECT id::BIGINT AS id, case_number, date::TIMESTAMP AS date, block, iucr, primary_type, description,
         location_description, arrest::BOOLEAN AS arrest, domestic::BOOLEAN AS domestic,
         beat::VARCHAR AS beat, district::VARCHAR AS district, ward::INTEGER AS ward,
         community_area::INTEGER AS community_area, fbi_code, x_coordinate::DOUBLE AS x_coordinate,
         y_coordinate::DOUBLE AS y_coordinate, year::INTEGER AS year, updated_on::TIMESTAMP AS updated_on,
         latitude::DOUBLE AS latitude, longitude::DOUBLE AS longitude
  FROM read_csv('{src}', header=true, all_varchar=true)
) TO '{dst}' (FORMAT parquet, COMPRESSION zstd)
""")
print(duckdb.sql(f"select count(*) from '{dst}'").fetchall())
