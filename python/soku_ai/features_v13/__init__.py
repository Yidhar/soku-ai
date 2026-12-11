"""Feature functions for model v13, independent of any network (each with a batched numpy version and a
one-item plain-Python version that agree; tests/test_features_v13.py):

  geometry   true attack-box geometry of objects (union of all boxes incl. rotated ones, own facing for the x
             speed), fighter hurt / attack box distances
  threat     live-threat rule (EXT_OBJ_V2 collision state, v1 fallback), contact inputs, 4-sector threat radar
  weather    weather state / mechanics (static table in soku_ai.weather_table), Cloudy card cost
  triggers   trigger kind one-hot
  flags      verified attack-flag bits

Measurements: tools/measure_features_v13.py."""
