import json
import polars as pl
import sys
import os
import requests
from datetime import datetime, timezone
import scipy.integrate as spint

# WARMUP/COOLDOWN MARGIN - 
# The data in the region [start, start + ∆T], [finish - ∆T, finish] 
# will be ignored in the extimation of the Joule / tokens metric
# Note: this should be longer than the completion-time of the requests 
#       and enough to get the hardware working at full capacity.
WARMUP_COOLDOWN_MARGIN = 120. # 120 seconds

QUESTDB_ENDPOINT = "https://timeseriesdbfrancesco.dev.rd.areasciencepark.it"

# >> python 02-extract-metrics.py BENCHMARK-DIR
# >> python 02-extract-metrics.py ../00-benchmark/benchmark-0


# --- hard coded
MODEL_NAME = "Qwen3.6"
GPU = 4
#


OUTPUT_PATH = sys.argv[1]
SETTINGS_FILE = OUTPUT_PATH + "/settings.json"
TOKS_STATS_PATH = lambda model_name : f"{OUTPUT_PATH}/llm_grouped_stats_{model_name}.csv"
OUTPUT_FILE = OUTPUT_PATH + "/energies_per_tokens_Joules.json"

QUERIES = lambda start_qdb_format, finish_qdb_format : {
"nvidia_smi" : f"""
    SELECT timestamp, index, power_draw, utilization_memory, temperature_gpu, utilization_gpu
    FROM nvidia_smi
    WHERE '{start_qdb_format}' < timestamp AND timestamp < '{finish_qdb_format}'
    AND index={GPU}
    """,
"ipmi_power" : f"""
    SELECT timestamp, value, host, psu_id, type, unit
    FROM ipmi_power
    WHERE 
        '{start_qdb_format}' < timestamp AND timestamp < '{finish_qdb_format}'
""",
"cpu" : f"""
    SELECT timestamp, package_power_watt, ram_power_watt
    FROM turbostat
    WHERE 
        '{start_qdb_format}' < timestamp AND timestamp < '{finish_qdb_format}'
        AND cpu='-'
"""
}



def get_table_data(filename, query: str) -> pl.DataFrame:
    #filename = str(filename)
    #if os.path.exists(filename):
    #    return pl.read_ipc(filename)
    response = requests.get(f"{QUESTDB_ENDPOINT}/exec", params={"query": query},
                            verify=False, timeout=60)
    response.raise_for_status()
    payload = response.json()
    df = pl.DataFrame(payload["dataset"], schema=[c["name"] for c in payload["columns"]],
                      orient="row")
    if "timestamp" in df.columns:
        df = df.with_columns(
            pl.col("timestamp").str.strptime(pl.Datetime, "%Y-%m-%dT%H:%M:%S%.fZ", strict=False))
    #df.write_ipc(filename)
    return df


def ts_to_questdb_dt_format(ts, delta_seconds=0):
    ts += delta_seconds
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    second = dt.second if len(str(dt.second)) == 2 else '0' + str(dt.second)
    minute = dt.minute if len(str(dt.minute)) == 2 else '0' + str(dt.minute)
    hour = dt.hour     if len(str(dt.hour)) == 2 else '0' + str(dt.hour)
    day = dt.day       if len(str(dt.day)) == 2 else '0' + str(dt.day)
    month = dt.month   if len(str(dt.month)) == 2 else '0' + str(dt.month)
    ts = f"{dt.year}-{month}-{day}T{hour}:{minute}:{second}Z"
    return ts


def get_sensor_df(start_s, finish_s):
    qs = QUERIES(ts_to_questdb_dt_format(start_s), ts_to_questdb_dt_format(finish_s))
    DB = {}
    for key in qs.keys():
        q = qs[key]
        DB[key] = get_table_data("",q)
        DB[key] = DB[key].rename({"timestamp": "Datetime"})
        DB[key] = DB[key].with_columns(
        (pl.col("Datetime").dt.timestamp("us") // 1e6).alias("Timestamp")
    ).sort("Timestamp")
    return DB


def calculate_energy_per_token(
    model_name      : str
):
    # Read local data
    toks_stats = pl.read_csv(TOKS_STATS_PATH(model_name))
    start, finish = min(toks_stats["t_start"]), max(toks_stats["t_end"])
    start += WARMUP_COOLDOWN_MARGIN
    finish -= WARMUP_COOLDOWN_MARGIN
    # I filter on t_start and not mixing t_start and t_finish
    # because this way I get a centered extimate of the tokens
    # generated during the time window.
    # Indeed the tokens generated and the energy are computed on two
    # slightly shifted time windows, but their average is the same.
    toks_stats = toks_stats.filter(
        (pl.col("t_start") > start) & (pl.col("t_start") < finish)
        ) # Sorting is not needed

    # Query database to get sensor_df in relevant time-window
    sensors_df = get_sensor_df(start, finish)

    # Calculate the energy used by the active gpu (sanity checks will be ran separately)
    gpu_energies_J = calc_gpu_energies_J(sensors_df["nvidia_smi"])
    # TODO : save these results in a file (or don't...)
    active_gpu_energy_J = max(gpu_energies_J.values())
    cpu_energy_J, ram_energy_J = calc_cpu_ram_energy_J(sensors_df["cpu"])
    total_energy_J = active_gpu_energy_J + cpu_energy_J + ram_energy_J
    total_completion_tokens = toks_stats["completion_tokens"].sum()
    avg_energy_per_token = total_energy_J / total_completion_tokens
    return avg_energy_per_token


def calc_gpu_energies_J(measures):
    gpu_energies_J = dict()
    for gpu_index in set(measures["index"]):
        subm = measures.filter(pl.col("index") == gpu_index).sort("Timestamp")
        gpu_energy_J = spint.trapezoid(subm["power_draw"], subm["Timestamp"], axis=-1)
        gpu_energies_J[gpu_index] = gpu_energy_J
    return gpu_energies_J

def calc_cpu_ram_energy_J(measures):
    cpu_en_J = spint.trapezoid(measures["package_power_watt"], measures["Timestamp"], axis=-1)
    ram_en_J = spint.trapezoid(measures["ram_power_watt"], measures["Timestamp"], axis=-1)
    return cpu_en_J, ram_en_J

#----------------------------------


#with open(SETTINGS_FILE, "r") as file:
#    settings = json.load(file)
#    model_names = settings["models"]

model_names = [MODEL_NAME]

energies_per_token = dict()
for model_name in model_names:
    energies_per_token[model_name] = calculate_energy_per_token(model_name)

with open(OUTPUT_FILE, "w") as file:
    json.dump(energies_per_token, file)
