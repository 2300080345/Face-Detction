# bgc_dashboard_auto.py
import os
import requests
import pandas as pd
import xarray as xr
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# -------------------------------
# 1. Download ARGO index
# -------------------------------
INDEX_URL = "https://data-argo.ifremer.fr/dac/argo_bio-profile_index.txt"
INDEX_FILE = "argo_bio-profile_index.txt"

if not os.path.exists(INDEX_FILE):
    r = requests.get(INDEX_URL)
    with open(INDEX_FILE, "wb") as f:
        f.write(r.content)

# Load index
df_index = pd.read_csv(INDEX_FILE, sep=';', header=None, names=['file','date','size'])
df_index['url'] = "https://data-argo.ifremer.fr/dac/" + df_index['file']

# -------------------------------
# 2. Download latest N NetCDF files
# -------------------------------
DATA_DIR = "bgc_data"
os.makedirs(DATA_DIR, exist_ok=True)
N_FILES = 10  # adjust as needed

local_files = []
for file_url in df_index['url'].head(N_FILES):
    local_path = os.path.join(DATA_DIR, os.path.basename(file_url))
    if not os.path.exists(local_path):
        r = requests.get(file_url)
        with open(local_path, "wb") as f:
            f.write(r.content)
    local_files.append(local_path)

# -------------------------------
# 3. Load data into DataFrame
# -------------------------------
dfs = []
for nc_file in local_files:
    ds = xr.open_dataset(nc_file)
    if 'OXYGEN' not in ds.variables:
        continue
    df = pd.DataFrame({
        "LATITUDE": ds['LATITUDE'].values.flatten(),
        "LONGITUDE": ds['LONGITUDE'].values.flatten(),
        "DATE": pd.to_datetime(ds['JULD'].values.flatten(), unit='D', origin=pd.Timestamp('1950-01-01')),
        "DEPTH": ds['PRES_ADJUSTED'].values.flatten(),
        "OXYGEN": ds['OXYGEN'].values.flatten(),
        "OXYGEN_QC": ds['OXYGEN_QC'].values.flatten().astype(str)
    })
    df = df[df['OXYGEN_QC']=='1']  # only good QC
    dfs.append(df)

df_all = pd.concat(dfs, ignore_index=True)

# -------------------------------
# 4. Streamlit UI
# -------------------------------
st.title("🌊 BGC Argo Dashboard (Auto Download)")

# Sidebar filters
st.sidebar.header("Filters")
lat_range = st.sidebar.slider("Latitude Range", float(df_all['LATITUDE'].min()), float(df_all['LATITUDE'].max()),
                              (float(df_all['LATITUDE'].min()), float(df_all['LATITUDE'].max())))
lon_range = st.sidebar.slider("Longitude Range", float(df_all['LONGITUDE'].min()), float(df_all['LONGITUDE'].max()),
                              (float(df_all['LONGITUDE'].min()), float(df_all['LONGITUDE'].max())))
depth_range = st.sidebar.slider("Depth Range (dbar)", float(df_all['DEPTH'].min()), float(df_all['DEPTH'].max()),
                                (float(df_all['DEPTH'].min()), float(df_all['DEPTH'].max())))
date_range = st.sidebar.date_input("Date Range", [df_all['DATE'].min().date(), df_all['DATE'].max().date()])

df_filtered = df_all[
    (df_all['LATITUDE'].between(*lat_range)) &
    (df_all['LONGITUDE'].between(*lon_range)) &
    (df_all['DEPTH'].between(*depth_range)) &
    (df_all['DATE'].between(pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])))
]

st.write(f"Showing {len(df_filtered)} measurements after filtering.")

# -------------------------------
# 5. Map of floats
# -------------------------------
st.subheader("Float Locations 🌐")
fig_map = px.scatter_mapbox(
    df_filtered,
    lat="LATITUDE",
    lon="LONGITUDE",
    color="OXYGEN",
    color_continuous_scale="Viridis",
    zoom=2,
    mapbox_style="carto-positron",
    hover_data=["DEPTH", "DATE"]
)
st.plotly_chart(fig_map, use_container_width=True)

# -------------------------------
# 6. Vertical Profile
# -------------------------------
st.subheader("Vertical Profile 🧭")
if st.checkbox("Show vertical profile", value=True):
    fig_profile = go.Figure()
    for date in df_filtered['DATE'].dt.date.unique():
        df_date = df_filtered[df_filtered['DATE'].dt.date==date]
        fig_profile.add_trace(go.Scatter(
            x=df_date['OXYGEN'],
            y=df_date['DEPTH'],
            mode='lines+markers',
            name=str(date),
            line=dict(width=1)
        ))
    fig_profile.update_yaxes(autorange="reversed", title_text="Depth (dbar)")
    fig_profile.update_xaxes(title_text="Oxygen (µmol/kg)")
    st.plotly_chart(fig_profile, use_container_width=True)

# -------------------------------
# 7. Time Series
# -------------------------------
st.subheader("Time Series ⏱")
if st.checkbox("Show time series", value=True):
    fig_time = px.scatter(
        df_filtered,
        x="DATE",
        y="OXYGEN",
        color="DEPTH",
        color_continuous_scale="Viridis",
        labels={"OXYGEN": "Oxygen (µmol/kg)"}
    )
    st.plotly_chart(fig_time, use_container_width=True)