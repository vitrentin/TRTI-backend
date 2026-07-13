import os
import tempfile
import shutil
import pandas as pd
import folium
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import JSONResponse, HTMLResponse, Response
from services.state import app_state
from services.trajectory_service import load_and_prepare_parquet, prepare_dataframe
import random
import matplotlib.colors as mcolors
import io

router = APIRouter(tags=["Data Import & Maps"])

@router.get("/api/export/csv")
def download_trajectories_csv() -> Response:
    f"""
    Exports the complete representative trip (medoid) and the map-matched route (OSRM) 
    into a single CSV file, structured for heat map comparison analysis.
    """
    if app_state.medoid_out.empty and app_state.medoid_in.empty:
        raise HTTPException(status_code=400, detail="Representative medoid routes are not available.")
        
    if app_state.osrm_out.empty and app_state.osrm_in.empty:
        raise HTTPException(status_code=400, detail="Map-matched OSRM routes are not available.")

    # Prepare outbound medoid dataframe
    medoid_out: pd.DataFrame = app_state.medoid_out.copy()
    if not medoid_out.empty:
        medoid_out['source'] = 'medoid'
        medoid_out['direction'] = 'outbound'

    # Prepare inbound medoid dataframe
    medoid_in: pd.DataFrame = app_state.medoid_in.copy()
    if not medoid_in.empty:
        medoid_in['source'] = 'medoid'
        medoid_in['direction'] = 'inbound'

    # Prepare outbound OSRM dataframe
    osrm_out: pd.DataFrame = app_state.osrm_out.copy()
    if not osrm_out.empty:
        osrm_out['source'] = 'osrm'
        osrm_out['direction'] = 'outbound'

    # Prepare inbound OSRM dataframe
    osrm_in: pd.DataFrame = app_state.osrm_in.copy()
    if not osrm_in.empty:
        osrm_in['source'] = 'osrm'
        osrm_in['direction'] = 'inbound'

    # Concatenate all available dataframes
    dataframes: List[pd.DataFrame] = [df for df in [medoid_out, medoid_in, osrm_out, osrm_in] if not df.empty]
    combined_df: pd.DataFrame = pd.concat(dataframes, ignore_index=True)

    # Filter columns to keep the dataset clean for spatial analysis
    target_columns: List[str] = ['latitude', 'longitude', 'source', 'direction']
    if 'timestamp' in combined_df.columns:
        target_columns.append('timestamp')
        
    available_columns: List[str] = [col for col in target_columns if col in combined_df.columns]
    final_export_df: pd.DataFrame = combined_df[available_columns]

    # Convert the dataframe to a CSV format in memory
    csv_buffer: io.StringIO = io.StringIO()
    final_export_df.to_csv(csv_buffer, index=False)

    return Response(
        content=csv_buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=trajectory_comparison_heatmap.csv"}
    )

@router.post("/api/inspect")
def inspect_parquet(file: UploadFile = File(...)) -> JSONResponse:
    f"""
    Inspects an uploaded Parquet file to extract unique routes ('linha') and vehicles ('veiculo').
    """
    file_extension: str = os.path.splitext(file.filename)[1].lower()
    if file_extension != '.parquet':
        raise HTTPException(status_code=400, detail="Only Parquet files can be inspected.")

    temp_path: str = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name
            
        df: pd.DataFrame = pd.read_parquet(temp_path)
        routes: List[str] = sorted(df['linha'].dropna().astype(str).unique().tolist()) if 'linha' in df.columns else []
        vehicles: List[str] = sorted(df['veiculo'].dropna().astype(str).unique().tolist()) if 'veiculo' in df.columns else []
        os.remove(temp_path)
        
        return JSONResponse(content={"routes": routes, "vehicles": vehicles})
    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/upload")
def upload_file(
    file: UploadFile = File(...), 
    target_route: Optional[str] = Form(None), 
    target_vehicle: Optional[str] = Form(None)
    ) -> JSONResponse:
    f"""
    Receives a telemetry file, applies Parquet or CSV preprocessing, and stores it 
    in the application state.
    """
    file_extension: str = os.path.splitext(file.filename)[1].lower()
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path: str = temp_file.name
            
        is_gzip: bool = False
        with open(temp_path, 'rb') as f:
            is_gzip = (f.read(2) == b'\x1f\x8b')
            
        if file.filename.endswith(".parquet"): 
            app_state.raw_df = load_and_prepare_parquet(temp_path, target_route, target_vehicle)
        else: 
            app_state.raw_df = prepare_dataframe(pd.read_csv(temp_path, compression="gzip" if is_gzip else "infer"))
        os.remove(temp_path)

        app_state.medoid_out = pd.DataFrame()
        app_state.medoid_in = pd.DataFrame()

        app_state.rdp_out = pd.DataFrame()
        app_state.rdp_in = pd.DataFrame()

        app_state.osrm_out = pd.DataFrame()
        app_state.osrm_in = pd.DataFrame()

        app_state.streets_df = pd.DataFrame()
        app_state.raw_trips = []
        app_state.terminals = {}
        
        sample_df: pd.DataFrame = app_state.raw_df.head(100).copy()
        for col in sample_df.select_dtypes(include=['datetime64[ns, UTC]', 'datetime64[ns]']).columns: 
            sample_df[col] = sample_df[col].astype(str)
            
        print("Data successfully loaded into application state.")
        return JSONResponse(content={
            "message": "File processed", 
            "total_rows": len(app_state.raw_df), 
            "columns": app_state.raw_df.columns.tolist(), 
            "sample": sample_df.to_dict(orient="records")
        })
    except Exception as e:
        print(f"Error during file upload: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
@router.get("/api/map/raw", response_class=HTMLResponse)
def get_raw_map() -> HTMLResponse:
    f"""
    Generates a Folium map using the default OpenStreetMap background to ensure 
    vivid colors. Overlays removed spike points in red with high opacity.
    """
    target_df: pd.DataFrame = app_state.raw_df if not app_state.raw_df.empty else app_state.raw_df
    
    if target_df.empty or 'latitude' not in target_df.columns: 
        print("Awaiting data to generate the raw map.")
        return HTMLResponse(content="<div>Awaiting data...</div>")
        
    plot_df: pd.DataFrame = target_df.sample(n=min(15000, len(target_df)))
    
    # Removed the 'tiles' parameter to restore the default colorful OpenStreetMap
    m: folium.Map = folium.Map(
        location=[float(plot_df['latitude'].median()), float(plot_df['longitude'].median())], 
        zoom_start=13
    )
    
    fg_raw = folium.FeatureGroup(name="Valid Points", show=True).add_to(m)
    for lat, lon in plot_df[['latitude', 'longitude']].dropna().values.tolist(): 
        folium.CircleMarker(location=[lat, lon], radius=5, color="#2980b9", fill=True, fill_opacity=1.0, weight=0).add_to(fg_raw)
        
    # Inject JavaScript to handle map click interactions dynamically
    click_js: str = """<script>setTimeout(function() { var map = window[Object.keys(window).filter(k => k.startsWith('map_'))[0]]; document.getElementById(map.getContainer().id).style.cursor = 'crosshair'; map.on('click', function(e) { window.parent.postMessage({ type: 'map_click', lat: e.latlng.lat, lng: e.latlng.lng }, "*"); }); }, 1000);</script>"""
    m.get_root().html.add_child(folium.Element(click_js))
    folium.LayerControl(collapsed=False).add_to(m)
    
    print("Raw map successfully generated with default colors.")
    return HTMLResponse(content=m.get_root().render())

@router.get("/api/map/medoid", response_class=HTMLResponse)
def get_medoid_map(current_step: int = Query(4)) -> HTMLResponse:
    f"""
    Plots the trajectory phases dynamically. Separates Outbound, Inbound, and Complete routes
    with distinct colors for each step, ensuring both line and point geometries are available.
    Uses default OpenStreetMap tiles for rich colors.
    """
    if app_state.medoid_out.empty and app_state.medoid_in.empty:
        print("No valid routes available to plot medoid map.")
        return HTMLResponse(content="<div>No valid route calculated yet.</div>")
        
    center_lat: float = float(pd.concat([app_state.medoid_out, app_state.medoid_in])['latitude'].mean())
    center_lon: float = float(pd.concat([app_state.medoid_out, app_state.medoid_in])['longitude'].mean())
    
    # Removed the 'tiles' parameter to restore the default colorful OpenStreetMap
    m: folium.Map = folium.Map(
        location=[center_lat, center_lon], 
        zoom_start=12
    )

    if current_step <= 6:
        fg_raw = folium.FeatureGroup(name="Raw Trips Context", show=True).add_to(m)
        for trip in random.sample(app_state.raw_trips, min(len(app_state.raw_trips), 40)):
            folium.PolyLine(trip[['latitude', 'longitude']].dropna().values.tolist(), color="#bdc3c7", weight=2, opacity=0.4).add_to(fg_raw)

    def add_directional_layers(df_out: pd.DataFrame, df_in: pd.DataFrame, layer_name: str, show_active: bool, c_out: str, c_in: str, c_comp: str) -> None:
        f"""
        Dynamically adds Line and Point FeatureGroups for Outbound, Inbound, and Complete segments.
        """
        if df_out.empty and df_in.empty: 
            return
        
        out_pts: List[List[float]] = []
        if not df_out.empty:
            out_pts = df_out[['latitude', 'longitude']].dropna().values.tolist()
            fg_out_line = folium.FeatureGroup(name=f"{layer_name} - Outbound trip (Line)", show=show_active).add_to(m)
            folium.PolyLine(out_pts, color=c_out, weight=5).add_to(fg_out_line)
            fg_out_pts = folium.FeatureGroup(name=f"{layer_name} - Outbound trip (Points)", show=False).add_to(m)
            for lat, lon in out_pts: 
                folium.CircleMarker([lat, lon], radius=5, color="#000", weight=1, fill=True, fill_color=c_out, fill_opacity=1).add_to(fg_out_pts)

        in_pts: List[List[float]] = []
        if not df_in.empty:
            in_pts = df_in[['latitude', 'longitude']].dropna().values.tolist()
            fg_in_line = folium.FeatureGroup(name=f"{layer_name} - Inbound (Line)", show=show_active).add_to(m)
            folium.PolyLine(in_pts, color=c_in, weight=5).add_to(fg_in_line)
            fg_in_pts = folium.FeatureGroup(name=f"{layer_name} - Inbound (Points)", show=False).add_to(m)
            for lat, lon in in_pts: 
                folium.CircleMarker([lat, lon], radius=5, color="#000", weight=1, fill=True, fill_color=c_in, fill_opacity=1).add_to(fg_in_pts)

        comp_pts: List[List[float]] = (out_pts if not df_out.empty else []) + (in_pts if not df_in.empty else [])
        fg_comp_line = folium.FeatureGroup(name=f"{layer_name} - Complete (Line)", show=False).add_to(m)
        folium.PolyLine(comp_pts, color=c_comp, weight=6, dash_array="10,10").add_to(fg_comp_line)
        fg_comp_pts = folium.FeatureGroup(name=f"{layer_name} - Complete (Points)", show=False).add_to(m)
        for lat, lon in comp_pts:
            folium.CircleMarker([lat, lon], radius=5, color="#000", weight=1, fill=True, fill_color=c_comp, fill_opacity=1).add_to(fg_comp_pts)

    add_directional_layers(app_state.medoid_out, app_state.medoid_in, "3. Orig Medoid", current_step == 4, "#0984e3", "#6c5ce7", "#2d3436")
    add_directional_layers(app_state.rdp_out, app_state.rdp_in, "4. RDP Simpl.", current_step == 7, "#e67e22", "#8e44ad", "#34495e")

    if current_step >= 8 and not app_state.osrm_out.empty:
        add_directional_layers(app_state.osrm_out, app_state.osrm_in, "5. OSRM Nodes", True, "#27ae60", "#2980b9", "#f1c40f")

    if current_step >= 5 and not app_state.streets_df.empty:
        fg_streets = folium.FeatureGroup(name="5. OSRM Segregated Streets", show=True).add_to(m)
        colors: List[str] = list(mcolors.TABLEAU_COLORS.values())
        for idx, row in app_state.streets_df.iterrows():
            c: str = colors[idx % len(colors)]
            coords: List[tuple] = [(pt[0], pt[1]) for pt in row['geometry']]
            folium.PolyLine(coords, color=c, weight=8, opacity=0.9, popup=row['name']).add_to(fg_streets)
    
    folium.LayerControl(collapsed=False).add_to(m)
    
    print(f"Medoid map generated dynamically for step {current_step} with default colors.")
    return HTMLResponse(content=m.get_root().render())

@router.get("/api/map/download")
def download_map(current_step: int = Query(8)) -> Response:
    f"""
    Generates the map for the requested stage and returns it as an HTML file for direct download.
    """
    html_response: HTMLResponse = get_medoid_map(current_step)
    
    if not isinstance(html_response, HTMLResponse):
        raise HTTPException(status_code=500, detail="Failed to generate map HTML")
        
    return Response(
        content=html_response.body,
        media_type="text/html",
        headers={"Content-Disposition": f"attachment; filename=trajectory_simulation_step_{current_step}.html"}
    )