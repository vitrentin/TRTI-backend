import os
import time
import pandas as pd
import folium
import matplotlib.colors as mcolors
from typing import Dict, Optional, List, Tuple
from services.trajectory_service import (
    load_and_prepare_parquet,
    prepare_dataframe,
    process_route_representative,
    dynamic_downsample_rdp,
    get_osrm_region_config,
    apply_osrm_map_matching_with_streets,
    manage_osrm_container,
    refine_street_segments
)

def generate_benchmark_map(
    dataset_name: str, 
    medoid_out: pd.DataFrame, 
    medoid_in: pd.DataFrame, 
    rdp_out: pd.DataFrame, 
    rdp_in: pd.DataFrame, 
    osrm_out: pd.DataFrame, 
    osrm_in: pd.DataFrame, 
    streets_df: pd.DataFrame
) -> None:
    f"""
    Generates a Folium map plotting the trajectory refinement layers for both outbound and inbound trips.
    Saves the output as a local HTML file.
    """
    if medoid_out.empty and medoid_in.empty:
        print("Warning: No medoid data available to generate the map.")
        return

    combined_medoid: pd.DataFrame = pd.concat([df for df in [medoid_out, medoid_in] if not df.empty])
    center_lat: float = float(combined_medoid['latitude'].mean())
    center_lon: float = float(combined_medoid['longitude'].mean())
    m: folium.Map = folium.Map(location=[center_lat, center_lon], zoom_start=13)

    def add_layer(df_out: pd.DataFrame, df_in: pd.DataFrame, layer_name: str, c_out: str, c_in: str, show: bool = False, is_point: bool = False) -> None:
        f"""
        Helper function to add line or point layers for outbound and inbound trips.
        """
        if not df_out.empty:
            pts_out: List[List[float]] = df_out[['latitude', 'longitude']].dropna().values.tolist()
            fg_out = folium.FeatureGroup(name=f"{layer_name} (Outbound)", show=show).add_to(m)
            if is_point:
                for lat, lon in pts_out:
                    folium.CircleMarker([lat, lon], radius=4, color="#000", weight=1, fill=True, fill_color=c_out, fill_opacity=1).add_to(fg_out)
            else:
                folium.PolyLine(pts_out, color=c_out, weight=5).add_to(fg_out)

        if not df_in.empty:
            pts_in: List[List[float]] = df_in[['latitude', 'longitude']].dropna().values.tolist()
            fg_in = folium.FeatureGroup(name=f"{layer_name} (Inbound)", show=show).add_to(m)
            if is_point:
                for lat, lon in pts_in:
                    folium.CircleMarker([lat, lon], radius=4, color="#000", weight=1, fill=True, fill_color=c_in, fill_opacity=1).add_to(fg_in)
            else:
                folium.PolyLine(pts_in, color=c_in, weight=5).add_to(fg_in)

    # 1. Medoid Layer
    add_layer(medoid_out, medoid_in, "1. Spatial Medoid", "#0984e3", "#6c5ce7", show=False)

    # 2. RDP Layer
    add_layer(rdp_out, rdp_in, "2. RDP Simplification (Lines)", "#e67e22", "#8e44ad", show=False)
    add_layer(rdp_out, rdp_in, "2. RDP Simplification (Nodes)", "#e67e22", "#8e44ad", show=False, is_point=True)

    # 3. OSRM Matched Layer
    add_layer(osrm_out, osrm_in, "3. OSRM Matched Route", "#27ae60", "#2980b9", show=True)

    # 4. Streets Layer
    if not streets_df.empty:
        fg_streets = folium.FeatureGroup(name="4. Complete OSRM Segregated Streets", show=True).add_to(m)
        colors: List[str] = list(mcolors.TABLEAU_COLORS.values())
        for idx, row in streets_df.iterrows():
            c: str = colors[idx % len(colors)]
            coords: List[Tuple[float, float]] = [(pt[0], pt[1]) for pt in row['geometry']]
            folium.PolyLine(coords, color=c, weight=8, opacity=0.8, popup=row.get('name', 'Unknown')).add_to(fg_streets)

    folium.LayerControl(collapsed=False).add_to(m)
    
    clean_name: str = dataset_name.replace(' ', '_').replace('(', '').replace(')', '').lower()
    filename: str = f"{clean_name}_map_complete.html"
    m.save(filename)
    print(f"Complete map successfully generated and saved as: {filename}")

def robust_data_loader(filepath: str, target_route: Optional[str] = None) -> pd.DataFrame:
    f"""
    Attempts to load the telemetry file as a Parquet. If it fails due to format issues, 
    it falls back to reading it as a CSV or GZIP file and applies the standard preparation.
    """
    if not os.path.exists(filepath):
        print(f"Error: The file {filepath} does not exist.")
        return pd.DataFrame()

    try:
        return load_and_prepare_parquet(filepath, target_route)
    except Exception as e:
        print(f"Warning: Parquet decoding failed for {filepath}. Attempting CSV fallback...")
        try:
            is_gzip: bool = False
            with open(filepath, 'rb') as f:
                is_gzip = (f.read(2) == b'\x1f\x8b')
            
            df: pd.DataFrame = pd.read_csv(filepath, compression="gzip" if is_gzip else "infer")
            
            if target_route and 'linha' in df.columns:
                df = df[df['linha'] == target_route]
                
            return prepare_dataframe(df)
        except Exception as fallback_error:
            print(f"Error: CSV fallback also failed. The file might be corrupted. Details: {fallback_error}")
            return pd.DataFrame()

def benchmark_pipeline(
    dataset_name: str,
    file_path: str,
    term_a_lat: float,
    term_a_lon: float,
    term_b_lat: float,
    term_b_lon: float,
    target_route: Optional[str] = None
) -> Dict[str, float]:
    f"""
    Executes the complete trajectory refinement pipeline for both outbound and inbound trips,
    and measures the execution time for each computational stage.
    """
    print(f"\n--- Starting Benchmark for: {dataset_name} ---")
    metrics: Dict[str, float] = {}

    # Stage 0: Data Loading and Preprocessing
    print("Loading telemetry data...")
    t0_load: float = time.perf_counter()
    raw_df: pd.DataFrame = robust_data_loader(filepath=file_path, target_route=target_route)
    t1_load: float = time.perf_counter()
    metrics['data_loading_sec'] = t1_load - t0_load
    print(f"Loaded {len(raw_df)} points in {metrics['data_loading_sec']:.4f} seconds.")

    if raw_df.empty:
        print("Error: Empty dataframe. Aborting benchmark.")
        return metrics

    # Stage 1: Spatial Medoid Extraction
    print("Extracting spatial medoid (Outbound & Inbound)...")
    t0_medoid: float = time.perf_counter()
    medoid_out, medoid_in, rep_trip_complete, valid_trips = process_route_representative(
        df=raw_df,
        term_a_lat=term_a_lat,
        term_a_lon=term_a_lon,
        term_b_lat=term_b_lat,
        term_b_lon=term_b_lon,
        radius_m=150.0
    )
    t1_medoid: float = time.perf_counter()
    metrics['medoid_extraction_sec'] = t1_medoid - t0_medoid
    print(f"Medoid extraction finished in {metrics['medoid_extraction_sec']:.4f} seconds.")
    print(f"Total Medoid Points: Outbound={len(medoid_out)}, Inbound={len(medoid_in)}")

    if medoid_out.empty and medoid_in.empty:
        print("Error: Could not extract any valid medoids. Aborting benchmark.")
        return metrics

    # Stage 2: Topological Quantization (RDP)
    print("Applying RDP topological quantization to both directions...")
    t0_rdp: float = time.perf_counter()
    rdp_out: pd.DataFrame = dynamic_downsample_rdp(df=medoid_out, epsilon_m=1.0) if not medoid_out.empty else pd.DataFrame()
    rdp_in: pd.DataFrame = dynamic_downsample_rdp(df=medoid_in, epsilon_m=1.0) if not medoid_in.empty else pd.DataFrame()
    t1_rdp: float = time.perf_counter()
    metrics['rdp_quantization_sec'] = t1_rdp - t0_rdp
    print(f"RDP compressed paths in {metrics['rdp_quantization_sec']:.4f} seconds.")
    print(f"Total RDP Points: Outbound={len(rdp_out)}, Inbound={len(rdp_in)}")

    # Stage 3: Infrastructural Map-Matching (OSRM)
    print("Performing OSRM map-matching and street aggregation...")
    region_config: Dict[str, str] = get_osrm_region_config(rdp_out if not rdp_out.empty else rdp_in)
    osrm_url: str = region_config.get("url", "http://localhost:5000")
    container_name: str = region_config.get("container_name", "")
    
    if container_name:
        manage_osrm_container(container_name, "start", test_url=osrm_url)
    
    t0_osrm: float = time.perf_counter()
    match_out: pd.DataFrame = pd.DataFrame()
    st_out: pd.DataFrame = pd.DataFrame()
    match_in: pd.DataFrame = pd.DataFrame()
    st_in: pd.DataFrame = pd.DataFrame()
    refined_streets: pd.DataFrame = pd.DataFrame()
    
    try:
        if not rdp_out.empty:
            match_out, st_out = apply_osrm_map_matching_with_streets(
                downsampled_df=rdp_out, osrm_url=osrm_url, batch_size=80, search_radius=20
            )
        if not rdp_in.empty:
            match_in, st_in = apply_osrm_map_matching_with_streets(
                downsampled_df=rdp_in, osrm_url=osrm_url, batch_size=80, search_radius=20
            )
            
        # Combine both directional street fragments and refine them into a complete route
        all_streets: pd.DataFrame = pd.concat([st_out, st_in], ignore_index=True)
        refined_streets = refine_street_segments(all_streets)
        
        t1_osrm: float = time.perf_counter()
        metrics['osrm_matching_sec'] = t1_osrm - t0_osrm
        print(f"OSRM Map-Matching (Full Trip) finished in {metrics['osrm_matching_sec']:.4f} seconds.")
    except Exception as e:
        print(f"OSRM matching failed: {e}")
        metrics['osrm_matching_sec'] = 0.0

    # Total pipeline execution (excluding data load)
    metrics['total_pipeline_sec'] = metrics.get('medoid_extraction_sec', 0) + \
                                    metrics.get('rdp_quantization_sec', 0) + \
                                    metrics.get('osrm_matching_sec', 0)
    
    print(f"Total Pipeline Execution Time: {metrics['total_pipeline_sec']:.4f} seconds.")
    
    # Generate visual HTML map
    print("Generating HTML visualization...")
    generate_benchmark_map(
        dataset_name=dataset_name,
        medoid_out=medoid_out,
        medoid_in=medoid_in,
        rdp_out=rdp_out,
        rdp_in=rdp_in,
        osrm_out=match_out,
        osrm_in=match_in,
        streets_df=refined_streets
    )
    
    return metrics

if __name__ == "__main__":
    # ---------------------------------------------------------
    # Configuration Section: Insert your paths and coordinates
    # ---------------------------------------------------------
    
    # Unicamp Configuration
    UNICAMP_FILE_PATH: str = "C:/Users/User/Documents/Rotas/export_location_all_devices_2025-11-26_to_2025-11-27.csv"
    UNICAMP_TERM_A_LAT: float = -22.8213  # Replace with exact Unicamp Terminal A latitude
    UNICAMP_TERM_A_LON: float = -47.0676  # Replace with exact Unicamp Terminal A longitude
    UNICAMP_TERM_B_LAT: float = -22.8227  # Replace with exact Unicamp Terminal B latitude
    UNICAMP_TERM_B_LON: float = -47.0690  # Replace with exact Unicamp Terminal B longitude

    # Curitiba Configuration (Route 040)
    CURITIBA_FILE_PATH: str = "C:/Users/User/Documents/Rotas/curitiba_marco.parquet"
    CURITIBA_ROUTE: str = "040"
    CURITIBA_TERM_A_LAT: float = -25.4009 # Replace with exact Curitiba Terminal A latitude
    CURITIBA_TERM_A_LON: float = -49.3302 # Replace with exact Curitiba Terminal A longitude
    CURITIBA_TERM_B_LAT: float = -25.5126 # Replace with exact Curitiba Terminal B latitude
    CURITIBA_TERM_B_LON: float = -49.2952 # Replace with exact Curitiba Terminal B longitude

    print("=== TRAJECTORY REFINEMENT BENCHMARK ===")
    
    # Run Unicamp Benchmark
    try:
        unicamp_metrics: Dict[str, float] = benchmark_pipeline(
            dataset_name="Unicamp Campus",
            file_path=UNICAMP_FILE_PATH,
            term_a_lat=UNICAMP_TERM_A_LAT,
            term_a_lon=UNICAMP_TERM_A_LON,
            term_b_lat=UNICAMP_TERM_B_LAT,
            term_b_lon=UNICAMP_TERM_B_LON
        )
    except FileNotFoundError:
        print(f"File not found: {UNICAMP_FILE_PATH}. Skipping Unicamp benchmark.")

    # Run Curitiba Benchmark
    try:
        curitiba_metrics: Dict[str, float] = benchmark_pipeline(
            dataset_name="URBS Curitiba (Route 040)",
            file_path=CURITIBA_FILE_PATH,
            term_a_lat=CURITIBA_TERM_A_LAT,
            term_a_lon=CURITIBA_TERM_A_LON,
            term_b_lat=CURITIBA_TERM_B_LAT,
            term_b_lon=CURITIBA_TERM_B_LON,
            target_route=CURITIBA_ROUTE
        )
    except FileNotFoundError:
        print(f"File not found: {CURITIBA_FILE_PATH}. Skipping Curitiba benchmark.")