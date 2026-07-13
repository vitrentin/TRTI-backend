import pandas as pd
import numpy as np
import math
import requests
import polyline
from scipy.spatial import cKDTree
from typing import List, Dict, Any, Optional, Tuple
from requests.exceptions import ConnectionError, Timeout
import subprocess
import time

# Load Data Functions

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    f"""
    Standardize the DataFrame columns (timestamp, latitude, longitude) and sorts it.
    """
    clean_df: pd.DataFrame = df.copy()
    
    column_mapping: Dict[str, str] = {
        'lat': 'latitude', 
        'lon': 'longitude', 
        'ts': 'timestamp'
    }

    clean_df = clean_df.rename(columns={k: v for k, v in column_mapping.items() if k in clean_df.columns})
    
    required_cols: List[str] = ['latitude', 'longitude', 'timestamp']

    for col in required_cols:
        if col not in clean_df.columns:
            print(f"Error: Required column '{col}' is missing")
            raise ValueError(f"Missing required column: {col}")
            
    clean_df['timestamp'] = pd.to_datetime(clean_df['timestamp'], utc=True, errors='coerce')
    
    if 'veiculo' in clean_df.columns:
        clean_df = clean_df.sort_values(by=['veiculo', 'timestamp']).reset_index(drop=True)
    else:
        clean_df = clean_df.sort_values(by=['timestamp']).reset_index(drop=True)

    print("Dataframe standardized and ordered chronologically.")  
    return clean_df

def load_and_prepare_parquet(
    filepath: str, 
    target_route: Optional[str] = None, 
    target_vehicle: Optional[str] = None
    ) -> pd.DataFrame:
    f"""
    Load telemetry data from a Parquet file, applies optional filters, and standardizes columns.
    """
    df: pd.DataFrame = pd.read_parquet(filepath)
    if target_route and 'linha' in df.columns: 
        df = df[df['linha'] == target_route]
    if target_vehicle and 'veiculo' in df.columns: 
        df = df[df['veiculo'] == target_vehicle]
    return prepare_dataframe(df)

# Medoid Functions

def extract_directional_trips(
    df: pd.DataFrame, 
    start_lat: float, 
    start_lon: float, 
    end_lat: float, 
    end_lon: float, 
    radius_m: float = 150.0
    ) -> List[pd.DataFrame]:
    f"""
    Extract continuous trips dynamically using a circular state machine.
    Delays the closure of the trip until the vehicle LEAVES the destination terminal,
    ensuring that complex internal U-turns and maneuvers are preserved.
    """
    earth_r: float = 6371000.0
    lats: np.ndarray = np.radians(df['latitude'].to_numpy())
    lons: np.ndarray = np.radians(df['longitude'].to_numpy())
    s_lat: float = math.radians(start_lat)
    s_lon: float = math.radians(start_lon)
    e_lat: float = math.radians(end_lat)
    e_lon: float = math.radians(end_lon)

    a_start: np.ndarray = np.sin((lats - s_lat)/2.0)**2 + math.cos(s_lat) * np.cos(lats) * np.sin((lons - s_lon)/2.0)**2
    dist_start: np.ndarray = earth_r * (2.0 * np.arcsin(np.sqrt(a_start)))

    a_end: np.ndarray = np.sin((lats - e_lat)/2.0)**2 + math.cos(e_lat) * np.cos(lats) * np.sin((lons - e_lon)/2.0)**2
    dist_end: np.ndarray = earth_r * (2.0 * np.arcsin(np.sqrt(a_end)))

    in_start: np.ndarray = dist_start <= radius_m
    in_end: np.ndarray = dist_end <= radius_m

    trips: List[pd.DataFrame] = []
    state: str = 'WAIT_START'
    start_idx: int = 0

    for i in range(len(df)):
        if state == 'WAIT_START':
            if in_start[i]:
                state = 'IN_START'
                start_idx = i 
        elif state == 'IN_START':
            if in_start[i]:
                start_idx = i 
            else:
                state = 'EN_ROUTE'
        elif state == 'EN_ROUTE':
            if in_start[i]:
                state = 'IN_START'
                start_idx = i
            elif in_end[i]:
                state = 'IN_END'
        elif state == 'IN_END':
            if not in_end[i]:
                trip_df: pd.DataFrame = df.iloc[start_idx : i].copy()
                if len(trip_df) >= 5: 
                    trips.append(trip_df)
                
                if in_start[i]:
                    state = 'IN_START'
                    start_idx = i
                else:
                    state = 'WAIT_START'

    if state == 'IN_END':
        trip_df = df.iloc[start_idx : len(df)].copy()
        if len(trip_df) >= 5:
            trips.append(trip_df)

    return trips

def get_medoid(
    trips: List[pd.DataFrame], 
    max_points: int = 100
    ) -> int:
    f"""
    Quickly computes the medoid of a list of trips using KDTree mean distance.
    Subsamples to a maximum of 40 trips to guarantee lightning-fast execution for presentations.
    """
    n_trips: int = len(trips)
    if n_trips == 0: 
        return -1
    if n_trips == 1: 
        return 0

    calc_trips: List[pd.DataFrame] = trips
    original_indices: List[int] = list(range(n_trips))
    
    if n_trips > 40:
        import random
        sampled: List[Tuple[int, pd.DataFrame]] = random.sample(list(enumerate(trips)), 40)
        original_indices = [s[0] for s in sampled]
        calc_trips = [s[1] for s in sampled]
        n_trips = 40

    downsampled_coords: List[np.ndarray] = []
    trees: List[cKDTree] = []
    
    for t in calc_trips:
        coords: np.ndarray = np.radians(t[['latitude', 'longitude']].to_numpy())
        if len(coords) > max_points:
            coords = coords[np.linspace(0, len(coords) - 1, max_points).astype(int)]
        downsampled_coords.append(coords)
        trees.append(cKDTree(coords))

    dist_matrix: np.ndarray = np.zeros((n_trips, n_trips))
    for i in range(n_trips):
        for j in range(i + 1, n_trips):
            d1: float = float(np.mean(trees[j].query(downsampled_coords[i])[0]))
            d2: float = float(np.mean(trees[i].query(downsampled_coords[j])[0]))
            dist: float = (d1 + d2) / 2.0
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist

    best_local_idx: int = int(np.argmin(np.sum(dist_matrix, axis=1)))
    return original_indices[best_local_idx]

def process_route_representative(
    df: pd.DataFrame, 
    term_a_lat: float, 
    term_a_lon: float, 
    term_b_lat: float, 
    term_b_lon: float,
    radius_m: float = 150.0
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]:
    f"""
    Orchestrates extraction and medoid finding optimally for presentation speed.
    """
    # Extracts directional trips using the provided radius dynamically
    outbound_trips: List[pd.DataFrame] = extract_directional_trips(df, term_a_lat, term_a_lon, term_b_lat, term_b_lon, radius_m=radius_m)
    inbound_trips: List[pd.DataFrame] = extract_directional_trips(df, term_b_lat, term_b_lon, term_a_lat, term_a_lon, radius_m=radius_m)
    
    if not outbound_trips and not inbound_trips:
        raise ValueError("No trips extracted. Verify the terminal coordinates on the map.")

    best_out_idx: int = get_medoid(outbound_trips) if outbound_trips else -1
    best_in_idx: int = get_medoid(inbound_trips) if inbound_trips else -1
    
    out_df: pd.DataFrame = outbound_trips[best_out_idx] if best_out_idx >= 0 else pd.DataFrame()
    in_df: pd.DataFrame = inbound_trips[best_in_idx] if best_in_idx >= 0 else pd.DataFrame()
    
    valid_medoids: List[pd.DataFrame] = [d for d in [out_df, in_df] if not d.empty]
    
    if not valid_medoids:
        raise ValueError("Failed to create a representative trip.")
        
    rep_trip_complete: pd.DataFrame = pd.concat(valid_medoids, ignore_index=True)
    all_valid_trips: List[pd.DataFrame] = outbound_trips + inbound_trips
    
    return out_df, in_df, rep_trip_complete, all_valid_trips

# RDP Functions

def _perpendicular_distance(
    pt: np.ndarray, 
    line_start: np.ndarray, 
    line_end: np.ndarray
    ) -> float:
    f"""
    Calculates the perpendicular distance from a point to a line segment using equirectangular projection.
    """
    earth_radius: float = 6371000.0 
    
    lat1: float = float(math.radians(line_start[0]))
    lon1: float = float(math.radians(line_start[1]))
    lat2: float = float(math.radians(line_end[0]))
    lon2: float = float(math.radians(line_end[1]))
    lat3: float = float(math.radians(pt[0]))
    lon3: float = float(math.radians(pt[1]))
    
    x1: float = lon1 * math.cos((lat1 + lat3) / 2.0)
    y1: float = lat1
    x2: float = lon2 * math.cos((lat2 + lat3) / 2.0)
    y2: float = lat2
    x3: float = lon3 * math.cos((lat3 + lat3) / 2.0)
    y3: float = lat3
    
    dx: float = x2 - x1
    dy: float = y2 - y1
    
    if dx == 0.0 and dy == 0.0:
        return float(np.sqrt((x3 - x1)**2 + (y3 - y1)**2) * earth_radius)
        
    numerator: float = abs(dy * x3 - dx * y3 + x2 * y1 - y2 * x1)
    denominator: float = float(math.sqrt(dx**2 + dy**2))
    
    return float((numerator / denominator) * earth_radius)

def _rdp_recursive(points: np.ndarray, epsilon: float) -> List[int]:
    f"""
    Recursive execution of the Ramer-Douglas-Peucker simplification algorithm.
    """
    dmax: float = 0.0
    index: int = 0
    end: int = len(points) - 1
    
    for i in range(1, end):
        d: float = _perpendicular_distance(points[i], points[0], points[end])
        if d > dmax:
            index = i
            dmax = d
            
    if dmax > epsilon:
        left_indices: List[int] = _rdp_recursive(points[:index + 1], epsilon)
        right_indices: List[int] = _rdp_recursive(points[index:], epsilon)
        return left_indices[:-1] + [idx + index for idx in right_indices]
    else:
        return [0, end]
    
def dynamic_downsample_rdp(df: pd.DataFrame, epsilon_m: float = 1.0) -> pd.DataFrame:
    f"""
    Downsamples a trajectory using the Ramer-Douglas-Peucker algorithm with a guaranteed spatial tolerance.
    """
    route_df: pd.DataFrame = df.copy().reset_index(drop=True)
    if len(route_df) <= 2:
        return route_df
        
    coords: np.ndarray = route_df[['latitude', 'longitude']].to_numpy()
    keep_indices: List[int] = _rdp_recursive(coords, epsilon_m)
    
    return route_df.iloc[keep_indices].reset_index(drop=True)

# OSRM Functions

OSRM_REGIONS_CONFIG: Dict[str, Dict[str, Any]] = {
    "sul": {
        "min_lat": -34.0, "max_lat": -22.5, 
        "min_lon": -58.0, "max_lon": -48.0, 
        "url": "http://localhost:5001",
        "container_name": "osrm-sul" 
    },
    "sudeste": {
        "min_lat": -25.5, "max_lat": -14.0, 
        "min_lon": -53.0, "max_lon": -39.0, 
        "url": "http://localhost:5000",
        "container_name": "osrm-sudeste" 
    }
}

def get_osrm_region_config(df: pd.DataFrame) -> Dict[str, Any]:
    f"""
    Determines the appropriate regional OSRM server configuration based on the trajectory center.
    Returns the full dictionary including URL and container name.
    """
    if df.empty or 'latitude' not in df.columns or 'longitude' not in df.columns:
        return OSRM_REGIONS_CONFIG["sudeste"]
        
    centroid_lat: float = float(df['latitude'].median())
    centroid_lon: float = float(df['longitude'].median())
    
    for _, config in OSRM_REGIONS_CONFIG.items():
        if (config["min_lat"] <= centroid_lat <= config["max_lat"]) and \
           (config["min_lon"] <= centroid_lon <= config["max_lon"]):
            return config
            
    return OSRM_REGIONS_CONFIG["sudeste"]

def manage_osrm_container(container_name: str, action: str, test_url: str = "") -> None:
    f"""
    Manages the Docker container for the OSRM server.
    Includes an active HTTP health check ping to prevent connection errors.
    """
    if not container_name:
        return

    try:
        if action == 'start':
            status = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", container_name],
                capture_output=True,
                text=True
            )
            if status.stdout.strip() != "true":
                print(f"Starting OSRM container: {container_name}...")
                subprocess.run(["docker", "start", container_name], check=True)

            if test_url:
                print(f"Waiting for OSRM API to initialize at {test_url}...")
                for _ in range(20):  
                    try:
                        res: requests.Response = requests.get(f"{test_url}/route/v1/driving/0,0;0,0", timeout=1)
                        if res:
                            print(f"OSRM container {container_name} is ready!")
                            break
                    except requests.exceptions.ConnectionError:
                        time.sleep(1)
                        
        elif action == 'stop':
            print(f"Stopping OSRM container: {container_name}...")
            subprocess.run(["docker", "stop", container_name], check=True)
            
    except Exception as e:
        print(f"Docker management failed for {container_name}: {e}")
        
def calculate_segment_length(geometry: List[Tuple[float, float]]) -> float:
    f"""
    Calculates the total geographic length of a coordinate sequence in meters using Haversine formula.
    """
    if not geometry or len(geometry) < 2:
        return 0.0
        
    total_dist: float = 0.0
    earth_radius: float = 6371000.0
    
    for i in range(len(geometry) - 1):
        lat1: float = math.radians(geometry[i][0])
        lon1: float = math.radians(geometry[i][1])
        lat2: float = math.radians(geometry[i+1][0])
        lon2: float = math.radians(geometry[i+1][1])
        
        dlat: float = lat2 - lat1
        dlon: float = lon2 - lon1
        
        a: float = math.sin(dlat / 2.0)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0)**2
        dist: float = earth_radius * (2.0 * math.asin(math.sqrt(a)))
        total_dist += dist
        
    return total_dist

def apply_osrm_map_matching_with_streets(
    downsampled_df: pd.DataFrame, 
    osrm_url: str, 
    batch_size: int = 80, 
    search_radius: int = 20
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    f"""
    Transmits the route to OSRM Match API to perform map-matching on the real road network.
    """
    matched_coordinates: List[List[float]] = []
    street_segments: List[Dict[str, Any]] = []
    
    step: int = batch_size - 1 
    
    for i in range(0, len(downsampled_df) - 1, step):
        batch: pd.DataFrame = downsampled_df.iloc[i : i + batch_size]
        coords_str: str = ";".join([f"{row['longitude']:.6f},{row['latitude']:.6f}" for _, row in batch.iterrows()])
        radiuses: str = ";".join([str(search_radius)] * len(batch))
        timestamps: str = ";".join([str((i + idx) * 10) for idx in range(len(batch))])
        req_url: str = f"{osrm_url}/match/v1/driving/{coords_str}?radiuses={radiuses}&timestamps={timestamps}&geometries=polyline&overview=full&steps=true"
        
        try:
            response: requests.Response = requests.get(req_url, timeout=15)
            data: Dict[str, Any] = response.json()
            
            if data.get('code') == 'Ok' and data.get('matchings'):
                matching: Dict[str, Any] = data['matchings'][0]
                encoded_poly: str = matching['geometry']
                decoded_points: List[Tuple[float, float]] = polyline.decode(encoded_poly)
                
                if matched_coordinates and decoded_points:
                    dist_gap: float = calculate_segment_length([matched_coordinates[-1], decoded_points[0]])
                    if dist_gap > 10.0:
                        street_segments.append({'name': 'Terminal Connection', 'geometry': [matched_coordinates[-1], decoded_points[0]]})

                if i > 0 and len(decoded_points) > 0:
                    matched_coordinates.extend(decoded_points[1:])
                else:
                    matched_coordinates.extend(decoded_points)
                    
                for leg in matching.get('legs', []):
                    for route_step in leg.get('steps', []):
                        street_name: str = route_step.get('name', '')
                        if not street_name:
                            street_name = "Unnamed Road"
                            
                        step_geometry: List[Tuple[float, float]] = polyline.decode(route_step['geometry'])
                        if step_geometry:
                            if not street_segments or (street_segments and street_segments[-1]['name'] != street_name):
                                street_segments.append({'name': street_name, 'geometry': step_geometry})
                            else:
                                street_segments[-1]['geometry'].extend(step_geometry[1:])
                                
        except ConnectionError:
            raise ConnectionError(f"Connection refused by OSRM server at {osrm_url}.")
        except Timeout:
            raise Timeout(f"OSRM server at {osrm_url} timed out.")
        except Exception as e:
            print(f"OSRM Request failed at index {i}: {e}")
            
    final_matched_df: pd.DataFrame = pd.DataFrame(matched_coordinates, columns=['latitude', 'longitude'])
    streets_df: pd.DataFrame = pd.DataFrame(street_segments)
    return final_matched_df, streets_df

def refine_street_segments(streets_df: pd.DataFrame, min_length_m: float = 48.0) -> pd.DataFrame:
    f"""
    Aggregates micro street fragments and normalizes continuous name attributes to output clean road sequences.
    """
    if streets_df.empty:
        return streets_df
        
    segments: List[Dict[str, Any]] = streets_df.to_dict('records') 
    
    for seg in segments:
        seg['length'] = calculate_segment_length(seg['geometry'])
        name_lower: str = str(seg['name']).lower()
        is_unnamed: bool = not seg['name'] or "unnamed" in name_lower
        is_roundabout: bool = "rotatória" in name_lower or "roundabout" in name_lower
        is_micro: bool = seg['length'] < min_length_m
        seg['is_fragment'] = is_unnamed or is_roundabout or is_micro

    changed: bool = True
    max_iterations: int = 15
    iteration: int = 0
    
    while changed and iteration < max_iterations:
        changed = False
        iteration += 1
        
        for i in range(1, len(segments) - 1):
            seg: Dict[str, Any] = segments[i]
            if seg['is_fragment']:
                prev_seg: Dict[str, Any] = segments[i-1]
                next_seg: Dict[str, Any] = segments[i+1]
                
                if prev_seg['name'] == next_seg['name'] and not prev_seg['is_fragment']:
                    seg['name'] = prev_seg['name']
                    seg['is_fragment'] = False
                    changed = True
                else:
                    valid_prev = prev_seg if not prev_seg['is_fragment'] else None
                    valid_next = next_seg if not next_seg['is_fragment'] else None
                    
                    if valid_prev and valid_next:
                        seg['name'] = valid_prev['name'] if valid_prev['length'] >= valid_next['length'] else valid_next['name']
                        seg['is_fragment'] = False
                        changed = True
                    elif valid_prev:
                        seg['name'] = valid_prev['name']
                        seg['is_fragment'] = False
                        changed = True
                    elif valid_next:
                        seg['name'] = valid_next['name']
                        seg['is_fragment'] = False
                        changed = True

    def merge_consecutive(segs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        for s in segs:
            if not merged:
                merged.append(s)
            else:
                if merged[-1]['name'] == s['name']:
                    merged[-1]['geometry'].extend(s['geometry'][1:])
                    merged[-1]['length'] += s['length']
                else:
                    merged.append(s)
        return merged

    segments = merge_consecutive(segments)

    for i in range(len(segments)):
        if segments[i].get('is_fragment', False):
            prev_name: str = segments[i-1]['name'] if i > 0 else ""
            next_name: str = segments[i+1]['name'] if i < len(segments)-1 else ""
            if prev_name and next_name and prev_name != next_name:
                segments[i]['name'] = f"Conexão entre {prev_name} e {next_name}"
            elif prev_name:
                segments[i]['name'] = prev_name
            elif next_name:
                segments[i]['name'] = next_name
            else:
                segments[i]['name'] = "Rota Desconhecida"

    return pd.DataFrame(merge_consecutive(segments))
