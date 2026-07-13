from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import pandas as pd
from services.state import app_state
from services.trajectory_service import (
    process_route_representative,
    dynamic_downsample_rdp,
    get_osrm_region_config,
    manage_osrm_container,
    apply_osrm_map_matching_with_streets,
    refine_street_segments,
)

router = APIRouter(prefix="/api/process", tags=["Processing"])

@router.post("/extract-medoid")
def extract_medoid(
    term_a_lat: float, 
    term_a_lon: float, 
    term_b_lat: float, 
    term_b_lon: float, 
    radius_m: float = 100.0
) -> JSONResponse:
    f"""
    Executes Step 3: Directional trip segmentation and spatial medoid extraction using cKDTree.
    """
    if app_state.raw_df.empty: 
        print("Error: Extraction attempted before data ingestion")
        raise HTTPException(status_code=400, detail="No raw data loaded in state.")
        
    try:
        app_state.terminals = {
            "A": {"lat": term_a_lat, "lon": term_a_lon},
            "B": {"lat": term_b_lat, "lon": term_b_lon}
        }
        
        medoid_out, medoid_in, rep_trip_complete, raw_trips_list = process_route_representative(
            app_state.raw_df, term_a_lat, term_a_lon, term_b_lat, term_b_lon, radius_m
        )
        
        app_state.medoid_out = medoid_out
        app_state.medoid_in = medoid_in
        app_state.raw_trips = raw_trips_list
        
        print("Spatial medoid extraction completed successfully.")
        return JSONResponse(content={
            "status": "success",
            "outbound_points": len(medoid_out),
            "inbound_points": len(medoid_in),
            "total_trips_extracted": len(raw_trips_list)
        })
    except Exception as e:
        print(f"Exception raised during medoid processing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
@router.post("/rdp-downsample")
def rdp_downsample(epsilon_m: float = 1.0) -> JSONResponse:
    f"""
    Executes Step 4: Topological compression via Ramer-Douglas-Peucker algorithm.
    """
    if app_state.medoid_out.empty or app_state.medoid_in.empty:
        print("Error: Compression attempted without valid backbone medoids")
        raise HTTPException(status_code=400, detail="Medoid routes must be extracted first.")
        
    try:
        # Perform geometric downsampling on both directional medoid paths
        app_state.rdp_out = dynamic_downsample_rdp(app_state.medoid_out, epsilon_m)
        app_state.rdp_in = dynamic_downsample_rdp(app_state.medoid_in, epsilon_m)
        
        print("RDP topological compression layer executed successfully.")
        return JSONResponse(content={
            "status": "success",
            "original_nodes": len(app_state.medoid_out) + len(app_state.medoid_in),
            "compressed_nodes": len(app_state.rdp_out) + len(app_state.rdp_in)
        })
    except Exception as e:
        print(f"Exception raised during RDP processing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
@router.post("/reset-rdp")
def reset_rdp() -> JSONResponse:
    f"""
    Resets the RDP dataframes, rolling back to the cloud median state.
    """
    app_state.rdp_out = pd.DataFrame()
    app_state.rdp_in = pd.DataFrame()
    return JSONResponse(content={"message": "RDP simplification reset successfully."})
    
@router.post("/osrm-match")
def osrm_match(
    search_radius: int = 20, 
    batch_size: int = 80
    ) -> JSONResponse:
    f"""
    Executes Step 5: Infrastructural alignment and street segregation via containerized OSRM.
    """
    if app_state.rdp_out.empty or app_state.rdp_in.empty:
        print("Error: Map matching attempted without compressed nodes")
        raise HTTPException(status_code=400, detail="RDP downsampled features must be available.")
        
    region_config: dict = get_osrm_region_config(app_state.rdp_out)
    url_out: str = region_config.get("url", "http://localhost:5000")
    container_name: str = region_config.get("container_name", "")

    if container_name:
        manage_osrm_container(container_name, "start", test_url=url_out)

    try:
        # Snap downsampled paths to real OpenStreetMap street infrastructure networks
        match_out, st_out = apply_osrm_map_matching_with_streets(app_state.rdp_out, url_out, batch_size, search_radius)
        match_in, st_in = apply_osrm_map_matching_with_streets(app_state.rdp_in, url_out, batch_size, search_radius)
        
        app_state.osrm_out = match_out
        app_state.osrm_in = match_in
        
        all_streets: pd.DataFrame = pd.concat([st_out, st_in], ignore_index=True)
        refined_streets: pd.DataFrame = refine_street_segments(all_streets)
        app_state.streets_df = refined_streets

        print("Infrastructural map-matching integration execution finished.")
        return JSONResponse(content={
            "status": "success",
            "endpoint_target": url_out,
            "high_fidelity_points": len(match_out) + len(match_in),
            "structured_streets_count": len(refined_streets)
        })
    except Exception as e:
        print(f"Exception raised during OSRM infrastructure integration: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))