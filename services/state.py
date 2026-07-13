import pandas as pd
from typing import List, Dict, Any

class AppState:
    def __init__(self) -> None:
        f"""
        Initialize the application state to hold dataframes and configuration.
        """
        # Step 1: Data Ingestion (ImportStep)
        self.raw_df: pd.DataFrame = pd.DataFrame()

        # Step 2: Terminals
        self.terminals: Dict[str, Any] = {}

        # Step 3: Spatial Medoid Extraction (MedoidStep)
        self.medoid_out: pd.DataFrame = pd.DataFrame()
        self.medoid_in: pd.DataFrame = pd.DataFrame()

        # Step 4: Topological Quantification (RDPStep)
        self.rdp_out: pd.DataFrame = pd.DataFrame()
        self.rdp_in: pd.DataFrame = pd.DataFrame()
        
        # Step 5: Infrastructural Alignment (OSRMStep)
        self.osrm_out: pd.DataFrame = pd.DataFrame()
        self.osrm_in: pd.DataFrame = pd.DataFrame()
        
        # Metadata and infrastructure tracking structures
        self.streets_df: pd.DataFrame = pd.DataFrame()
        self.raw_trips: List[pd.DataFrame] = []

app_state: AppState = AppState()