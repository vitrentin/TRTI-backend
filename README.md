# TRTI Backend: Transforming Raw Telemetry into Infrastructure

This repository contains the backend microservice for the **TRTI (Transforming Raw Telemetry into Infrastructure)** project. It provides a highly scalable trajectory refinement architecture designed to ingest noisy GNSS telemetry data from public transit fleets and output high-fidelity, street-segregated infrastructural baselines.

Built with **Python**, **FastAPI**, and **Pandas**, this state-driven pipeline is designed for smart urban mobility applications, including traction energy modeling and battery degradation analytics.

## Architecture & Processing Pipeline

The trajectory refinement process is strictly divided into three sequential computational modules:

1. **Spatial Medoid Extraction**: Isolates the most representative directional trips (outbound/inbound) using circular terminal boundary state machines and spatial mean distance matrices via `scipy.spatial.cKDTree`. This filters out macro-level route anomalies without relying on time-dependent alignment.
2. **Topological Quantization**: Employs a dynamic Ramer-Douglas-Peucker (RDP) algorithm to downsample coordinate vectors based on a spatial tolerance threshold. It removes high-frequency GNSS drift and stop-induced coordinate knots while preserving critical urban geometries.
3. **Infrastructural Map-Matching**: Leverages localized containerized **Open Source Routing Machine (OSRM)** engines. It uses a Hidden Markov Model (HMM) formulation to snap the quantized geometric vectors onto real-world road networks (OpenStreetMap), outputting a continuous, named road segment sequence.

## Prerequisites

- **Python 3.9+**
- **Docker** (Required to run the localized OSRM map-matching engines)

## Installation

1. Clone the repository:
```bash
    git clone [https://github.com/yourusername/TRTI-backend.git](https://github.com/yourusername/TRTI-backend.git)
    cd TRTI-backend
```

2. Create and activate a virtual environment:

```bash
    # Windows
    python -m venv venv
    .\venv\Scripts\activate

    # Linux/macOS
    python3 -m venv venv
    source venv/bin/activate
```

3. Install the required dependencies:

```bash
    pip install -r requirements.txt
```

## Running the Application

1. Start the OSRM Docker Containers

The map-matching module requires localized OSRM servers loaded with regional OpenStreetMap data. Ensure your Docker engine is running. The pipeline is pre-configured to look for specific container names (e.g., osrm-sudeste on port 5000 and osrm-sul on port 5001).

Note: The manage_osrm_container function in the services layer attempts to automatically wake up these containers if they are built but inactive.

2. Start the FastAPI Server

Run the Uvicorn server to initialize the REST API:

```bash
    python main.py
```

or

```bash
    uvicorn main:app --host localhost --port 8000 --reload
```

The API will be available at http://localhost:8000.
You can access the interactive Swagger documentation at http://localhost:8000/docs.

### Key Endpoints

- POST /api/upload: Ingests and standardizes Parquet or CSV telemetry files into the application state.

- POST /api/process/extract-medoid: Executes directional trip segmentation and KD-Tree medoid extraction.

- POST /api/process/rdp-downsample: Executes the geometric compression layer.

- POST /api/process/osrm-match: Transmits compressed nodes to the OSRM engine and aggregates street segments.

- GET /api/map/{layer}: Generates dynamic, interactive Folium HTML maps for visual trajectory evaluation.

### Project Structure

- main.py: Application entry point and CORS configuration.

- routers/: Contains routing logic (data.py for file ingestion/maps, processing.py for the pipeline execution).

- services/: Core logic modules.
    - state.py: Manages the in-memory application state across the pipeline steps.
    - trajectory_service.py: Contains all mathematical, spatial, and map-matching functions.

- benchmark.py: Standalone script for evaluating computational execution times and generating complete HTML visualization maps.

## License

This project is licensed under the MIT License - see the LICENSE file for details.