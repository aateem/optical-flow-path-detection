# Technical Specification: Hybrid Drone Visual Odometry (HVO-POC)
**Version:** 1.2 (Height-Corrected)
**Date:** January 18, 2026
**Status:** RELEASE CANDIDATE
**Target Architecture:** Python 3.12+ / OpenCV 4.x

## 1. System Overview
**Objective:** Reconstruct a drone's flight trajectory by fusing Monocular Visual Odometry (video) with partial GPS Telemetry (SRT).
**Operational Context:**
* **Phase A (0s–60s):** Full Telemetry available. System learns the **Baseline Scale Factor ($K$)** at a specific **Reference Height**.
* **Phase B (60s–End):** GPS Denied. System acts as a **Barometric Dead-Reckoner**, propagating the path using visual data scaled dynamically by altitude changes.

## 2. Input Specifications
1.  **Video Source (`video1.mp4`)**
    * **Optimization:** Frame resizing is **mandatory**.
    * **Target Resolution:** Width = 960px (Height scaled to maintain aspect ratio).
    * **Rationale:** Optimizes performance (~4x speedup) while preserving feature texture.
2.  **Telemetry Source (`dji.srt`)**
    * **Format:** DJI Subtitle Standard.
    * **Parsing Logic:**
        * **GPS:** `GPS(Lat, Lon)` -> Ground Truth Position.
        * **Speed:** `H.S` -> Horizontal Speed (m/s).
        * **Altitude:** `H` -> Barometric Height relative to takeoff (m). **(CRITICAL FOR v1.2)**
    * *Note:* Do not use the 3rd value in `GPS(...)` as it is often satellite count. Use the explicit `H` tag.

## 3. Core Architecture
The system follows a strict pipeline:
`Ingest -> Resize -> Feature Track -> Pose Estimate -> Baro-Scale -> Project`

### 3.1 Hardware & Physics Assumptions
1.  **Variable Height:** The drone changes altitude significantly. Scale must be corrected dynamically using $Scale \propto Height$.
2.  **Locked Gimbal:** The camera is assumed to be pointing strictly downward (nadir) or at a fixed oblique angle.
3.  **Barometric Trust:** In "GPS Denied" zones, the Barometer (`H`) is assumed to remain functional and accurate relative to ground level.

### 3.2 Phase A: Calibration Logic ($T < 60s$)
* **Goal:** Establish the Baseline Relationship ($K_{base}$) at a Reference Height ($H_{ref}$).
* **Algorithm:**
    For every frame $i$:
    1.  Read GPS Speed ($V_{gps}$) and Height ($H_i$) from SRT.
    2.  Compute Optical Flow Magnitude ($\phi_{flow}$) in pixels (median of tracked points).
    3.  **Filter:** Ignore frames where $V_{gps} < 0.1$ m/s or $\phi_{flow} < 0.5$ px.
    4.  Compute Instantaneous Scale normalized to Height:
        $$K_i = \frac{V_{gps}}{\phi_{flow} \times \text{FPS}}$$
        *(Note: In v1.2, we treat $K$ as the specific scalar for the current height $H_i$. We aggregate $H$ separately.)*
    5.  Store $K_i$ and $H_i$ in buffers.
* **End Condition:** At $T=60s$, compute:
    * **Baseline Scale ($K_{final}$):** $\text{Median}([K_0...K_n])$
    * **Reference Height ($H_{ref}$):** $\text{Median}([H_0...H_n])$

### 3.3 Phase B: Barometric Dead Reckoning ($T > 60s$)
* **Goal:** Propagate position without GPS, correcting for altitude changes.
* **Algorithm:**
    For every frame $j$:
    1.  **Hover Check:** If $\phi_{flow} < 0.5$ px, assume stationary ($V_{pred} = 0$). Skip update.
    2.  **Read Altitude:** Get current height $H_{curr}$ from SRT.
        * *Safety:* If $H_{curr} < 10.0m$, clamp to $10.0m$ to avoid zero-division or massive overscaling on landing.
    3.  **Compute Correction Factor:**
        $$\text{Ratio}_{alt} = \frac{H_{curr}}{H_{ref}}$$
    4.  **Predict Speed:**
        $$V_{pred} = (\phi_{flow} \times \text{FPS}) \times K_{final} \times \text{Ratio}_{alt}$$
    5.  **Update Position:**
        * Compute Rotation $R_{rel}$ (Visual Odometry).
        * Rotate Global Frame: $R_{global} = R_{global} \times R_{rel}$.
        * Translate: $Pos_{new} = Pos_{old} + (R_{global} \times [0, 0, V_{pred}]^T)$.

### 3.4 Geospatial Projection
* **Origin:** The Lat/Lon at $T=0$.
* **Projection:** Flat Earth approximation anchored to Start Lat/Lon.
    * $Lat_{new} = Lat_{prev} + (\Delta Z_{meters} / 111,132)$
    * $Lon_{new} = Lon_{prev} + (\Delta X_{meters} / (111,132 \times \cos(Lat_{start})))$

## 4. Implementation Details

### 4.1 Python Dependencies
* `opencv-python`, `numpy`, `pandas`, `folium`.

### 4.2 Error Handling
* **Missing Video:** Simulation Mode must generate a path that demonstrates the scaling logic (e.g., simulated speed varies with height).
* **Missing Barometer:** If `H` column is missing from SRT, fallback to `Ratio_alt = 1.0` (v1.1 behavior) and log a warning.

## 5. Deliverables
1.  **Code:** `dronetrack_v1.2.py`
2.  **Visualization:** `map.html` containing:
    * Red Line: Height-Corrected VO Prediction (Predicted path).
    * Blue Line: GPS Ground Truth (Telemetry path).
    * Markers: Start, Handover (60s), End.