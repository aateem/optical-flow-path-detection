# Technical Specification: Hybrid Drone Visual Odometry (HVO-POC)
**Version:** 1.1 (Performance Optimized)
**Date:** January 18, 2026
**Target Architecture:** Python 3.10+ / OpenCV 4.x

## 1. System Overview
**Objective:** Reconstruct a drone's flight trajectory by fusing Monocular Visual Odometry (video) with partial GPS Telemetry (SRT).
**Operational Context:**
* **Phase A (0s–60s):** Full Telemetry available. System acts as a **learner**, calibrating visual features against physical speed.
* **Phase B (60s–End):** GPS Denied. System acts as a **dead-reckoner**, propagating the path using visual data and learned calibration parameters.

## 2. Input Specifications
1.  **Video Source (`video1.mp4`)**
    * **Optimization:** Frame resizing is **mandatory**.
    * **Target Resolution:** Width = 960px (Height scaled to maintain aspect ratio).
    * **Rationale:** Improves processing speed by ~4x while maintaining sufficient texture for Optical Flow.
2.  **Telemetry Source (`dji.srt`)**
    * **Format:** DJI Subtitle Standard.
    * **Parsing Logic:** Extract `GPS(Lat, Lon)` and `H.S` (Horizontal Speed).
    * **Geolocation Heuristic:** Identify Latitude vs. Longitude by value range (e.g., Lat $\approx$ 48.x for UA/Europe).

## 3. Core Architecture
The system follows a strict pipeline:
`Ingest -> Resize -> Feature Track -> Pose Estimate -> Scale/Fuse -> Project`

### 3.1 Hardware & Physics Assumptions
1.  **Constant Height:** The drone altitude is assumed constant after T=60s.
    * *Implication:* Scale is linear. $Speed \approx Flow \times K_{scale}$.
2.  **Locked Gimbal:** The camera is assumed to be pointing strictly downward (nadir) or at a fixed oblique angle.
    * *Implication:* All pixel motion is treated as drone translation. Pitch/Roll rotations are ignored as noise.
3.  **Flat Earth:** The survey area is small enough to map local meters to Lat/Lon linearly.

### 3.2 Phase A: Calibration Logic ($T < 60s$)
* **Goal:** Learn the relationship between Optical Flow (pixels) and Real Speed (meters/sec).
* **Algorithm:**
    For every frame $i$:
    1.  Read GPS Speed ($V_{gps}$) from SRT.
    2.  Compute Optical Flow Magnitude ($\phi_{flow}$) in pixels (median of tracked points).
    3.  **Filter:** Ignore frames where $V_{gps} < 0.1$ m/s or $\phi_{flow} < 0.5$ px.
    4.  Compute Instantaneous Scale:
        $$K_i = \frac{V_{gps}}{\phi_{flow} \times \text{FPS}}$$
    5.  Store $K_i$ in a buffer.
* **End Condition:** At $T=60s$, compute **Final Scale Factor**:
    $$K_{final} = \text{Median}([K_0, K_1, ... K_n])$$

### 3.3 Phase B: Dead Reckoning Logic ($T > 60s$)
* **Goal:** Propagate position without GPS.
* **Algorithm:**
    For every frame $j$:
    1.  **Hover Check:** If $\phi_{flow} < 0.5$ px, assume stationary ($V_{pred} = 0$). Skip update.
    2.  **Predict Speed:** $V_{pred} = \phi_{flow} \times \text{FPS} \times K_{final}$.
    3.  **Predict Orientation:**
        * Compute Rotation Matrix $R_{rel}$ using `cv2.recoverPose`.
        * Update Global Rotation: $R_{global} = R_{global} \times R_{rel}$.
    4.  **Update Position (Local Meters):**
        * Assume motion is forward along Camera Z-axis.
        * Translation Vector $t_{global} = R_{global} \times [0, 0, V_{pred}]^T$.
        * $Pos_{new} = Pos_{old} + t_{global}$.

### 3.4 Geospatial Projection
* **Origin:** The Lat/Lon at $T=0$ defines local $(0,0)$.
* **Projection Formula:**
    * $Lat_{new} = Lat_{prev} + (\Delta Z_{meters} / 111,132)$
    * $Lon_{new} = Lon_{prev} + (\Delta X_{meters} / (111,132 \times \cos(Lat_{start})))$
* **Mapping Convention:**
    * Map X-axis $\rightarrow$ Longitude (East)
    * Map Y-axis $\rightarrow$ Latitude (North)
    * *Note:* Visual Odometry Z-axis (Forward) maps to North.

## 4. Implementation Details

### 4.1 Python Dependencies
* `opencv-python` (Vision)
* `numpy` (Math)
* `pandas` (Telemetry handling)
* `folium` (Map rendering)

### 4.2 Error Handling
* **Missing Video:** If `video1.mp4` is absent, the script must enter `SimulationMode`, generating a mock path based on GPS data + synthetic noise to verify the mapping pipeline works.
* **Zero Division:** Protect against `flow=0` during scale calculation.
* **Visual Discontinuity:** The map will show a "jump" or hard transition at T=60s if the VO drift has accumulated during Phase A (though Phase A output is strictly GPS, so the jump happens precisely at the first Phase B frame).

## 5. Output Artifacts
1.  **Console Log:** Real-time status (Time, Phase, Current Scale Factor).
2.  **`map.html`:**
    * **Red Path:** Ground Truth (GPS Data).
    * **Blue Path:** Predicted Flight (Hybrid VO).
    * **Markers:** Start Point, Handover Point (60s), End Point.