# Product Requirements Document (PRD)

## Task 2: Drone Path Prediction

### Objective
Using a video file (`video1`), extract coordinates and construct a drone’s flight path on a map.

### Steps
1.  **Motion Tracking:** Apply an Optical Flow algorithm (using OpenCV or any other library) to the video to track the motion of points.
2.  **Path Prediction:** Based on the motion data, predict the drone’s path.
3.  **Visualization:** Plot the path on a map for visualization.
4.  **Comparison (Optional):** Implement the task using alternative motion estimation algorithms for comparison (e.g., Deep Learning approaches).

### Deliverables
* **Code:** Source code to process the video and predict the drone’s path.
* **Map Visualization:** A visual map showing the predicted path.
* **Documentation:** A document explaining the approach, tools used, and results.