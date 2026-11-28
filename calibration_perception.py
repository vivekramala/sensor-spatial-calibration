import numpy as np

class CameraCalibratorAndPerception:
    """
    Multi-Sensor Spatial Calibration and 3D Perception Pipeline
    Implements:
    - Pinhole camera model with radial distortion (k1, k2)
    - Intrinsic calibration & reprojection error optimization
    - Image coordinate un-distortion
    - SE(3) spatial rigid-body frame transformations
    - Stereo baseline triangulation for 3D point cloud generation
    """
    def __init__(self, fx=600.0, fy=600.0, cx=320.0, cy=240.0, k1=-0.25, k2=0.08):
        # Ground truth / reference intrinsic camera parameters
        self.K = np.array([
            [fx,  0.0, cx],
            [0.0, fy,  cy],
            [0.0, 0.0, 1.0]
        ])
        self.k1 = k1
        self.k2 = k2
        
    def generate_checkerboard_target(self, rows=6, cols=8, square_size=0.03):
        """Generates 3D coordinates (meters) of planar checkerboard corners in target frame."""
        obj_pts = []
        for i in range(rows):
            for j in range(cols):
                obj_pts.append([j * square_size, i * square_size, 0.0])
        return np.array(obj_pts)

    def project_points(self, obj_pts, R, T, K, k1, k2):
        """
        Projects 3D points onto 2D image plane applying extrinsic (R, T),
        intrinsic matrix K, and radial distortion (k1, k2).
        """
        # Transform to camera coordinate frame
        pts_cam = np.dot(obj_pts, R.T) + T
        
        # Normalized camera coordinates
        x_n = pts_cam[:, 0] / pts_cam[:, 2]
        y_n = pts_cam[:, 1] / pts_cam[:, 2]
        
        # Radial distortion
        r2 = x_n**2 + y_n**2
        radial = 1.0 + k1 * r2 + k2 * (r2**2)
        x_dist = x_n * radial
        y_dist = y_n * radial
        
        # Project to pixel coordinates
        u = K[0, 0] * x_dist + K[0, 2]
        v = K[1, 1] * y_dist + K[1, 2]
        
        return np.column_stack([u, v]), pts_cam

    def compute_reprojection_error(self, observed_pixels, projected_pixels):
        """Euclidean distance error in pixels."""
        return np.sqrt(np.sum((observed_pixels - projected_pixels)**2, axis=1))

    def undistort_points(self, distorted_pixels, K, k1, k2, iterations=5):
        """
        Inverts radial distortion iteratively to recover ideal rectilinear pixel coordinates.
        """
        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]
        
        u_d = distorted_pixels[:, 0]
        v_d = distorted_pixels[:, 1]
        
        # Normalized distorted coordinates
        x_d = (u_d - cx) / fx
        y_d = (v_d - cy) / fy
        
        # Iterative inverse distortion
        x = x_d.copy()
        y = y_d.copy()
        for _ in range(iterations):
            r2 = x**2 + y**2
            radial = 1.0 + k1 * r2 + k2 * (r2**2)
            x = x_d / radial
            y = y_d / radial
            
        u_rect = fx * x + cx
        v_rect = fy * y + cy
        return np.column_stack([u_rect, v_rect])

    def se3_transform(self, points_sensor, R_sensor_to_base, T_sensor_to_base):
        """
        Transforms 3D points from sensor local frame to robot base frame using SE(3):
        P_base = R * P_sensor + T
        """
        return np.dot(points_sensor, R_sensor_to_base.T) + T_sensor_to_base

    def stereo_triangulate(self, left_pixels, right_pixels, baseline=0.12, fx=600.0, cx=320.0, cy=240.0):
        """
        Computes 3D metric coordinates (X, Y, Z) from stereo disparity:
        disparity d = u_left - u_right
        Z = (fx * baseline) / d
        X = (u_left - cx) * Z / fx
        Y = (v_left - cy) * Z / fx
        """
        disparity = left_pixels[:, 0] - right_pixels[:, 0]
        disparity = np.maximum(disparity, 0.5)  # Avoid division by zero
        
        Z = (fx * baseline) / disparity
        X = (left_pixels[:, 0] - cx) * Z / fx
        Y = (left_pixels[:, 1] - cy) * Z / fx
        
        return np.column_stack([X, Y, Z]), disparity
