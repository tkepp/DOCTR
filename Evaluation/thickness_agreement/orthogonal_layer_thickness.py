"""Retinal layer thickness measured along the surface normal of the deeper boundary (orthogonal ray intersection)."""
import time

import numpy as np
import tqdm
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar


class GridSurfaceThicknessCalculator:
    def __init__(self, verbose=1):
        self.verbose = verbose  # Set to 2 for detailed debug output
    
    def calculate_surface_normal(self, Z, i, j, dx=1.0, dy=1.0):
        """
        Calculate normal vector at grid point (i,j) using finite differences.
        Optimized for regular grid data.
        
        Parameters:
        Z: 2D array of height values
        i, j: grid indices
        dx, dy: grid spacing
        
        Returns:
        normal: normalized normal vector [nx, ny, nz]
        """
        rows, cols = Z.shape
        
        # Calculate partial derivatives using finite differences
        if 0 < i < rows-1:
            dz_dx = (Z[i+1, j] - Z[i-1, j]) / (2 * dx)
        elif i == 0:
            dz_dx = (Z[i+1, j] - Z[i, j]) / dx
        else:
            dz_dx = (Z[i, j] - Z[i-1, j]) / dx
            
        if 0 < j < cols-1:
            dz_dy = (Z[i, j+1] - Z[i, j-1]) / (2 * dy)
        elif j == 0:
            dz_dy = (Z[i, j+1] - Z[i, j]) / dy
        else:
            dz_dy = (Z[i, j] - Z[i, j-1]) / dy
        
        # Normal vector components (pointing upward)
        normal = np.array([-dz_dx, -dz_dy, 1.0])
        
        # Normalize
        normal = normal / np.linalg.norm(normal)
        
        return normal
    
    def interpolate_grid_point(self, Z, x_frac, y_frac):
        """
        Bilinear interpolation at fractional grid coordinates.
        
        Parameters:
        Z: 2D height array
        x_frac, y_frac: fractional coordinates (can be non-integer)
        
        Returns:
        interpolated height value
        """
        rows, cols = Z.shape
        
        # Clamp to valid range
        x_frac = np.clip(x_frac, 0, rows-1)
        y_frac = np.clip(y_frac, 0, cols-1)
        
        # Get integer and fractional parts
        x0, x1 = int(np.floor(x_frac)), int(np.ceil(x_frac))
        y0, y1 = int(np.floor(y_frac)), int(np.ceil(y_frac))
        
        # Ensure bounds
        x1 = min(x1, rows-1)
        y1 = min(y1, cols-1)
        
        if x0 == x1 and y0 == y1:
            return Z[x0, y0]
        
        # Bilinear interpolation weights
        wx = x_frac - x0
        wy = y_frac - y0
        
        # Interpolate
        z = (Z[x0, y0] * (1-wx) * (1-wy) +
             Z[x1, y0] * wx * (1-wy) +
             Z[x0, y1] * (1-wx) * wy +
             Z[x1, y1] * wx * wy)
        
        return z
    
    def find_ray_grid_intersection(self, start_point, direction, Z_target,
                                 dx=1.0, dy=1.0, max_distance=100, min_distance=0.1, tol=0.5):
        """
        Find intersection of ray with grid surface using numerical optimization.
        
        Parameters:
        start_point: [x, y, z] starting point in world coordinates
        direction: [dx, dy, dz] normalized direction vector
        Z_target: 2D array of target surface heights
        dx, dy: grid spacing in world units
        max_distance: maximum ray length to search
        min_distance: minimum ray length to search
        tol: maximum vertical distance between ray point and surface to accept an intersection
        (max_distance, min_distance and tol are in the units of the coordinates)

        Returns:
        intersection_point: [x, y, z] or None if not found
        distance: distance along ray
        """
        rows, cols = Z_target.shape
        
        def ray_surface_distance(t):
            """Distance between ray point and surface at parameter t"""
            if t <= 0:
                return float('inf')
                
            ray_point = start_point + t * direction
            x_world, y_world, z_world = ray_point
            
            # Convert world coordinates to grid indices
            i_frac = x_world / dx
            j_frac = y_world / dy
            
            # Check if within grid bounds
            if i_frac < 0 or i_frac >= rows-1 or j_frac < 0 or j_frac >= cols-1:
                return float('inf')
            
            try:
                z_surface = self.interpolate_grid_point(Z_target, i_frac, j_frac)
                return abs(z_world - z_surface)
            except:
                return float('inf')
        
        try:
            result = minimize_scalar(ray_surface_distance, bounds=(min_distance, max_distance),
                                   method='bounded')

            if result.success and result.fun < tol:  # Found intersection
                intersection_point = start_point + result.x * direction
                return intersection_point, result.x
            else:
                return None, None
        except:
            return None, None
    
    def calculate_grid_thickness(self, X1, Y1, Z1, X2, Y2, Z2, 
                               sample_step=5, smooth_sigma=0, 
                               row_limit=None, col_limit=None,
                               min_thickness=20, max_thickness=100,
                               radius=None, min_distance=0.1, tol=0.5):
        """
        Calculate average thickness between two regular grid surfaces.
        Retinal thickness is computed in a circular region around the fovea center
        with the radius being (X1.max() - X1.min())/2 unless `radius` is given.

        X, Y and Z must be given in the same physical units (e.g. µm, see physical_grid_thickness);
        otherwise the surface normals and ray lengths are distorted for anisotropic voxels.

        Parameters:
        X1, Y1, Z1: coordinate grids for reference surface (2D arrays)
        X2, Y2, Z2: coordinate grids for target surface (2D arrays)
        sample_step: step size for sampling (1 = every point, 5 = every 5th point)
        smooth_sigma: Gaussian smoothing sigma in grid points (0 = no smoothing)
        min_thickness, max_thickness: thresholds to filter reasonable thickness values (20, 100 axial voxels for ILM to OB_RPE)
        radius: radius of the circular evaluation region around the grid center (coordinate units)
        min_distance, tol: see find_ray_grid_intersection (coordinate units)

        
        Returns:
        average_thickness: mean thickness
        thickness_data: dict with detailed results
        """
        #print(f"Grid shape: {Z1.shape}")
        #print(f"Sample step: {sample_step}")
        
        # Apply smoothing if requested
        if smooth_sigma > 0:
            #print(f"Applying Gaussian smoothing (sigma={smooth_sigma})...")
            Z1_smooth = gaussian_filter(Z1, sigma=smooth_sigma)
            Z2_smooth = gaussian_filter(Z2, sigma=smooth_sigma)
        else:
            Z1_smooth = Z1
            Z2_smooth = Z2
        
        # Calculate grid spacing
        dx = (X1[1, 0] - X1[0, 0]) if X1.shape[0] > 1 else 1.0
        dy = (Y1[0, 1] - Y1[0, 0]) if X1.shape[1] > 1 else 1.0
        #print('Points: ', np.unique(X1))
        #print('Points: ', np.unique(Y1))
        
        if self.verbose==2: print(f"Grid spacing: dx={dx:.3f}, dy={dy:.3f}")
        
        if row_limit is None:
            row_limit = (0, Z1.shape[0])
        if col_limit is None:
            col_limit = (0, Z1.shape[1])
        
        thicknesses = []
        sample_points = []
        intersection_points = []
        normal_vectors = []
        grid_indices = []
        x_half = (X1.max() - X1.min()) / 2
        y_half = (Y1.max() - Y1.min()) / 2
        if radius is None:
            radius = np.abs(X1).max()
        if self.verbose >= 2:
            print('X1 max:', X1.max())
            print('X1 min:', X1.min())
            print('Y1 max:', Y1.max())
            print('Y1 min:', Y1.min())
            print('Radius: ', radius)
            
        
        start_time = time.time()
        
        # Sample points across the grid
        total_samples = 0
        valid_samples = 0
        
        for i in tqdm.tqdm(range(row_limit[0], row_limit[1], sample_step), disable=self.verbose == 0):
            for j in range(col_limit[0], col_limit[1], sample_step):
                total_samples += 1
                
                # Skip NaN values
                if np.isnan(Z1_smooth[i, j]) or np.isnan(Z2_smooth[i, j]):
                    print('Skipping NaN values')
                    continue
                
                # Get point on reference surface
                x_world = X1[i, j]
                y_world = Y1[i, j]
                z_world = Z1_smooth[i, j]
                
                # continue if x_world**2 + y_world
                d_from_center = np.sqrt(x_world**2 + y_world**2)
                if d_from_center > radius:
                    #print('too large')
                    continue
                
                x_world += x_half
                y_world += y_half

                point1 = np.array([x_world, y_world, z_world])

                # Calculate normal vector at this point
                normal = self.calculate_surface_normal(Z1_smooth, i, j, dx, dy)
                
                # Find intersection with second surface
                intersection, distance = self.find_ray_grid_intersection(
                    point1, normal, Z2_smooth, dx, dy, max_distance=max_thickness,
                    min_distance=min_distance, tol=tol
                )
                
                if intersection is not None and min_thickness < distance < max_thickness:  # Filter reasonable thicknesses
                    if point1[:2].any() < 0:
                        print('Point: ', point1)
                    thicknesses.append(distance)
                    sample_points.append(point1)
                    intersection_points.append(intersection)
                    normal_vectors.append(normal)
                    grid_indices.append((i, j))
                    valid_samples += 1
                
                # Progress update
                #if total_samples % 1000 == 0:
                #    elapsed = time.time() - start_time
                #    print(f"Processed {total_samples} points, {valid_samples} valid measurements ({elapsed:.1f}s)")
        
        if len(thicknesses) == 0:
            print("No valid thickness measurements found!")
            return 0, {}
        
        print(f"\nCompleted: {valid_samples}/{total_samples} valid measurements")
        
        average_thickness = np.mean(thicknesses)
        
        thickness_data = {
            'thicknesses': np.array(thicknesses),
            'sample_points': sample_points,
            'intersection_points': intersection_points,
            'normal_vectors': normal_vectors,
            'grid_indices': grid_indices,
            'grids': {
                'X1': X1, 'Y1': Y1, 'Z1': Z1,
                'X2': X2, 'Y2': Y2, 'Z2': Z2
            },
            'stats': {
                'mean': average_thickness,
                'std': np.std(thicknesses),
                'min': np.min(thicknesses),
                'max': np.max(thicknesses),
                'count': len(thicknesses),
                'sample_step': sample_step
            }
        }
        
        return average_thickness, thickness_data


def physical_grid_thickness(boundaries, bnd1_idx, bnd2_idx, spacing, min_thickness, max_thickness,
                            sample_step=2, smooth_sigma=10.0, radius=None, verbose=0):
    """Mean thickness between two boundary surfaces, measured along the surface normal of the deeper
    boundary in physical units.

    boundaries: array (n_boundaries, n_rows, n_cols) of axial voxel indices (index increases with depth)
    bnd1_idx, bnd2_idx: indices of the shallower and the deeper boundary
    spacing: (row, col, axial) voxel spacing, e.g. in µm: (B-scan distance, A-scan distance, axial spacing)
    min_thickness, max_thickness: plausibility limits for single ray lengths (same unit as spacing)
    smooth_sigma: Gaussian smoothing of both surfaces in grid points
    radius: radius of the circular evaluation region (same unit as spacing); default: half the grid extent in rows,
            i.e. (n_rows - 1) / 2 * row spacing, which depends on the spacing: pass it explicitly for a fixed physical region
    Returns the mean thickness (same unit as spacing) and the detailed results of calculate_grid_thickness.
    """
    s_row, s_col, s_ax = (float(s) for s in spacing)
    rows, cols = boundaries.shape[1:3]
    x = (np.arange(rows) - (rows - 1) / 2) * s_row
    y = (np.arange(cols) - (cols - 1) / 2) * s_col
    X, Y = np.meshgrid(x, y, indexing='ij')
    Z_shallow = -boundaries[bnd1_idx].astype(float) * s_ax   # height axis points towards the vitreous
    Z_deep = -boundaries[bnd2_idx].astype(float) * s_ax
    calculator = GridSurfaceThicknessCalculator(verbose=verbose)
    return calculator.calculate_grid_thickness(
        X, Y, Z_deep, X, Y, Z_shallow,
        sample_step=sample_step, smooth_sigma=smooth_sigma,
        min_thickness=min_thickness, max_thickness=max_thickness,
        radius=radius, min_distance=0.1 * s_ax, tol=0.5 * s_ax)
