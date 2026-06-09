import numpy as np
import pyvista as pv

from lib.data import ObjectManager, Projection2D
from lib.data import reconstruct_3d_tensor


def build_grid(voxel):
    grid = pv.ImageData()
    grid.dimensions = np.array(voxel.shape) + 1
    grid.origin = (0, 0, 0)
    grid.spacing = (1, 1, 1)
    grid.cell_data["values"] = voxel.flatten(order="F")
    return grid


def shift_tensor(voxel, shift_x=0, shift_y=0):
    """Shift tensor in X/Y without clipping (creates bigger canvas)."""
    x, y, z = voxel.shape

    new_x = x + abs(shift_x)
    new_y = y + abs(shift_y)

    out = np.zeros((new_x, new_y, z), dtype=voxel.dtype)

    x_start = max(shift_x, 0)
    y_start = max(shift_y, 0)

    out[x_start:x_start + x, y_start:y_start + y, :] = voxel

    return out


def visualize_single_object(tensor, label_map, oid):

    mask = (label_map == oid).astype(np.int32) * oid

    base_mgr = ObjectManager(mask)

    print("\n===== ROTATION DEBUG =====")
    print("Original cell count:", len(base_mgr.cells_at(oid)))
    print("==========================\n")

    angles = list(range(0, 360, 30))

    plotter = pv.Plotter()

    spacing = 200  # separation between objects

    for i, angle in enumerate(angles):

        mgr = ObjectManager(mask)

        before = len(mgr.cells_at(oid))

        if angle != 0:
            ok = mgr.try_rotate_angle(oid, angle, mgr.cells_at(oid))
            if not ok:
                print(f"Angle {angle}: ❌ rotation failed")
                continue

        after = len(mgr.cells_at(oid))
        loss = before - after

        print(f"Angle {angle:3d}°: {before} → {after} (loss={loss})")

        # -------- reconstruct FULL 3D --------
        recon3d = reconstruct_3d_tensor(mgr, tensor)
        orig3d  = (tensor == oid).astype(np.int32) * oid

        # -------- shift for visualization --------
        shift_val = i * spacing

        shifted_orig = shift_tensor(orig3d, shift_x=shift_val)
        shifted_recon = shift_tensor(recon3d, shift_x=shift_val)

        # -------- build meshes --------
        grid_orig = build_grid(shifted_orig)
        grid_rec  = build_grid(shifted_recon)

        mesh_orig = grid_orig.threshold(0.5)
        mesh_rec  = grid_rec.threshold(0.5)

        if mesh_orig.n_points > 0:
            plotter.add_mesh(mesh_orig, color="blue", opacity=0.3)

        if mesh_rec.n_points > 0:
            plotter.add_mesh(mesh_rec, color="red", opacity=0.6)

    print("\n==========================")
    print("Blue = Original | Red = Rotated+Reconstructed")
    print("If loss > 0 → geometry is broken")
    print("==========================\n")

    plotter.add_axes()
    plotter.show_grid()
    plotter.show(title=f"3D Rotation Debug (OID={oid})")


if __name__ == "__main__":

    tensor = np.load("voxel_tensor.npy")

    proj = Projection2D()
    proj.tensor = tensor
    proj.project()

    label_map = proj.get()

    oid = 1

    visualize_single_object(tensor, label_map, oid)