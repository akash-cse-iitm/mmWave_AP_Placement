import numpy as np
import pyvista as pv
import argparse


def visualize(path, mode="surface"):

    vol = np.load(path)

    if vol.ndim != 3:
        raise ValueError(f"Expected 3D tensor, got {vol.shape}")

    vol = vol.astype(np.int32)

    grid = pv.ImageData()
    grid.dimensions = np.array(vol.shape) + 1
    grid.origin = (0, 0, 0)
    grid.spacing = (1, 1, 1)

    grid.cell_data["values"] = vol.flatten(order="F")

    plotter = pv.Plotter()

    thresh = grid.threshold(0.5)

    if mode == "surface":
        plotter.add_mesh(thresh, scalars="values")

    elif mode == "volume":
        plotter.add_volume(grid, opacity="sigmoid")

    elif mode == "slice":
        plotter.add_mesh(grid.slice_orthogonal())

    plotter.add_axes()
    plotter.show_grid()
    plotter.show(title="3D Tensor")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--mode", default="surface")

    args = parser.parse_args()
    visualize(args.path, args.mode)