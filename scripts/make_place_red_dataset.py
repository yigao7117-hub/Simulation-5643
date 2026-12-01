"""Build the Task B dataset (place red on blue) from the Task A demos (two-layer stack).

Every Task A demo first places the red cube on the blue cube and then stacks the green cube. Task B is the first
half: each demo is cut at the first step where red rests on blue with the gripper open (the same test as the
simulator's success check, with cube_3 ignored), plus TAIL steps so the policy also sees the release.

Usage: python scripts/make_place_red_dataset.py data/generated_dataset_1000.hdf5 data/place_red_dataset_1000.hdf5
"""
import sys

import h5py
import numpy as np

TAIL = 10
CUBE = 0.0468  # cube height (same constant as the stacking success check)

src_path, dst_path = sys.argv[1], sys.argv[2]
src = h5py.File(src_path, "r")
dst = h5py.File(dst_path, "w")
sd, dd = src["data"], dst.create_group("data")
for k, v in sd.attrs.items():
    dd.attrs[k] = v


def copy(src_obj, dst_group, name, n):
    """Copy a dataset or group, keeping only the first n time steps of every time-indexed array."""
    if isinstance(src_obj, h5py.Group):
        g = dst_group.create_group(name)
        for k, v in src_obj.attrs.items():
            g.attrs[k] = v
        for k in src_obj:
            copy(src_obj[k], g, k, n)
        return
    data = src_obj[:n] if src_obj.shape and src_obj.shape[0] > 1 else src_obj[()]
    chunks = None
    if src_obj.chunks and np.ndim(data) > 0:
        chunks = tuple(min(c, s) for c, s in zip(src_obj.chunks, data.shape))
    dst_group.create_dataset(name, data=data, compression=src_obj.compression, chunks=chunks)


total, lengths = 0, []
for key in sorted(sd, key=lambda k: int(k.split("_")[1])):
    e = sd[key]
    s = e["states/rigid_object"]
    blue, red = s["cube_1/root_pose"][:, :3], s["cube_2/root_pose"][:, :3]
    red_v = s["cube_2/root_velocity"][:, :3]
    fingers = e["states/articulation/robot/joint_position"][:, -2:]
    done = ((np.linalg.norm(red[:, :2] - blue[:, :2], axis=1) < 0.04) & (red[:, 2] - blue[:, 2] - CUBE < 0.005)
            & (np.abs(fingers - 0.04).max(1) < 1e-3) & (np.linalg.norm(red_v, axis=1) < 0.05))
    if not done.any():
        print(f"skip {key}: red never placed on blue")
        continue
    n = min(int(np.argmax(done)) + 1 + TAIL, len(done))
    g = dd.create_group(key)
    for k, v in e.attrs.items():
        g.attrs[k] = v
    g.attrs["num_samples"] = n
    for k in e:
        if k == "initial_state":
            e.copy(k, g)
        else:
            copy(e[k], g, k, n)
    total += n
    lengths.append(n)
dd.attrs["total"] = total
print(f"{len(lengths)} demos, length mean {np.mean(lengths):.1f} (min {min(lengths)}, max {max(lengths)}), total {total}")
