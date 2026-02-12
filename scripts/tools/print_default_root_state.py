# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Print robot default root state from Isaac Lab articulation."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Print robot default root state.")
parser.add_argument(
    "--robot",
    type=str,
    default="go2",
    choices=["go2"],
    help="Robot name to inspect.",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
args_cli.headless = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import isaacsim.core.utils.prims as prim_utils  # type: ignore

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG


def main():
    """Spawn one robot and print its default root state information."""
    
    # Select robot configuration based on argument
    if args_cli.robot == "go2":
        robot_cfg = UNITREE_GO2_CFG
    else:
        # Default to Go2 if unknown (though choices restrict this)
        robot_cfg = UNITREE_GO2_CFG

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01))
    sim.set_camera_view(eye=[2.5, 2.5, 2.5], target=[0.0, 0.0, 0.0])

    # Create an origin
    prim_utils.create_prim("/World/Origin", "Xform", translation=[0.0, 0.0, 0.0])
    
    # Create the articulation
    robot = Articulation(robot_cfg.replace(prim_path="/World/Origin/Robot"))

    # Reset simulation to initialize the articulation
    sim.reset()

    # Get default root state
    # Shape is (num_instances, 13) -> [pos_x, pos_y, pos_z, quat_w, quat_x, quat_y, quat_z, lin_vel_x, lin_vel_y, lin_vel_z, ang_vel_x, ang_vel_y, ang_vel_z]
    default_root_state = robot.data.default_root_state[0]
    
    pos = default_root_state[0:3]
    quat = default_root_state[3:7]  # (w, x, y, z)
    lin_vel = default_root_state[7:10]
    ang_vel = default_root_state[10:13]

    print(f"--- Default Root State for {args_cli.robot.upper()} ---")
    print(f"Position (X, Y, Z): ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}) m")
    print(f"Orientation (W, X, Y, Z): ({quat[0]:.4f}, {quat[1]:.4f}, {quat[2]:.4f}, {quat[3]:.4f})")
    print(f"Linear Velocity (X, Y, Z): ({lin_vel[0]:.4f}, {lin_vel[1]:.4f}, {lin_vel[2]:.4f}) m/s")
    print(f"Angular Velocity (X, Y, Z): ({ang_vel[0]:.4f}, {ang_vel[1]:.4f}, {ang_vel[2]:.4f}) rad/s")
    print("-------------------------------------------")



if __name__ == "__main__":
    main()
    simulation_app.close()
