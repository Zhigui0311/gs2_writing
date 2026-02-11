# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Print robot joint names and body masses from Isaac Lab articulation."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Print robot joint names and body masses.")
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
    """Spawn one robot and print its joint/body information."""
    robot_cfg = UNITREE_GO2_CFG

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01))
    sim.set_camera_view(eye=[2.5, 2.5, 2.5], target=[0.0, 0.0, 0.0])

    prim_utils.create_prim("/World/Origin", "Xform", translation=[0.0, 0.0, 0.0])
    robot = Articulation(robot_cfg.replace(prim_path="/World/Origin/Robot"))

    sim.reset()

    print("Isaac Lab joint names:")
    for joint_name in robot.joint_names:
        print("-", joint_name)

    print("\nIsaac Lab body names and masses:")
    for body_name, body_mass in zip(robot.body_names, robot.data.default_mass[0]):
        print(f"Body: {body_name}, Mass: {body_mass} kg")


if __name__ == "__main__":
    main()
    simulation_app.close()
