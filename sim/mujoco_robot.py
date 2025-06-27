import os
import numpy as np
import mujoco
import pygame


class mujoco_robot:
    def __init__(self, robot_name: str, scene_name: str):
        """Initialize the robot with its model and data."""
        if robot_name != "g1_21j":
            raise ValueError("Invalid robot name! Only support g1_21j for now.")

        self.robot_name = robot_name
        self.scene_name = scene_name
        self.mj_model, self.mj_data = self._get_model_data()
        self.commanded_vel = np.zeros(3)  # Store commanded velocity
        


    def _get_model_data(self):
        """Create the mj model and data from the given robot."""
        file_name = f"{self.robot_name}_{self.scene_name}.xml"
        relative_path = f"rsc/g1/{file_name}"
        path = os.path.join(os.getcwd(), relative_path)
        print(f"Trying to load the xml at {path}")
        mj_model = mujoco.MjModel.from_xml_path(path)
        mj_data = mujoco.MjData(mj_model)
        return mj_model, mj_data


    def get_projected_gravity(self, quat):
        """Calculate projected gravity from quaternion."""
        qw, qx, qy, qz = quat
        pg = np.zeros(3)
        pg[0] = 2 * (-qz * qx + qw * qy)
        pg[1] = -2 * (qz * qy + qw * qx)
        pg[2] = 1 - 2 * (qw * qw + qz * qz)
        return pg



    def create_observation(self, policy, height_map=None, sensor_pos=None):
        """Create observation for the policy."""
        qpos = self.mj_data.qpos
        qvel = self.mj_data.qvel
        sim_time = self.mj_data.time
        pg = self.get_projected_gravity(qpos[3:7])
        des_vel = self.get_joystick_command()
        
        return policy.create_obs(qpos[7:], qvel[3:6], qvel[6:], sim_time, pg, des_vel,
                               height_map=height_map, sensor_pos=sensor_pos)


    def get_log_data(self, policy, obs, action):
        """Get data to be logged."""
        torques = []
        for j in range(self.mj_model.nu):
            torques.append(self.mj_data.actuator_force[j])

        left_ankle_pos = self.mj_data.sensor("left_ankle_pos").data
        right_ankle_pos = self.mj_data.sensor("right_ankle_pos").data

        log =  [
            self.mj_data.time,
            *self.mj_data.qpos.tolist(),
            *self.mj_data.qvel.tolist(),
            *obs[0, :].numpy().tolist(),
            *action.tolist(),
            *torques,
            *left_ankle_pos.tolist(),
            *right_ankle_pos.tolist(),
            *self.commanded_vel.tolist()  # Add commanded velocity to log data
        ]
        return log


    def apply_action(self, action):
        """Apply control action to the robot."""
        self.mj_data.ctrl[:len(action)] = action


    def step(self):
        """Step the robot simulation."""
        mujoco.mj_step(self.mj_model, self.mj_data)

   