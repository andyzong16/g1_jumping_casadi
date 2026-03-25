from typing import Dict
import numpy as np
import casadi as ca
import pinocchio.casadi as cpin
from src.robot import Robot
from src.constraints.base import Constraint, ConstraintType


class KinematicsConstraint(Constraint):
    """Dynamics constraint class with signature (x_k, u, x_k+1, S)."""

    def __init__(self, name: str, robot: Robot,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize dynamics constraint."""
        super().__init__(name=name,
                         is_equality=True,
                         lb=np.zeros(robot.model.nq),
                         ub=np.zeros(robot.model.nq),
                         index_key=index_key,
                         parameters=parameters)

        self.robot = robot

        if "T" in self.parameters:
            print("`T` specified in the dynamics parameters. Using a fixed total domain time in the constraint.")
            self.fixed_time = True
        else:
            print(
                "No `T` specified in the dynamics parameters. Using a variable (decision) domain time in the constraint.")
            self.fixed_time = False

        if "nodes" not in self.parameters:
            raise KeyError("`nodes` MUST be specified in the parameters dict for the dynamics constraint!")

        if "contact_frames" not in self.parameters or len(self.parameters["contact_frames"]) == 0:
            self.contacts = False
            print("No contact frames found in the dynamics parameters.")
        else:
            self.contacts = True
            print(f"Contact frames: {self.parameters['contact_frames']}")
            self.force_dof = self.index_key[self.parameters['contact_frames'][0]][1] - \
                             self.index_key[self.parameters['contact_frames'][0]][0]
            print(f"Force DoF: {self.force_dof}")

        if "contact_type" not in self.parameters:
            self.contact_type = "point"
            print("No `contact_type` specified in the dynamics parameters -- using point contacts.")
        else:
            self.contact_type = self.parameters['contact_type']
            print(f"Contact type: {self.contact_type}")

        self.create_constraint()

    def _get_constraint_type(self) -> ConstraintType:
        """Return dynamics constraint type."""
        return ConstraintType.KINEMATICS

    def convert_forces(self, q, F):
        """Convert the forces into the local frames for all the joints as required by Pinocchio."""

        # Update frame positions
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        # Create zero forces for all the joints
        forces = [cpin.Force.Zero() for _ in range(self.robot.cmodel.njoints)]

        def _casadi_cross(a, b):
            """Cross product of two 3D CasADi vectors a and b."""
            return ca.vertcat(
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0]
            )

        frames = self.parameters["contact_frames"]
        for i in range(len(frames)):
            frame_idx = self.robot.get_frame_id(frames[i])
            jnt_idx = self.robot.cmodel.frames[frame_idx].parentJoint

            # TODO: Delete when we know we don't want it anymore
            # # Translation from joint to contact frame (in joint frame)
            # translation_contact_to_joint = self.robot.cmodel.frames[frame_idx].placement.translation
            #
            # # Rotation from world to joint frame (transpose of joint-to-world)
            # rotation_world_to_joint = self.robot.cdata.oMi[jnt_idx].rotation.T
            #
            # if self.contact_type == "point":
            #     # Contact force in joint frame
            #     f = F[i]
            #     contact_force = rotation_world_to_joint @ f
            #     forces[jnt_idx].linear += contact_force
            #
            #     # Torque from the contact point (cross product)
            #     forces[jnt_idx].angular += _casadi_cross(translation_contact_to_joint, contact_force)
            # else:
            #     forces[jnt_idx] += self.robot.cdata.oMi[jnt_idx].act(F[i])
            forcetpl = cpin.Force.Zero()
            forcetpl.linear = F[i][:3]

            if self.force_dof == 6:
                forcetpl.angular = F[i][3:]
            elif self.force_dof == 5:
                forcetpl.angular[0] = F[i][3]
                forcetpl.angular[2] = F[i][4]
            forces[jnt_idx] += self.robot.cdata.oMi[jnt_idx].act(forcetpl)

        return forces

    def create_constraint(self):
        """
        For kinematics only integrate the velocities, ignore accelerations
        """
        nq = self.robot.model.nq
        nv = self.robot.model.nv
        nj_act = self.robot.nj_act

        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)
        u = ca.SX.sym("u", nj_act)

        # B = np.concatenate((np.zeros((nv - nj_act, nj_act)), np.eye(nj_act)))
        # tau = B @ u

        # if self.contacts:
        #     F = []
        #     F_names = []
        #     for i in range(len(self.parameters["contact_frames"])):
        #         F.append(ca.SX.sym("F", self.force_dof))
        #         F_names.append(self.parameters["contact_frames"][i] + "_forces")
        #     fext = self.convert_forces(q, F)
        #     a = cpin.aba(self.robot.cmodel, self.robot.cdata, q, v, tau, fext)
        # else:
        #     a = cpin.aba(self.robot.cmodel, self.robot.cdata, q, v, tau)

        # Now make the discrete dynamics
        dt = ca.SX.sym("dt", 1)
        qkp1 = cpin.integrate(self.robot.cmodel, q, v * dt)
        # vkp1 = v + a * dt
        xkp1 = qkp1

        inputs = [q, v, u, dt]
        input_names = ["q", "v", "u", "dt"]
        # if self.contacts:
        #     inputs.extend(F)
        #     input_names.extend(F_names)

        self.discrete_dynamics = ca.Function("disc_dyn", inputs, [xkp1], input_names, ["xkp1"])

    def constraint_function(self, x_k, u, x_kp1, S):
        """Constraint function for dynamics constraint.
            The first value of S contains the total time for the domain.
        """
        if self.fixed_time:
            dt = self.parameters["T"] / self.parameters["nodes"]
        else:
            dt = S[self.index_key["T"][0]:self.index_key["T"][1]] / self.parameters["nodes"]

        q_k = x_k[self.index_key["q"][0]:self.index_key["q"][1]]
        v_k = x_k[self.index_key["v"][0]:self.index_key["v"][1]]
        tau = u[self.index_key["u"][0]:self.index_key["u"][1]]
        # if self.contacts:
        #     # idx = []
        #     F = []
        #     for i in range(len(self.parameters["contact_frames"])):
        #         idx = list(range(self.index_key[self.parameters["contact_frames"][i]][0],
        #                          self.index_key[self.parameters["contact_frames"][i]][1]))
        #         F.extend([u[idx]])
        #     x_kp1_constraint = self.discrete_dynamics(q_k, v_k, tau, dt, *F)
        # else:

        x_kp1_constraint = self.discrete_dynamics(q_k, v_k, tau, dt)

        return x_kp1[:self.robot.model.nq] - x_kp1_constraint

    def evaluate(self, x_k, u, x_k_plus_1, S):
        """Evaluate dynamics constraint: function(x_k, u, x_k+1, S)."""
        return self.constraint_function(x_k, u, x_k_plus_1, S)