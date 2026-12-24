# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Plan a native switch stroke for the mixer."""

import torch

from embodichain.compute.geometry import nearest_half_turn_pose
from embodichain.lab.sim.atomic_skills import (
    JointPositionGoal,
    MoveJoints,
)
from embodichain.lab.task_program.compiler.lowering import (
    RegisteredSemanticLowerer,
    SemanticLowering,
)
from embodichain.lab.task_program.language.loader import load_task_program
from embodichain.utils.math import axis_angle_to_rotation_matrix

from ..insertion_targets import InsertionPlaceFactory, _closed_jaw_targets
from ..task_program_adapter import compose_task_program

SWITCH_POSITION = (-0.1176, 0.0, 0.056)
_SWITCH_APPROACH = 0.055
_SWITCH_STROKE = 0.019
_SWITCH_STROKE_SAMPLES = 24
_SWITCH_EXECUTION_SAMPLES = (0, 6, 12, 16, 17, 18, 21, 23)
_SWITCH_HOLD_STEPS = 4
_SWITCH_CONTACT_ROTATION = (
    (0.34695238, 0.56999016, 0.74480563),
    (0.90711051, -0.00218471, -0.42088687),
    (-0.23827420, 0.82164878, -0.51780206),
)


class MixerPressLowerer(RegisteredSemanticLowerer):
    call_id = "robosyn.press_mixer_switch"
    target_descriptor = MoveJoints.descriptor()
    preserves_symbolic_state = True

    def __init__(self, robot):
        self.robot = robot

    def lower(self, call, *, context, bound, option_template):
        target = call.arguments["object"]
        if target != "mixer":
            raise ValueError("Mixer press requires the mixer scene entity.")
        pose = context.scene.entities[target].pose
        motion = bound.binding.resources["primary"].endpoints["motion"].runtime_target
        joints = context.robot.qpos[:, self.robot.get_joint_ids("left_arm")]
        tcp = self.robot.compute_fk(
            qpos=joints, name="left_arm", to_matrix=True, env_ids=context.env_ids
        )
        # The switch point and press axis are fixed. A small roll keeps the
        # Cartesian stroke on one reachable IK branch as the mixer pose varies.
        rolls = pose.new_tensor((0.0, -0.14, 0.14, -0.28, 0.28, -0.42, 0.42))
        local_rotation = pose.new_tensor(_SWITCH_CONTACT_ROTATION) @ (
            axis_angle_to_rotation_matrix(rolls[:, None] * pose.new_tensor((0, 0, 1)))
        )
        contact = pose[:, None].expand(-1, len(rolls), -1, -1).clone()
        contact[..., :3, :3] = pose[:, None, :3, :3] @ local_rotation
        contact[..., :3, 3] = (
            pose[:, :3, 3] + pose[:, :3, :3] @ pose.new_tensor(SWITCH_POSITION)
        )[:, None]
        contact = nearest_half_turn_pose(
            contact.flatten(0, 1), tcp.repeat_interleave(len(rolls), dim=0)
        )
        stroke = torch.linspace(
            -_SWITCH_APPROACH,
            _SWITCH_STROKE,
            _SWITCH_STROKE_SAMPLES,
            dtype=pose.dtype,
            device=pose.device,
        )
        path = contact[:, None].expand(-1, len(stroke), -1, -1).clone()
        path[..., :3, 3] += contact[:, None, :3, 2] * stroke[None, :, None]
        valid, solutions = self.robot.compute_batch_ik(
            pose=path,
            joint_seed=joints.repeat_interleave(len(rolls), dim=0),
            name="left_arm",
            env_ids=context.env_ids.repeat_interleave(len(rolls)),
            continuous=True,
        )
        continuous = solutions.diff(dim=1).abs().amax(dim=(1, 2)) <= 0.20
        feasible = (valid.all(dim=1) & continuous).reshape(context.batch_size, -1)
        score = rolls.abs().expand_as(feasible).masked_fill(~feasible, torch.inf)
        rows = torch.arange(context.batch_size, device=pose.device)
        solved = solutions.reshape(context.batch_size, len(rolls), len(stroke), -1)
        # Keep the dense IK screen, then stop only at selected waypoints.
        # Retain samples around contact and the exact full-stroke endpoint.
        press = solved[rows, score.argmin(dim=1)][:, _SWITCH_EXECUTION_SAMPLES]
        hold = press[:, -1:].expand(-1, _SWITCH_HOLD_STEPS, -1)
        arm_targets = torch.cat(
            (joints[:, None], press, hold, press[:, :-1].flip(dims=(1,))), dim=1
        )
        targets = _closed_jaw_targets(
            self.robot, context, list(motion.joint_ids), arm_targets, "left"
        )
        return SemanticLowering(
            goal=JointPositionGoal(targets),
            failed_preconditions={
                int(
                    context.env_ids[row]
                ): "No continuous wrist path reaches the mixer switch."
                for row in (~feasible.any(dim=1)).nonzero().flatten().tolist()
            },
        )


class MixerPressFactory:
    call_id = MixerPressLowerer.call_id
    revision = "1"
    target_descriptor = MixerPressLowerer.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine):
        return MixerPressLowerer(robot)


_BEAKER_PLACEMENT = InsertionPlaceFactory(
    "beaker",
    "mixer",
    (0, 0, 0.09),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    arm_side="right",
    above_opening=0.020,
    offset_in_world=True,
)

_DEPLOYMENT, ADAPTER = compose_task_program(
    "mixer_operating",
    (_BEAKER_PLACEMENT,),
    additional_lowerers=(MixerPressFactory(),),
)
PROGRAM = load_task_program(
    _DEPLOYMENT.program_path,
    integration=_DEPLOYMENT.selection,
    validation_context=ADAPTER.registration.catalog,
)
