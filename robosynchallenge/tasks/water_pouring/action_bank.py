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

"""Bind the cup and pouring motions for the two scene variants."""

import math

import torch

from embodichain.lab.sim.atomic_skills import (
    GraspGoal,
    HeldObjectPoseGoal,
    MoveHeldObject,
    PickUp,
)
from embodichain.lab.task_program.semantics import SceneObjectRef
from embodichain.lab.task_program.compiler.lowering import (
    HeldObjectRelation,
    RegisteredHeldObjectEffect,
    RegisteredSemanticEffect,
    RegisteredSemanticLowerer,
    SemanticEffectKind,
    SemanticLowering,
)
from embodichain.lab.task_program.language.loader import load_task_program
from embodichain.utils.math import axis_angle_to_rotation_matrix

from ..task_program_adapter import compose_task_program

_POUR_ANGLE = -1.10
_BOTTLE_MOUTH_HEIGHT = 0.236


class CupPickup(RegisteredSemanticLowerer):
    """Aim the calibrated paper-cup grasp from the left arm toward the cup."""

    call_id = "robosyn.pick_cup"
    revision = "1"
    target_descriptor = PickUp.descriptor()
    effect_contract_kind = SemanticEffectKind.ATTACH
    requires_unoccupied_slots = ("primary",)

    def __init__(self, robot, semantics) -> None:
        self.robot = robot
        self.left_base = robot.get_link_pose("left_arm_base")[:, :3].clone()
        self.semantics = semantics

    def lower(self, call, *, context, bound, option_template) -> SemanticLowering:
        if call.arguments:
            raise ValueError("robosyn.pick_cup expects no arguments.")
        cup = context.scene.entities["cup"].pose
        offset = cup[:, :2, 3] - self.left_base[context.env_ids, :2].to(cup)
        yaw = torch.atan2(offset[:, 1], offset[:, 0])
        # The round cup's azimuth is randomized. The official grasp uses the
        # base-to-cup bearing and the live cup center as its reference frame.
        # Try nearby headings in order of deviation without changing pitch.
        yaw_offsets = cup.new_tensor((0, -8, 8, -16, 16, -24, 24)).deg2rad()
        count = len(yaw_offsets)
        approach_frames = cup[:, None].expand(-1, count, -1, -1).clone()
        headings = yaw[:, None] + yaw_offsets
        approach_frames[..., :3, :3] = axis_angle_to_rotation_matrix(
            headings[..., None] * cup.new_tensor((0, 0, 1))
        )
        grasps = approach_frames @ option_template.fixed_object_to_eef.to(cup)
        pre_grasps = grasps.clone()
        pre_grasps[..., :3, 3] -= (
            grasps[..., :3, 2] * option_template.pre_grasp_distance
        )
        lifts = grasps.clone()
        lifts[..., 2, 3] += option_template.lift_height
        paths = torch.stack((pre_grasps, grasps, lifts), dim=2)
        arm = bound.binding.resources["primary"].endpoints["motion"].runtime_target
        joints = context.robot.qpos[:, list(arm.joint_ids)]
        reachable, _ = self.robot.compute_batch_ik(
            pose=paths.flatten(0, 1),
            joint_seed=joints.repeat_interleave(count, dim=0),
            name=arm.control_part,
            env_ids=context.env_ids.repeat_interleave(count),
            continuous=True,
        )
        valid = reachable.all(dim=-1).reshape(-1, count)
        rows = torch.arange(cup.shape[0], device=cup.device)
        grasp = grasps[rows, valid.to(torch.int32).argmax(dim=1)]
        return SemanticLowering(
            goal=GraspGoal(semantics=self.semantics, grasp_xpos=grasp),
            failed_preconditions={
                int(context.env_ids[row]): "No reachable side grasp for the cup."
                for row in (~valid.any(dim=1)).nonzero().flatten().tolist()
            },
            registered_effect=RegisteredSemanticEffect(
                effect_kind=SemanticEffectKind.ATTACH,
                held_objects=(
                    RegisteredHeldObjectEffect(
                        expectation_id="primary",
                        relation=HeldObjectRelation.ATTACHED,
                        object_id="cup",
                        slot_id="primary",
                    ),
                ),
            ),
        )


class CupPickupFactory:
    call_id = CupPickup.call_id
    revision = CupPickup.revision
    target_descriptor = CupPickup.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine) -> CupPickup:
        cup = scene_registry.resolve("cup", expected_type=SceneObjectRef)
        affordance = scene_registry.resolve_affordance(
            cup, capability="affordance.grasp", explicit="cup_grasp"
        )
        return CupPickup(
            robot, scene_registry.object_semantics(cup, affordance=affordance)
        )


def _pour_arc(cup):
    """Upright, midway and tilted poses that aim the bottle mouth at the cup."""
    # The approach can come from either side of the cup. Limiting yaw to
    # the cup's front arc leaves some valid bottle grasps with no pour pose.
    headings = torch.arange(-12, 12, device=cup.device, dtype=cup.dtype)
    headings *= math.pi / 12
    heights = cup.new_tensor((0.045, 0.065, 0.085, 0.105, 0.125))
    yaw = headings.repeat(len(heights))
    roll = cup.new_tensor((1.0, 0.0, 0.0))
    up = cup.new_tensor((0.0, 0.0, 1.0))
    rotation = axis_angle_to_rotation_matrix(yaw[:, None] * up)
    upright = rotation @ axis_angle_to_rotation_matrix(roll * (math.pi / 2))
    tilted = upright @ axis_angle_to_rotation_matrix(roll * _POUR_ANGLE)
    # The in-place Pour skill rotates about the bottle's authored local X.
    mouth = cup.new_tensor((0.0, _BOTTLE_MOUTH_HEIGHT, 0.0))
    mouth_at_tilt = tilted @ mouth
    offsets = heights.repeat_interleave(len(headings))[:, None] * up
    pivot = cup[:, None, :3, 3] + offsets
    pivot[..., :2] -= mouth_at_tilt[:, :2]
    targets = cup[:, None].expand(-1, len(yaw), -1, -1).clone()
    targets[..., :3, :3] = upright
    targets[..., :3, 3] = pivot
    mid_tilt = upright @ axis_angle_to_rotation_matrix(roll * (_POUR_ANGLE / 2))
    pour_path = targets[:, :, None].expand(-1, -1, 3, -1, -1).clone()
    pour_path[:, :, 1, :3, :3] = mid_tilt
    pour_path[:, :, 2, :3, :3] = tilted
    return pour_path, (1 - headings.cos()).repeat(len(heights))


class BottlePickup(RegisteredSemanticLowerer):
    """Approach upright bottles at the body and fallen bottles from above."""

    call_id = "robosyn.pick_bottle"
    revision = "1"
    target_descriptor = PickUp.descriptor()
    effect_contract_kind = SemanticEffectKind.ATTACH
    requires_unoccupied_slots = ("primary",)

    def __init__(self, semantics, robot, grasp_generator):
        self.semantics = semantics
        self.robot = robot
        self.right_base = robot.get_link_pose("right_arm_base")[:, :3].clone()
        self.grasp_generator = grasp_generator

    def _screen_grasps(self, bottle, center, direction, context, bound, options):
        yaw = bottle.new_tensor((0.0, -0.52, 0.52, -1.05, 1.05, -1.57, 1.57))
        height = bottle.new_tensor((0.016, 0.006, 0.026)).repeat_interleave(len(yaw))
        yaw = yaw.repeat(3)
        turn = axis_angle_to_rotation_matrix(yaw[:, None] * bottle.new_tensor((0, 0, 1)))
        approach = (turn[None] @ direction[:, None, :, None]).squeeze(-1)
        approach[..., 2] = -0.25
        approach = torch.nn.functional.normalize(approach, dim=-1)
        axis = bottle[:, None, :3, 1].expand_as(approach)
        # Approach a bottle lying on its side from above. A tall upright
        # bottle is gripped across the barrel from the robot's side.
        if options.approach_along_grasp_axis:
            approach = torch.where(
                axis[..., 2:].abs() > 0.85,
                approach,
                bottle.new_tensor((0.0, 0.0, -1.0)),
            )
        # Approach slightly toward the base of the bottle so the loaded
        # wrist clears the cup during transport and the return from pouring.
        approach = torch.nn.functional.normalize(approach - 0.15 * axis, dim=-1)
        lateral = torch.nn.functional.normalize(
            torch.linalg.cross(approach, axis), dim=-1
        )
        grasps = bottle[:, None].expand(-1, len(yaw), -1, -1).clone()
        grasps[..., :3, 0] = torch.linalg.cross(lateral, approach)
        grasps[..., :3, 1] = lateral
        grasps[..., :3, 2] = approach
        # Seat the cylindrical waist inside the pads before closing.
        grasps[..., :3, 3] = center[:, None] + height[:, None] * axis + 0.005 * approach
        valid_geometry = torch.ones(
            grasps.shape[:2], device=grasps.device, dtype=torch.bool
        )
        rank_bias = grasps.new_zeros(grasps.shape[:2])
        upright = axis[:, 0, 2] > 0.85
        if not upright.all():
            # Fallen bottles may need contact pairs outside the upright ring.
            candidates = self.semantics.affordance.get_grasp_candidates(
                self.grasp_generator, bottle, approach[:, 0]
            )
            along_barrel = (
                (candidates.poses[..., :3, 3] - center[:, None])
                * bottle[:, None, :3, 1]
            ).sum(dim=-1)
            suitable = candidates.valid & ~upright[:, None] & (along_barrel.abs() <= 0.043)
            count = min(12, candidates.poses.shape[1])
            shortlist = candidates.costs.masked_fill(~suitable, torch.inf).topk(
                count, dim=1, largest=False
            ).indices
            rows = torch.arange(context.batch_size, device=grasps.device)[:, None]
            native_valid = suitable[rows, shortlist]
            native = torch.where(
                native_valid[..., None, None],
                candidates.poses[rows, shortlist],
                grasps[:, :1],
            )
            grasps = torch.cat((native, grasps), dim=1)
            valid_geometry = torch.cat((native_valid, valid_geometry), dim=1)
            rank_bias = torch.cat(
                (grasps.new_zeros((context.batch_size, count)), rank_bias + 1.0), dim=1
            )

        pre_grasp = grasps.clone()
        pickup_direction = grasps[..., :3, 2] if options.approach_along_grasp_axis else (
            torch.nn.functional.normalize(options.approach_direction.to(bottle), dim=-1)
            .reshape(-1, 1, 3)
        )
        pre_grasp[..., :3, 3] -= pickup_direction * options.pre_grasp_distance
        lift = grasps.clone()
        lift[..., 2, 3] += options.lift_height
        waypoints = torch.stack((pre_grasp, grasps, lift), dim=2)
        arm = bound.binding.resources["primary"].endpoints["motion"].runtime_target
        joints = context.robot.qpos[:, list(arm.joint_ids)]
        grasp_count = grasps.shape[1]
        if options.cartesian_lift and options.approach_along_grasp_axis:
            # Endpoints alone can straddle an IK singularity. Screen the
            # same vertical lift before handing the grasp to native PickUp.
            lift_steps = max(2, math.ceil(options.lift_height / 0.004))
            heights = torch.linspace(
                0, options.lift_height, lift_steps + 1,
                dtype=bottle.dtype, device=bottle.device,
            )[1:]
            lift_path = grasps[:, :, None].expand(-1, -1, lift_steps, -1, -1).clone()
            lift_path[..., 2, 3] += heights
            waypoints = torch.cat((waypoints[:, :, :2], lift_path), dim=2)
            valid, qpos = self.robot.compute_batch_ik(
                pose=waypoints.flatten(0, 1),
                joint_seed=joints.repeat_interleave(grasp_count, dim=0),
                name=arm.control_part,
                env_ids=context.env_ids.repeat_interleave(grasp_count),
                continuous=True,
            )
            smooth_lift = qpos[:, 1:].diff(dim=1).abs().amax(dim=(1, 2)) <= 0.09
            valid_geometry &= smooth_lift.reshape(context.batch_size, grasp_count)
        else:
            poses = waypoints.flatten(1, 2)
            valid, qpos = self.robot.compute_batch_ik(
                pose=poses,
                joint_seed=joints[:, None].expand(-1, poses.shape[1], -1),
                name=arm.control_part,
                env_ids=context.env_ids,
            )
        valid = valid.reshape(context.batch_size, grasp_count, -1).all(dim=2)
        valid &= valid_geometry
        qpos = qpos.reshape(context.batch_size, grasp_count, waypoints.shape[2], -1)
        start_cost = (qpos[:, :, 0] - joints[:, None]).square().sum(dim=-1)
        motion_cost = qpos.diff(dim=2).square().sum(dim=(-1, -2))
        pour_path, side_cost = _pour_arc(context.scene.entities["cup"].pose)
        pour_count = pour_path.shape[1]
        object_to_tcp = torch.linalg.solve(bottle[:, None], grasps)
        pour_poses = (pour_path[:, None] @ object_to_tcp[:, :, None, None]).flatten(1, 3)
        lift_joints = qpos[:, :, -1]
        pour_seeds = lift_joints[:, :, None, None].expand(-1, -1, pour_count, 3, -1)
        can_pour, pour_joints = self.robot.compute_batch_ik(
            pose=pour_poses,
            joint_seed=pour_seeds.flatten(1, 3),
            name=arm.control_part,
            env_ids=context.env_ids,
        )
        pour_plan_shape = (context.batch_size, grasp_count, pour_count, 3)
        can_pour = can_pour.reshape(pour_plan_shape).all(dim=-1)
        pour_joints = pour_joints.reshape(*pour_plan_shape, -1)
        transfer_cost = (
            (pour_joints[..., 0, :] - lift_joints[:, :, None, :]).square().sum(dim=-1)
        )
        tilt_cost = pour_joints.diff(dim=3).square().sum(dim=(-1, -2))
        pour_cost = (transfer_cost + 2 * tilt_cost + side_cost).masked_fill(
            ~can_pour, torch.inf
        )
        valid_for_pour = valid & can_pour.any(dim=2)
        has_pour_plan = valid_for_pour.any(dim=1, keepdim=True)
        travel_cost = start_cost + motion_cost + rank_bias
        cost = torch.where(
            has_pour_plan,
            (travel_cost + pour_cost.amin(dim=2)).masked_fill(~valid_for_pour, torch.inf),
            travel_cost.masked_fill(~valid, torch.inf),
        )
        rows = torch.arange(context.batch_size, device=bottle.device)
        return grasps[rows, cost.argmin(dim=1)], valid.any(dim=1)

    def lower(self, call, *, context, bound, option_template):
        bottle = context.scene.entities["bottle"].pose
        axis = bottle[:, :3, 1]
        effect = RegisteredSemanticEffect(
            effect_kind=SemanticEffectKind.ATTACH,
            held_objects=(
                RegisteredHeldObjectEffect(
                    expectation_id="primary",
                    relation=HeldObjectRelation.ATTACHED,
                    object_id="bottle",
                    slot_id="primary",
                ),
            ),
        )
        if not option_template.approach_along_grasp_axis and not bool((axis[:, 2] > 0.90).all()):
            return SemanticLowering(
                goal=GraspGoal(semantics=self.semantics), registered_effect=effect
            )
        center = bottle[:, :3, 3] + 0.105 * axis
        direction = center - self.right_base[context.env_ids].to(center)
        direction[:, 2] = 0.0
        direction = torch.nn.functional.normalize(direction, dim=1)
        wrist, feasible = self._screen_grasps(
            bottle, center, direction, context, bound, option_template
        )
        return SemanticLowering(
            goal=GraspGoal(semantics=self.semantics, grasp_xpos=wrist),
            failed_preconditions={
                int(context.env_ids[row]): "No pickup pose for the pour arc."
                for row in (~feasible).nonzero().flatten().tolist()
            },
            registered_effect=effect,
        )


class BottlePickupFactory:
    call_id = BottlePickup.call_id
    revision = BottlePickup.revision
    target_descriptor = BottlePickup.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine):
        bottle = scene_registry.resolve("bottle", expected_type=SceneObjectRef)
        affordance = scene_registry.resolve_affordance(
            bottle, capability="affordance.grasp", explicit="bottle_grasp"
        )
        return BottlePickup(
            scene_registry.object_semantics(bottle, affordance=affordance),
            robot,
            engine.grasp_pose_generators.get("right_eef"),
        )


class BottlePourPosition(RegisteredSemanticLowerer):
    """Find an upright bottle pose whose in-place tilt reaches the cup."""

    call_id = "robosyn.position_bottle_to_pour"
    revision = "1"
    target_descriptor = MoveHeldObject.descriptor()
    effect_contract_kind = SemanticEffectKind.ATTACH

    def __init__(self, robot):
        self.robot = robot

    def lower(self, call, *, context, bound, option_template):
        endpoint = bound.binding.resources["primary"].endpoints["motion"]
        arm = endpoint.runtime_target
        held = context.task.get_held_object(endpoint.task_state_key)
        if held is None or held.semantics.entity_id != "bottle":
            raise ValueError("Pour positioning requires the held bottle.")
        cup = context.scene.entities["cup"].pose
        bottle = context.scene.entities["bottle"].pose
        joints = context.robot.qpos[:, list(arm.joint_ids)]
        pour_path, approach_side_cost = _pour_arc(cup)
        targets = pour_path[:, :, 0]
        candidate_count = pour_path.shape[1]
        wrist = self.robot.compute_fk(
            qpos=joints, name=arm.control_part, to_matrix=True, env_ids=context.env_ids
        )
        observed = torch.linalg.solve(bottle, wrist)
        planned = held.object_to_eef.to(cup).expand_as(bottle)
        via = targets.clone()
        via[..., 1, 3] = bottle[:, None, 1, 3]
        via[..., 2, 3] = torch.maximum(
            targets[..., 2, 3], bottle[:, None, 2, 3]
        )
        full_path = torch.cat((via[:, :, None], pour_path), dim=2)
        poses = (full_path @ observed[:, None, None]).flatten(1, 2)
        seeds = joints[:, None].expand(-1, poses.shape[1], -1)
        valid, qpos = self.robot.compute_batch_ik(
            pose=poses, joint_seed=seeds, name=arm.control_part, env_ids=context.env_ids
        )
        path_length = full_path.shape[2]
        valid = valid.reshape(context.batch_size, candidate_count, path_length).all(dim=-1)
        qpos = qpos.reshape(context.batch_size, candidate_count, path_length, -1)
        approach_cost = (qpos[:, :, 0] - joints[:, None]).square().sum(dim=-1)
        tilt_cost = qpos.diff(dim=2).square().sum(dim=(-1, -2))
        # Prefer keeping the bottle on the side of the arm holding it.
        cost = (approach_cost + 2 * tilt_cost + approach_side_cost).masked_fill(
            ~valid, torch.inf
        )
        # Avoid passing the bottle across the cup or turning its barrel
        # unnecessarily inside the jaws.
        grip_rotation = (targets[..., :3, 0] * bottle[:, None, :3, 0]).sum(dim=-1)
        cost = cost + 4 * (1 - grip_rotation)
        right_side = targets[..., 1, 3] < cup[:, None, 1, 3] - 0.035
        right_side &= (targets[..., 0, 3] >= 0.49) | (targets[..., 1, 3] >= -0.18)
        use_right_side = (right_side & valid).any(dim=1, keepdim=True)
        cost = cost.masked_fill(use_right_side & ~right_side, torch.inf)
        rows = torch.arange(context.batch_size, device=cup.device)
        selected = full_path[rows, cost.argmin(dim=1), :-2]
        selected = selected @ (observed @ torch.linalg.inv(planned))[:, None]
        failures = {
            int(
                context.env_ids[row]
            ): "No reachable upright and tilted bottle pose at the cup."
            for row in (~valid.any(dim=1)).nonzero().flatten().tolist()
        }
        return SemanticLowering(
            goal=HeldObjectPoseGoal(selected, object_id="bottle"),
            failed_preconditions=failures,
            registered_effect=RegisteredSemanticEffect(
                effect_kind=SemanticEffectKind.ATTACH,
                held_objects=(
                    RegisteredHeldObjectEffect(
                        expectation_id="primary",
                        relation=HeldObjectRelation.ATTACHED,
                        object_id="bottle",
                        slot_id="primary",
                        retain_during_segments=("transport",),
                    ),
                ),
            ),
        )


class BottlePourPositionFactory:
    call_id = BottlePourPosition.call_id
    revision = BottlePourPosition.revision
    target_descriptor = BottlePourPosition.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine):
        return BottlePourPosition(robot)


_DEPLOYMENT, POUR_ADAPTER = compose_task_program(
    "water_pouring",
    (),
    additional_lowerers=(CupPickupFactory(), BottlePickupFactory(), BottlePourPositionFactory()),
)
POUR_PROGRAM = load_task_program(
    _DEPLOYMENT.program_path,
    integration=_DEPLOYMENT.selection,
    validation_context=POUR_ADAPTER.registration.catalog,
)
