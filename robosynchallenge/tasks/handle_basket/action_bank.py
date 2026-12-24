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

"""Bind the basket handle grasp, milk placement and carry motion."""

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

from ..insertion_targets import InsertionPlaceFactory
from ..task_program_adapter import compose_task_program

class BasketHandlePickup(RegisteredSemanticLowerer):
    """Bind the authored handle arc to the native rigid-object PickUp skill."""

    call_id = "robosyn.pick_basket_handle"
    revision = "1"
    target_descriptor = PickUp.descriptor()
    effect_contract_kind = SemanticEffectKind.ATTACH
    requires_unoccupied_slots = ("primary",)

    def __init__(self, semantics):
        self.semantics = semantics

    def lower(self, call, *, context, bound, option_template):
        basket = context.scene.entities["basket"].pose
        tilt = math.sqrt(0.5)
        local_grasp = basket.new_tensor(
            ((tilt, 0, tilt, 0), (tilt, 0, -tilt, 0.169), (0, 1, 0, 0), (0, 0, 0, 1))
        )
        return SemanticLowering(
            goal=GraspGoal(semantics=self.semantics, grasp_xpos=basket @ local_grasp),
            registered_effect=RegisteredSemanticEffect(
                effect_kind=SemanticEffectKind.ATTACH,
                held_objects=(
                    RegisteredHeldObjectEffect(
                        expectation_id="primary",
                        relation=HeldObjectRelation.ATTACHED,
                        object_id="basket",
                        slot_id="primary",
                    ),
                ),
            ),
        )


class BasketHandlePickupFactory:
    call_id = BasketHandlePickup.call_id
    revision = BasketHandlePickup.revision
    target_descriptor = BasketHandlePickup.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine):
        basket = scene_registry.resolve("basket", expected_type=SceneObjectRef)
        affordance = scene_registry.resolve_affordance(
            basket, capability="affordance.grasp", explicit="basket_grasp"
        )
        return BasketHandlePickup(
            scene_registry.object_semantics(basket, affordance=affordance)
        )


class BasketCarry(RegisteredSemanticLowerer):
    """Select a reachable transfer that keeps the loaded basket level."""

    call_id = "simulation.move_held_object"
    revision = "1"
    target_descriptor = MoveHeldObject.descriptor()
    preserves_symbolic_state = True

    def __init__(self, robot):
        self.robot = robot

    def lower(self, call, *, context, bound, option_template):
        table = context.scene.entities["table"].pose
        basket = context.scene.entities["basket"].pose
        endpoint = bound.binding.resources["primary"].endpoints["motion"]
        arm = endpoint.runtime_target
        held = context.task.get_held_object(endpoint.task_state_key)
        if held is None or held.semantics.entity_id != "basket":
            raise ValueError("Basket transfer requires the handle grasp.")
        offsets = table.new_tensor(
            [
                (x, y, height)
                for x in (-0.125, -0.17, -0.21, -0.255)
                for y in (0.065, 0.085, 0.11)
                for height in (0.13, 0.16)
            ]
        )
        targets = basket[:, None].expand(-1, len(offsets), -1, -1).clone()
        targets[..., :3, 3] = table[:, None, :3, 3] + offsets
        joints = context.robot.qpos[:, list(arm.joint_ids)]
        wrist = self.robot.compute_fk(
            qpos=joints, name=arm.control_part, to_matrix=True, env_ids=context.env_ids
        )
        observed_relation = torch.linalg.solve(basket, wrist)
        planned_relation = held.object_to_eef.to(basket)
        if planned_relation.ndim == 2:
            planned_relation = planned_relation.expand(context.batch_size, -1, -1)
        # Approach the destination from the same side before translating left.
        near = targets.clone()
        near[..., 1, 3] = basket[:, None, 1, 3]
        actual_targets = torch.stack((near, targets), dim=2)
        wrist_targets = actual_targets @ observed_relation[:, None, None]
        poses = wrist_targets.flatten(1, 2)
        seeds = joints[:, None].expand(-1, poses.shape[1], -1)
        success, solutions = self.robot.compute_batch_ik(
            pose=poses, joint_seed=seeds, name=arm.control_part, env_ids=context.env_ids
        )
        layout = (context.batch_size, len(offsets), 2)
        valid = success.reshape(layout).all(dim=-1)
        costs = (
            (solutions - seeds)
            .square()
            .sum(dim=-1)
            .reshape(layout)
            .sum(dim=-1)
            .masked_fill(~valid, torch.inf)
        )
        rows = torch.arange(context.batch_size, device=basket.device)
        selected = wrist_targets[rows, costs.argmin(dim=-1)] @ (
            torch.linalg.inv(planned_relation)[:, None]
        )
        failures = {
            int(
                context.env_ids[row]
            ): "No level carry pose is reachable with the handle grasp."
            for row in (~valid.any(dim=1)).nonzero().flatten().tolist()
        }
        return SemanticLowering(
            goal=HeldObjectPoseGoal(selected), failed_preconditions=failures
        )


class BasketCarryFactory:
    call_id = BasketCarry.call_id
    revision = BasketCarry.revision
    target_descriptor = BasketCarry.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine):
        return BasketCarry(robot)


_BASKET_DEPLOYMENT, ADAPTER = compose_task_program(
    "handle_basket",
    (
        InsertionPlaceFactory(
            "milk",
            "basket",
            # Release on the near side of the handle in the rotated basket frame.
            (0.0, 0.12, -0.075),
            ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
            above_opening=0.025,
            yaw_candidates=tuple(index * math.pi / 8 for index in range(16)),
            tilt_candidates=(0.0, -0.26, 0.26),
        ),
        BasketCarryFactory(),
    ),
    additional_lowerers=(BasketHandlePickupFactory(),),
    motion_presets={"clear_left_arm": {"sample_count": 50}},
)
PROGRAM = load_task_program(
    _BASKET_DEPLOYMENT.program_path,
    integration=_BASKET_DEPLOYMENT.selection,
    validation_context=ADAPTER.registration.catalog,
)
