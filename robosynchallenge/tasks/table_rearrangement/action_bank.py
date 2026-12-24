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

"""Bind cutlery pickup and placement in the table setting."""


from embodichain.lab.sim.atomic_skills import GraspGoal, PickUp
from embodichain.lab.task_program.compiler.lowering import (
    HeldObjectRelation,
    RegisteredHeldObjectEffect,
    RegisteredSemanticEffect,
    RegisteredSemanticLowerer,
    SemanticEffectKind,
    SemanticLowering,
)
from embodichain.lab.task_program.language.loader import load_task_program
from embodichain.lab.task_program.semantics import SceneObjectRef

from ..task_program_adapter import compose_task_program
class CutleryPickup(RegisteredSemanticLowerer):
    """Ground object-local fork and spoon grasps for the native PickUp skill."""

    call_id = "robosyn.pick_cutlery"
    target_descriptor = PickUp.descriptor()
    effect_contract_kind = SemanticEffectKind.ATTACH
    requires_unoccupied_slots = ("primary",)
    grasp_frames = {
        "fork": (
            (0.98993, -0.00666, 0.14143, 0.0026),
            (0.00864, -0.99419, -0.10732, -0.0025),
            (0.14133, 0.10746, -0.98411, -0.0016),
            (0, 0, 0, 1),
        ),
        "spoon": (
            (0.95458, 0.01288, 0.29769, -0.0109),
            (0.01664, -0.99981, -0.01010, -0.0018),
            (0.29751, 0.01459, -0.95461, -0.0018),
            (0, 0, 0, 1),
        ),
    }

    def __init__(self, semantics):
        self.semantics = semantics

    def lower(self, call, *, context, bound, option_template):
        object_id = call.arguments["object"]
        pose = context.scene.entities[object_id].pose
        grasp = pose @ pose.new_tensor(self.grasp_frames[object_id])
        return SemanticLowering(
            goal=GraspGoal(semantics=self.semantics[object_id], grasp_xpos=grasp),
            registered_effect=RegisteredSemanticEffect(
                effect_kind=SemanticEffectKind.ATTACH,
                held_objects=(
                    RegisteredHeldObjectEffect(
                        expectation_id="primary",
                        relation=HeldObjectRelation.ATTACHED,
                        object_id=object_id,
                        slot_id="primary",
                    ),
                ),
            ),
        )


class CutleryPickupFactory:
    call_id = CutleryPickup.call_id
    revision = "1"
    target_descriptor = CutleryPickup.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine):
        semantics = {}
        for object_id in CutleryPickup.grasp_frames:
            entity = scene_registry.resolve(object_id, expected_type=SceneObjectRef)
            affordance = scene_registry.resolve_affordance(
                entity, capability="affordance.grasp", explicit=f"{object_id}_grasp"
            )
            semantics[object_id] = scene_registry.object_semantics(
                entity, affordance=affordance
            )
        return CutleryPickup(semantics)


_TABLE_DEPLOYMENT, ADAPTER = compose_task_program(
    "table_rearrangement",
    (),
    additional_lowerers=(CutleryPickupFactory(),),
)
PROGRAM = load_task_program(
    _TABLE_DEPLOYMENT.program_path,
    integration=_TABLE_DEPLOYMENT.selection,
    validation_context=ADAPTER.registration.catalog,
)
