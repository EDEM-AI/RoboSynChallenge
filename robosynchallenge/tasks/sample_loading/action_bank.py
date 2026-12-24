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

"""Bind tube pickup, insertion and release for the sample rack."""

from dataclasses import replace

from embodichain.lab.task_program.language.loader import load_task_program

from ..handover_targets import ReachableHandover, ReachableHandoverFactory
from ..insertion_targets import (
    InsertionAlignmentFactory,
    InsertionLoweringFactory,
    InsertionPlaceFactory,
)
from ..task_program_adapter import compose_task_program


_TUBE_CLEARANCE = 0.010
# The left guide of the central pair has clearance for the full-size tube.
_TUBE_PLACE = InsertionPlaceFactory(
    "test_tube",
    "rack",
    (-0.01105, -0.0001, 0.067),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    follow_receptacle_vertical=True,
    above_opening=0.086,
    tilt_candidates=(0.0, -0.12, 0.12),
)


class TubeHandover(ReachableHandover):
    call_id = "robosyn.hand_over_test_tube"

    def rank_candidates(self, context, arm, candidates, tube, valid, cost, joints):
        return self.rank_insertion_candidates(
            context, arm, candidates, tube, valid, cost, joints,
            eligible=valid, placement=_TUBE_PLACE, clearance=_TUBE_CLEARANCE,
        )


class TubeHandoverFactory(ReachableHandoverFactory):
    call_id = TubeHandover.call_id
    object_id = "test_tube"
    lowerer_type = TubeHandover


def _tube_deployment():
    deployment, adapter = compose_task_program(
        "sample_loading",
        (replace(_TUBE_PLACE, release_at_current_pose=True),),
        additional_lowerers=(
            TubeHandoverFactory(),
            InsertionAlignmentFactory(_TUBE_PLACE, lift_height=_TUBE_CLEARANCE),
            InsertionLoweringFactory(_TUBE_PLACE),
        ),
        use_scene_grasp_options=True,
        motion_presets={"tube_handover": {"sample_count": 98}},
    )
    program = load_task_program(
        deployment.program_path,
        integration=deployment.selection,
        validation_context=adapter.registration.catalog,
    )
    return deployment, adapter, program


_TUBE_DEPLOYMENT, ADAPTER, PROGRAM = _tube_deployment()
