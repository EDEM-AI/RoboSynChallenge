"""Evaluate the same physical placement predicates for experts and policies."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch

from embodichain.lab.evaluation import EvaluationStatus
from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.atomic_skills import GraspGoal, PickUp
from embodichain.lab.sim.sensors.contact.sensor import ContactSensorCfg
from embodichain.lab.task_program.compiler.lowering import (
    HeldObjectRelation,
    RegisteredHeldObjectEffect,
    RegisteredSemanticEffect,
    RegisteredSemanticLowerer,
    SemanticEffectKind,
    SemanticLowering,
)
from embodichain.lab.task_program.integrations.simulation.policies import (
    default_simulation_settle_presets,
)
from embodichain.lab.task_program.language.loader import load_task_program
from embodichain.lab.task_program.semantics import SceneObjectRef
from embodichain.utils.utility import load_config

from .cutlery_parallel import CutleryParallelSafetyFactory
from .handover_targets import ReachableHandover, ReachableHandoverFactory
from .insertion_targets import (
    InsertionAlignmentFactory,
    InsertionLoweringFactory,
    InsertionPlaceFactory,
)
from .task_program_adapter import InvocationMotionPolicyEnv, compose_task_program
from .tube_seating import (
    CloseTubePusherFactory,
    RetractTubePusherFactory,
    SeatTubeFromRimFactory,
    rack_seating,
)

class MeasuredPlacementEnv(EmbodiedEnv):
    deployment = None
    adapter = None
    simulation_uids = {}
    program = None
    _recorded_replay_steps = None

    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = self.program or self.deployment.load_program()
        super().__init__(cfg=cfg, **kwargs)
        registration = self.adapter.registration
        self._placement_rules = {
            ref: registration.evaluation_conditions[ref]
            for ref in registration.evaluation_final_refs
        }
        fields = {
            field
            for rule in self._placement_rules.values()
            for field in rule.required_fields
        }
        self._placement_fields = {}
        for field in fields:
            namespace, entity, kind = field.split("/")
            if namespace != "rigid_objects" or kind not in {"pose", "frame"}:
                raise ValueError(f"Unsupported placement measurement field {field!r}.")
            uid = self.simulation_uids.get(entity, entity)
            self._placement_fields[field] = (self.sim.get_rigid_object(uid), kind)

    @contextmanager
    def recorded_task_program(self, steps):
        """Use the length of a validated recording as its program boundary."""
        self._recorded_replay_steps = steps
        try:
            yield
        finally:
            self._recorded_replay_steps = None

    def _task_program_completion_mask(self):
        # The SDK executes recorded segments without creating a planning bridge.
        if self._recorded_replay_steps is not None:
            return self._elapsed_steps == self._recorded_replay_steps
        return super()._task_program_completion_mask()

    def is_task_success(self, **kwargs):
        values = {
            field: (
                asset.get_local_pose()
                if kind == "frame"
                else asset.get_local_pose()[:, :3]
            )
            for field, (asset, kind) in self._placement_fields.items()
        }
        satisfied = [
            rule.evaluate(values, batch_size=self.num_envs, device=self.device)[
                ref
            ].status
            == EvaluationStatus.SATISFIED
            for ref, rule in self._placement_rules.items()
        ]
        return torch.stack(satisfied).all(dim=0)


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


_TABLE_DEPLOYMENT, _TABLE_ADAPTER = compose_task_program(
    "table_rearrangement",
    (),
    additional_lowerers=(CutleryPickupFactory(),),
    parallel_safety_factory=CutleryParallelSafetyFactory(),
)
_TABLE_PROGRAM = load_task_program(
    _TABLE_DEPLOYMENT.program_path,
    integration=_TABLE_DEPLOYMENT.selection,
    validation_context=_TABLE_ADAPTER.registration.catalog,
)
_PARALLEL_TABLE_PROGRAM = load_task_program(
    _TABLE_DEPLOYMENT.program_path.with_name("program.parallel.yaml"),
    integration=_TABLE_DEPLOYMENT.selection,
    validation_context=_TABLE_ADAPTER.registration.catalog,
)
_TUBE_CLEARANCE = 0.010
_TUBE_PLACE = InsertionPlaceFactory(
    "test_tube",
    "rack",
    (0.01105, -0.0001, 0.067),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    follow_receptacle_vertical=True,
    above_opening=0.086,
    tilt_candidates=(0.0, -0.12, 0.12),
)
# Leave the tube tip clear of the 36 mm upper guide before applying
# the insertion force at the rim. The left hand only aligns the shaft.
_TUBE_GUIDE_ENTRY = (
    (0.0, 0.0, _TUBE_PLACE.above_opening),
    (0.0, 0.0, 0.070),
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


def _tube_deployment(integration_component=None):
    deployment, adapter = compose_task_program(
        "sample_loading",
        (replace(_TUBE_PLACE, release_at_current_pose=True),),
        additional_lowerers=(
            TubeHandoverFactory(),
            InsertionAlignmentFactory(_TUBE_PLACE, lift_height=_TUBE_CLEARANCE),
            InsertionLoweringFactory(_TUBE_PLACE, _TUBE_GUIDE_ENTRY),
            SeatTubeFromRimFactory(_TUBE_PLACE),
            CloseTubePusherFactory(),
            RetractTubePusherFactory(_TUBE_PLACE),
        ),
        use_scene_grasp_options=True,
        integration_component=integration_component,
        motion_presets={"tube_handover": {"sample_count": 98}},
    )
    program = load_task_program(
        deployment.program_path,
        integration=deployment.selection,
        validation_context=adapter.registration.catalog,
    )
    return deployment, adapter, program


_TUBE_DEPLOYMENT, _TUBE_ADAPTER, _TUBE_PROGRAM = _tube_deployment()
_SHALLOW_TUBE_INTEGRATION = load_config(
    Path(__file__).resolve().parents[1] / "configs/sample_loading/task_program/integration.yaml"
)
_SHALLOW_TUBE_INTEGRATION["profile"]["skill_options"][
    TubeHandover.call_id
]["pre_grasp_distance"] = 0.025
_SHALLOW_TUBE_PRESENTATION = next(
    route
    for route in _SHALLOW_TUBE_INTEGRATION["runtime_services"]["registered_semantic_lowerers"]
    if route.get("target_id") == "handover_presentation"
)
_SHALLOW_TUBE_PRESENTATION["relative_pose"]["quaternion_xyzw"] = [
    0.0,
    0.25881904510252074,
    0.0,
    0.9659258262890683,
]
# The shallow presentation clears the tabletop without raising the receiver
# out of its useful approach range.
_SHALLOW_TUBE_PRESENTATION["relative_pose"]["position"][2] = 0.245
_SHALLOW_TUBE_INTEGRATION["runtime_services"]["grasp_pose_generator_overrides"][
    "left_eef"
]["sample_count"] = 3600
_, _SHALLOW_TUBE_ADAPTER, _SHALLOW_TUBE_PROGRAM = _tube_deployment(_SHALLOW_TUBE_INTEGRATION)


@register_env(
    "RoboSyn-TableRearrangement-v1",
    max_episode_steps=1400,
    task_program_registration=_TABLE_ADAPTER.registration,
    task_program_adapter_factory=_TABLE_ADAPTER,
)
class TableRearrangement(MeasuredPlacementEnv):
    deployment = _TABLE_DEPLOYMENT
    adapter = _TABLE_ADAPTER
    program = _TABLE_PROGRAM

    def __init__(self, cfg, **kwargs):
        if (
            cfg.task_program is None
            and cfg.num_envs == 1
            and (cfg.extensions or {}).get("parallel_cutlery", True)
        ):
            cfg.task_program = _PARALLEL_TABLE_PROGRAM
        super().__init__(cfg=cfg, **kwargs)


@register_env(
    "RoboSyn-SampleLoading-v1",
    max_episode_steps=1500,
    task_program_registration=_TUBE_ADAPTER.registration,
    task_program_adapter_factory=_TUBE_ADAPTER,
)
class SampleLoading(InvocationMotionPolicyEnv, MeasuredPlacementEnv):
    seating_hold_steps = 5
    tube_settle_policy = default_simulation_settle_presets()["rigid_object"]
    call_motion_presets = {
        (_TUBE_PROGRAM.program_id, TubeHandover.call_id): "tube_handover"
    }
    deployment = _TUBE_DEPLOYMENT
    adapter = _TUBE_ADAPTER
    program = _TUBE_PROGRAM
    simulation_uids = {"test_tube": "cube"}

    def __init__(self, cfg, **kwargs):
        if not cfg.enable_sensor:
            raise ValueError(
                "SampleLoading requires a contact sensor to verify gripper release. "
                "Remove --disable_sensor and keep sensors enabled."
            )
        if (cfg.extensions or {}).get("shallow_tube_handover", False):
            if cfg.task_program is None:
                cfg.task_program = _SHALLOW_TUBE_PROGRAM
            adapter = kwargs.get("task_program_adapter_factory")
            if adapter is None or adapter is _TUBE_ADAPTER:
                kwargs["task_program_adapter_factory"] = _SHALLOW_TUBE_ADAPTER
        finger_names = ("left_link7", "left_link8", "right_link7", "right_link8")
        cfg.sensor = [
            *(cfg.sensor or []),
            ContactSensorCfg.from_dict({
                "sensor_type": "ContactSensor",
                "uid": "test_tube_contact",
                "rigid_uid_list": ["cube"],
                "articulation_cfg_list": [{
                    "articulation_uid": "CobotMagic",
                    "link_name_list": list(finger_names),
                }],
                "max_contacts_per_env": 128,
                "filter_need_both_actor": True,
            }),
        ]
        super().__init__(cfg=cfg, **kwargs)
        self._tube = self.sim.get_rigid_object("cube")
        self._rack = self.sim.get_rigid_object("rack")
        self._tube_contact = self.sim.get_sensor("test_tube_contact")
        self._tube_ids = self._tube_contact.get_actor_ids("cube")
        self._finger_ids = self._tube_contact.get_actor_ids("CobotMagic", finger_names)
        self._seated_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._seating_metrics = None

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        rows = (options or {}).get("reset_ids", slice(None))
        self._seated_steps[rows] = 0
        self._seating_metrics = None
        return obs, info

    def is_task_success(self, **kwargs):
        return (self._seated_steps >= self.seating_hold_steps) & super().is_task_success(**kwargs)

    def _evaluate_final_task_acceptance(self):
        """Apply the same seating hold to native expert recording."""
        accepted, completion, measurement = super()._evaluate_final_task_acceptance()
        return accepted & (self._seated_steps >= self.seating_hold_steps), completion, measurement

    def _measure_seating(self):
        tube = self._tube.get_local_pose(to_matrix=True)
        rack = self._rack.get_local_pose(to_matrix=True)
        seated, guide_offset, tip_height = rack_seating(tube, rack)
        contacts = self._tube_contact.get_data()
        a, b = contacts["user_ids"].unbind(dim=-1)
        other = torch.where(a == self._tube_ids, b, a)
        touching_tube = contacts["is_valid"] & ((a == self._tube_ids) | (b == self._tube_ids))
        touching_fingers = (
            touching_tube & (other[..., None] == self._finger_ids[:, None]).any(dim=-1)
        ).any(dim=1)

        displacement = tube[:, :3, 3] - rack[:, :3, 3]
        return {
            "tube_rack_planar_distance_m": displacement[:, :2].norm(dim=1),
            "tube_rack_height_difference_m": displacement[:, 2],
            "tube_in_opening": seated,
            "tube_guide_offset_m": guide_offset,
            "tube_tip_rack_height_m": tip_height,
            "tube_linear_speed_m_s": self._tube.body_data.lin_vel.norm(dim=-1),
            "tube_angular_speed_rad_s": self._tube.body_data.ang_vel.norm(dim=-1),
            "tube_touching_fingers": touching_fingers,
            "tube_tilt_rad": tube[:, 2, 2].clamp(-1, 1).acos(),
            "rack_tilt_rad": rack[:, 2, 2].clamp(-1, 1).acos(),
        }

    def _after_observation(self, frame):
        super()._after_observation(frame)
        self._seating_metrics = self._measure_seating()
        metrics = self._seating_metrics
        policy = self.tube_settle_policy
        stable = (
            metrics["tube_in_opening"]
            & ~metrics["tube_touching_fingers"]
            & (metrics["tube_linear_speed_m_s"] <= policy.linear_velocity_threshold)
            & (metrics["tube_angular_speed_rad_s"] <= policy.angular_velocity_threshold)
            & super().is_task_success()
        )
        self._seated_steps = torch.where(stable, self._seated_steps + 1, 0)

    def compute_task_state(self, **kwargs):
        metrics = self._seating_metrics
        if metrics is None:
            metrics = self._measure_seating()
        keep_running = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        return keep_running, keep_running, {**metrics, "tube_seated_steps": self._seated_steps}
