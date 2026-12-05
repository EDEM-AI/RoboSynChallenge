"""Ground the right hand's native motion for pressing the test tube rim."""

from dataclasses import dataclass
from pathlib import Path

import torch

from embodichain.lab.sim.atomic_skills import (
    EndEffectorPoseGoal,
    JointPositionGoal,
    MoveEndEffector,
    MoveJoints,
)
from embodichain.lab.task_program.compiler.lowering import (
    RegisteredSemanticLowerer,
    SemanticLowering,
)
from embodichain.utils.math import axis_angle_to_rotation_matrix

from .insertion_targets import InsertionPlaceFactory


# Upper rim height in the authored, scaled test tube mesh.
_TUBE_RIM_Z = 0.09751


def rack_seating(tube, rack):
    """Measure the tube against every opening in the scaled rack mesh."""
    rack_inverse = rack[:, :3, :3].transpose(-1, -2)
    center = (rack_inverse @ (tube[:, :3, 3:] - rack[:, :3, 3:])).squeeze(-1)
    axis = (rack_inverse @ tube[:, :3, 2:3]).squeeze(-1)

    # Circles fitted to the guide cross section at 33 mm in rack coordinates.
    # The 55 openings form an 11-column by 5-row grid.
    grid = torch.cartesian_prod(
        torch.arange(11, device=tube.device, dtype=tube.dtype),
        torch.arange(5, device=tube.device, dtype=tube.dtype),
    )
    holes = grid @ tube.new_tensor(((0.0221605, 0.0000329), (-0.0000309, 0.0208997)))
    holes += tube.new_tensor((-0.1218521, -0.0420985))
    at_guide = center[:, :2] + axis[:, :2] * (
        (0.033 - center[:, 2:3]) / axis[:, 2:3].clamp_min(0.01)
    )
    offset = (at_guide[:, None] - holes).norm(dim=-1).amin(dim=1)
    tip_height = center[:, 2] - _TUBE_RIM_Z * axis[:, 2]
    seated = (offset <= 0.003) & ((tip_height + 0.0305).abs() <= 0.005)
    return seated, offset, tip_height


@dataclass(frozen=True)
class SeatTubeFromRimFactory:
    """Register a native MoveEndEffector invocation for the free right hand."""

    placement: InsertionPlaceFactory

    call_id = "robosyn.seat_tube_from_rim"
    revision = "1"
    target_descriptor = MoveEndEffector.descriptor()

    def create(self, *, simulation, robot, scene_registry, engine):
        return SeatTubeFromRim(robot, self.placement)


class SeatTubeFromRim(RegisteredSemanticLowerer):
    """Push along the rack axis while the left gripper guides the shaft."""

    call_id = SeatTubeFromRimFactory.call_id
    target_descriptor = SeatTubeFromRimFactory.target_descriptor
    preserves_symbolic_state = True

    def __init__(self, robot, placement):
        self.robot = robot
        self.placement = placement
        directory = Path(__file__).resolve().parents[1] / "assets/CobotMagicArm/Collision"
        self.finger_vertices = {
            f"right_link{finger}": tuple(
                tuple(float(value) for value in line.split()[1:4])
                for line in (directory / f"link{finger}_acd.obj").read_text().splitlines()
                if line.startswith("v ")
            )
            for finger in (7, 8)
        }

    def lower(self, call, *, context, bound, option_template):
        placement = self.placement
        rack = context.scene.entities[placement.receptacle_id].pose
        tube = context.scene.entities[placement.object_id].pose
        motion = bound.binding.resources["primary"].endpoints["motion"].runtime_target
        qpos = context.robot.qpos[:, list(motion.joint_ids)]
        tcp = self.robot.compute_fk(
            qpos, name=motion.control_part, to_matrix=True, env_ids=context.env_ids
        )

        # Transform the closed fingers' collision vertices to the current TCP.
        fingers = []
        for link, vertices in self.finger_vertices.items():
            pose = self.robot.get_link_pose(link, to_matrix=True)[context.env_ids]
            finger = torch.linalg.solve(tcp, pose)
            points = tcp.new_tensor(vertices)
            fingers.append(
                points @ finger[:, :3, :3].transpose(-1, -2) + finger[:, None, :3, 3]
            )
        points = torch.cat(fingers, dim=1)

        axis = rack[:, :3, 2]
        shoulder = self.robot.get_link_pose("right_arm_base")[context.env_ids, :3]
        x, y, z = placement.release_offset
        target_rim = rack[:, :3, 3] + rack[:, :3, :3] @ rack.new_tensor(
            (x, y, z + _TUBE_RIM_Z)
        )
        reach_direction = target_rim - shoulder
        radial_yaw = torch.atan2(reach_direction[:, 1], reach_direction[:, 0])

        # An inclined wrist reaches above the rack. The two roll choices keep
        # both fingers at the same height so their contact surfaces span the rim.
        angles = torch.cartesian_prod(
            tcp.new_tensor((45, 55, 65)),
            tcp.new_tensor((-60, -30, 0, 30, 60)),
            tcp.new_tensor((0, 180)),
        ).deg2rad()
        around_z = tcp.new_tensor((0, 0, 1))
        around_y = tcp.new_tensor((0, 1, 0))
        orientations = (
            axis_angle_to_rotation_matrix(
                (radial_yaw[:, None] + angles[:, 1])[..., None] * around_z
            )
            @ axis_angle_to_rotation_matrix(-angles[:, 0, None] * around_y)
            @ tcp.new_tensor(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
            @ axis_angle_to_rotation_matrix(angles[:, 2, None] * around_z)
        )
        rotated_fingers = points[:, None] @ orientations.transpose(-1, -2)
        heights_of_vertices = (rotated_fingers * axis[:, None, None]).sum(-1)
        supporting = (
            heights_of_vertices <= heights_of_vertices.amin(-1, keepdim=True) + 0.001
        )
        rows = torch.arange(context.batch_size, device=tcp.device)
        pusher = (rotated_fingers * supporting[..., None]).sum(
            dim=-2
        ) / supporting.sum(-1, keepdim=True)

        rim = tube[:, :3, 3] + _TUBE_RIM_Z * tube[:, :3, 2]
        waypoints = torch.stack(
            (
                rim + 0.04 * axis,
                rim + 0.012 * axis,
                rim - 0.010 * axis,
                target_rim,
            ),
            dim=1,
        )
        poses = tcp[:, None, None].expand(-1, len(angles), waypoints.shape[1], -1, -1).clone()
        poses[..., :3, :3] = orientations[:, :, None]
        poses[..., :3, 3] = waypoints[:, None] - pusher[:, :, None]
        seeds = qpos.repeat_interleave(len(angles), dim=0)
        reachable, joints = self.robot.compute_batch_ik(
            poses.flatten(0, 1),
            seeds,
            name=motion.control_part,
            env_ids=context.env_ids.repeat_interleave(len(angles)),
            continuous=True,
        )
        reachable = reachable.all(dim=1).reshape(context.batch_size, -1)
        distance = (joints[:, 0] - seeds).square().sum(dim=-1)
        distance += joints.diff(dim=1).square().sum(dim=(-1, -2))
        best = distance.reshape_as(reachable).masked_fill(~reachable, torch.inf).argmin(-1)
        failures = {
            int(context.env_ids[row]): "The right finger cannot reach the tube rim."
            for row in (~reachable.any(dim=-1)).nonzero().flatten().tolist()
        }
        return SemanticLowering(
            goal=EndEffectorPoseGoal(poses[rows, best]),
            failed_preconditions=failures,
        )


class CloseTubePusher(RegisteredSemanticLowerer):
    call_id = "robosyn.close_tube_pusher"
    target_descriptor = MoveJoints.descriptor()
    preserves_symbolic_state = True

    def lower(self, call, *, context, bound, option_template):
        motion = bound.binding.resources["primary"].endpoints["motion"].runtime_target
        return SemanticLowering(
            goal=JointPositionGoal(
                context.robot.qpos.new_zeros((context.batch_size, len(motion.joint_ids)))
            )
        )


class CloseTubePusherFactory:
    call_id = CloseTubePusher.call_id
    revision = "1"
    target_descriptor = CloseTubePusher.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine):
        return CloseTubePusher()


class RetractTubePusher(RegisteredSemanticLowerer):
    """Leave the rim along the rack normal without scraping sideways."""

    call_id = "robosyn.retract_tube_pusher"
    target_descriptor = MoveEndEffector.descriptor()
    preserves_symbolic_state = True

    def __init__(self, robot, placement):
        self.robot = robot
        self.placement = placement

    def lower(self, call, *, context, bound, option_template):
        rack = context.scene.entities[self.placement.receptacle_id].pose
        motion = bound.binding.resources["primary"].endpoints["motion"].runtime_target
        tcp = self.robot.compute_fk(
            context.robot.qpos[:, list(motion.joint_ids)],
            name=motion.control_part,
            to_matrix=True,
            env_ids=context.env_ids,
        )
        # Lift straight off the rim to avoid dragging a finger over the tube.
        clearance = torch.linspace(0.0, 0.04, 20, device=tcp.device, dtype=tcp.dtype)[1:]
        poses = tcp[:, None].expand(-1, len(clearance), -1, -1).clone()
        poses[..., :3, 3] += clearance[None, :, None] * rack[:, None, :3, 2]
        return SemanticLowering(goal=EndEffectorPoseGoal(poses))


@dataclass(frozen=True)
class RetractTubePusherFactory:
    placement: InsertionPlaceFactory

    call_id = RetractTubePusher.call_id
    revision = "1"
    target_descriptor = RetractTubePusher.target_descriptor

    def create(self, *, simulation, robot, scene_registry, engine):
        return RetractTubePusher(robot, self.placement)
