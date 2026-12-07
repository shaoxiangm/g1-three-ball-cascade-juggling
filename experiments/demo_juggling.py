"""Run the humanoid cascade with the native MuJoCo viewer."""

import argparse
from contextlib import nullcontext
from math import ceil, floor, isfinite
from queue import Empty, SimpleQueue
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from src.controllers.cascade_controller import BEAT, FIRST_RELEASE, FLIGHT_TIME, CascadeController


def status(controller: CascadeController) -> str:
    return (
        f"场上 {controller.active_balls} 球 | 有效接回 {controller.catches} 次 | "
        f"连续保持 {controller.continuous_time:.2f} s"
    )


def run(
    controller: CascadeController, seconds: float | None, headless: bool,
    verify_contact: bool = False,
) -> tuple[float, int]:
    keys = SimpleQueue()
    paused = False
    frame_steps = max(1, round(1.0 / (30.0 * controller.dt)))
    max_frame_steps = max(frame_steps, round(0.10 / controller.dt))
    target_steps = ceil(seconds / controller.dt - 1e-9) if seconds is not None else None
    context = (
        nullcontext() if headless else mujoco.viewer.launch_passive(
            controller.model, controller.data, key_callback=keys.put, show_right_ui=False
        )
    )
    with context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = controller.model.camera("obs_front").id
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_ISLAND] = False
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTIVATION] = False
            viewer.sync(state_only=True)
        steps = frames = 0
        next_print = 1.0
        playback_start = deadline = next_overlay = time.perf_counter()
        print(status(controller), flush=True)
        while (target_steps is None or steps < target_steps) and (
            viewer is None or viewer.is_running()
        ):
            while not keys.empty():
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key == glfw.KEY_P:
                    paused = not paused
                elif key == glfw.KEY_R:
                    controller.reset()
                    steps = 0
                    next_print = 1.0
                    paused = False
                deadline = time.perf_counter()

            batch = frame_steps
            if viewer is not None and not paused:
                lag = max(0.0, time.perf_counter() - deadline)
                batch = min(max_frame_steps, batch + int(lag / controller.dt))
            if target_steps is not None:
                batch = min(batch, target_steps - steps)
            if not paused:
                # The passive viewer reads physics state only during sync.
                for _ in range(batch):
                    controller.step()
                steps += batch
                if not np.isfinite(controller.data.qpos).all() or np.any(
                    controller.data.warning.number
                ):
                    raise RuntimeError("MuJoCo reported an invalid simulation state")
                if verify_contact and (
                    np.any(controller.data.qfrc_applied) or np.any(controller.data.xfrc_applied)
                ):
                    raise RuntimeError("External force found during a contact-only run")
                if controller.data.time >= next_print - 1e-9:
                    print(status(controller), flush=True)
                    next_print += 1.0

            if viewer is not None:
                now = time.perf_counter()
                if now >= next_overlay:
                    viewer.set_texts((
                        None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        "BALLS | CATCHES | CONTINUOUS",
                        f"{controller.active_balls} | {controller.catches} | "
                        f"{controller.continuous_time:.2f} s",
                    ))
                    next_overlay = now + 0.10
                viewer.sync(state_only=True)
                frames += 1
                deadline += batch * controller.dt
                time.sleep(max(0.0, deadline - time.perf_counter()))
        return time.perf_counter() - playback_start, frames


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, help="stop after this many simulated seconds")
    parser.add_argument("--headless", action="store_true", help="run the same dynamics without graphics")
    parser.add_argument("--verify-cascade", action="store_true", help="assert continuous three-ball operation")
    args = parser.parse_args(argv)
    seconds = args.seconds
    if seconds is None and (args.headless or args.verify_cascade):
        seconds = 5.0
    if seconds is not None and (not isfinite(seconds) or seconds <= 0.0):
        parser.error("--seconds must be finite and positive")
    if args.verify_cascade and seconds < 5.0:
        parser.error("--verify-cascade requires at least five simulated seconds")

    controller = CascadeController()
    if args.verify_cascade:
        model = controller.model
        if (
            model.neq != 0
            or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
            or np.any(model.jnt_type[model.actuator_trnid[:, 0]] == mujoco.mjtJoint.mjJNT_FREE)
        ):
            raise RuntimeError("Verification requires free balls and joint actuators only")
    wall, frames = run(controller, seconds, args.headless, args.verify_cascade)
    print(
        f"Simulated {controller.data.time:.3f} s in {wall:.3f} s | viewer updates={frames} | "
        f"throws={controller.releases} | own catches/ball={controller.catches_per_ball.tolist()} | "
        f"air collision steps={controller.air_collisions} | rhythm misses={controller.rhythm_misses} | "
        f"max release speed error={controller.max_release_error:.3f} m/s",
        flush=True,
    )
    if controller.flight_count:
        print(
            f"Flight target={FLIGHT_TIME:.3f} s, "
            f"measured={controller.flight_min:.3f}–{controller.flight_max:.3f} s "
            f"over {controller.flight_count} complete throws; beat={BEAT:.3f} s.",
            flush=True,
        )
    if controller.apex_rises:
        print(
            f"Apex above release palm: {min(controller.apex_rises):.3f}–"
            f"{max(controller.apex_rises):.3f} m; mean={np.mean(controller.apex_rises):.3f} m.",
            flush=True,
        )
    if not args.verify_cascade:
        return
    expected_releases = floor((seconds - FIRST_RELEASE) / BEAT)
    if (
        controller.active_balls != 3 or controller.air_collisions or controller.rhythm_misses or
        controller.data.time < seconds - 1e-8 or controller.releases < expected_releases or
        np.min(controller.catches_per_ball) < expected_releases // 3 or
        (not args.headless and wall > seconds + max(0.35, 0.10 * seconds)) or
        not controller.flight_count or
        max(abs(controller.flight_min - FLIGHT_TIME), abs(controller.flight_max - FLIGHT_TIME))
        > 0.060
    ):
        raise SystemExit("Continuous three-ball cascade verification failed.")


if __name__ == "__main__":
    main()
