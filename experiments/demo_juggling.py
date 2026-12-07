"""Run the humanoid cascade with the native MuJoCo viewer."""

import argparse
from contextlib import nullcontext
from math import ceil, isfinite
from queue import Empty, SimpleQueue
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from src.controllers.cascade_controller import BEAT, FLIGHT_TIME, CascadeController


def status(controller: CascadeController) -> str:
    return (
        f"场上 {controller.active_balls} 球 | 有效接回 {controller.catches} 次 | "
        f"连续保持 {controller.continuous_time:.2f} s"
    )


def run(controller: CascadeController, seconds: float | None, headless: bool) -> None:
    keys = SimpleQueue()
    paused = False
    frame_steps = max(1, round(1.0 / (60.0 * controller.dt)))
    target_steps = ceil(seconds / controller.dt - 1e-9) if seconds is not None else None
    context = (
        nullcontext() if headless else mujoco.viewer.launch_passive(
            controller.model, controller.data, key_callback=keys.put, show_right_ui=False
        )
    )
    with context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.22, 0.0, 0.78]
                viewer.cam.distance = 2.14
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -15.0
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
        steps = 0
        next_print = 1.0
        deadline = time.perf_counter()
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
                    with viewer.lock():
                        controller.reset()
                    steps = 0
                    next_print = 1.0
                    paused = False
                deadline = time.perf_counter()

            batch = frame_steps if target_steps is None else min(frame_steps, target_steps - steps)
            if not paused:
                with viewer.lock() if viewer is not None else nullcontext():
                    for _ in range(batch):
                        controller.step()
                steps += batch
                if not np.isfinite(controller.data.qpos).all() or np.any(
                    controller.data.warning.number
                ):
                    raise RuntimeError("MuJoCo reported an invalid simulation state")
                if controller.data.time >= next_print - 1e-9:
                    print(status(controller), flush=True)
                    next_print += 1.0

            if viewer is not None:
                viewer.set_texts((
                    None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    "BALLS\nCATCHES\nCONTINUOUS\nP / R",
                    f"{controller.active_balls}\n{controller.catches}\n"
                    f"{controller.continuous_time:.2f} s\nPause / reset",
                ))
                viewer.sync()
                now = time.perf_counter()
                deadline += batch * controller.dt
                # A slow rendering frame should not trigger a burst of catch-up motion.
                if deadline < now - 0.10:
                    deadline = now
                time.sleep(max(0.0, deadline - now))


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
    start = time.perf_counter()
    run(controller, seconds, args.headless)
    wall = time.perf_counter() - start
    print(
        f"Simulated {controller.data.time:.3f} s in {wall:.3f} s | "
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
    if args.verify_cascade and (
        controller.active_balls != 3 or controller.air_collisions or controller.rhythm_misses or
        controller.data.time < seconds - 1e-8 or np.min(controller.catches_per_ball) < 3 or
        not controller.flight_count or
        max(abs(controller.flight_min - FLIGHT_TIME), abs(controller.flight_max - FLIGHT_TIME))
        > controller.dt + 1e-8
    ):
        raise SystemExit("Continuous three-ball cascade verification failed.")


if __name__ == "__main__":
    main()
