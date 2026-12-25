"""Lockstep ABC client. The next observation is taken at chunk start, as in Ora's suite."""

import asyncio

import msgpack
import numpy as np
import websockets

from ora.inference.streaming.backend import StreamingObservation
from ora.robot.protocol import decode_jpeg_rgb
from ora.sim.abc.tasks.eval_defaults import resolve_prompt

PLATES = "load_plates_into_dish_rack"
BOTTLES = "put_plastic_bottles_in_bin"
# task -> reset parameter, count in metrics, progress (diagnostic only)
TASKS = {
    PLATES: ("plate_count", "plate_count", "num_upright_plates_in_rack"),
    BOTTLES: ("bottle_count", "num_active_bottles", "num_bottles_in_bin"),
}


def observation(frame, seq):
    state = frame["state"]
    return StreamingObservation(
        observation_seq=seq,
        capture_time_ns=0,
        deadline_budget_ms=2000,
        state=np.frombuffer(state["data"], dtype=state["dtype"]).reshape(state["shape"]).copy(),
        images=tuple(
            decode_jpeg_rgb(j, tuple(shape)) for j, shape in zip(frame["images"], frame["shapes"], strict=True)
        ),
    )


class ABC:
    """Single local simulator. No physical robot endpoint or real-time clock."""

    def __init__(self, port, task):
        self.task = task
        self.parameter, self.count_key, self.progress_key = TASKS[task]
        self.port = port

    async def __aenter__(self):
        self.ws = await websockets.connect(f"ws://127.0.0.1:{self.port}/", max_size=None, ping_timeout=180)
        try:
            hello = await self.receive()
        except BaseException:
            await self.ws.close()
            raise
        if not (
            hello.get("name", "").startswith("ABC sim")
            and hello.get("preset") == "abc-sim"
            and hello.get("sim_clock") == "lockstep"
        ):
            await self.ws.close()
            raise RuntimeError("Expected an ABC lockstep simulator")
        return self

    async def __aexit__(self, *args):
        await self.ws.close()

    async def receive(self):
        return msgpack.unpackb(await asyncio.wait_for(self.ws.recv(), 180), raw=False)

    async def request(self, kind, mid, **kw):
        await self.ws.send(msgpack.packb(dict(type=kind, id=mid, **kw), use_bin_type=True))
        while True:
            msg = await self.receive()
            if msg.get("type") == "fault":
                raise RuntimeError("ABC reported a simulation fault")
            if msg.get("type") == "reply":
                if msg.get("error"):
                    raise RuntimeError(msg["error"])
                if msg["id"].startswith("act-"):
                    self.record(msg)
                if msg["id"] == mid:
                    return msg
            if msg.get("type") == "capture" and msg["id"] == mid:
                return msg

    async def reset(self, seed, objects):
        self.executions = []
        info = await self.request("reset", "reset", task=self.task, seed=seed, randomization={self.parameter: objects})
        self.prompt = resolve_prompt(self.task, info["prompt"])
        cap = await self.request("capture", "initial", quality=85)
        if (
            info["task"] != self.task
            or info["seed"] != seed
            or cap["metrics"][self.count_key] != objects
            or cap["metrics"]["success"]
        ):
            raise ValueError("Wrong scene configuration")
        self.metrics = cap["metrics"]
        return cap

    @property
    def progress(self):
        return self.metrics[self.progress_key]

    def record(self, msg):
        if msg["id"] != f"act-{len(self.executions)}":
            raise RuntimeError("Out of order ABC execution")
        self.metrics = msg.get("exec_metrics") or msg["metrics"]
        if self.metrics.get("skipped"):
            raise RuntimeError("Simulation skipped the action")
        self.executions.append(
            dict(execute_ms=msg["timing"]["execute_ms"], progress=self.progress, success=self.metrics["success"])
        )

    async def step(self, actions, index, last):
        a = np.ascontiguousarray(actions, dtype=np.float32)
        if a.shape != (5, 20) or not np.isfinite(a).all():
            raise ValueError(f"Expected five finite bimanual controls, got {a.shape}")
        payload = {"__ndarray__": True, "data": a.tobytes(), "dtype": a.dtype.str, "shape": list(a.shape)}
        return await self.request(
            "execute", f"act-{index}", actions=payload, speed=1.0, **({"capture": 85} if last else {"pipeline": 85})
        )

    async def drain(self, count):
        if len(self.executions) < count:
            await self.request("drain", "drain")
            while len(self.executions) < count:
                msg = await self.receive()
                if msg.get("type") == "reply" and msg["id"].startswith("act-"):
                    if msg.get("error"):
                        raise RuntimeError(msg["error"])
                    self.record(msg)
        if len(self.executions) != count:
            raise RuntimeError("Missing action acknowledgements")
