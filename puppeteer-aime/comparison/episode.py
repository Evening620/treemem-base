"""Question-scoped chat registry and path scheduler for ChatDev REINFORCE."""

import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from pilot.runtime import STOP, seed

from .agents import ACTIONS, Branch
from .data import boxed, correct, integer
from .history import Registry
from .policy import ContinuousREINFORCE
from .prompts import ROOT

POLICY = json.loads(Path("upstream/puppeteer/config/policy.json").read_text())
AGGREGATE = "\n".join(
    json.loads((ROOT / "answer_prompt.json").read_text())["gsm_aggregation"]
)


class Policy(ContinuousREINFORCE):
    def __init__(self, net, optimizer, backend, registry, depth):
        self.config = POLICY
        self.policy_network, self.optimizer = net, optimizer
        self.backend, self.registry = backend, registry
        self.device = "cpu"
        self.training = optimizer is not None
        self.max_step_num = depth
        self.agent_graph = NS(num=len(ACTIONS))
        self.agent_role_list = ACTIONS
        self.end_action = torch.tensor(ACTIONS.index(STOP))
        a = POLICY["agent"]
        self.max_num_agents, self.max_path = a["max_num_agents"], a["max_path"]
        self.agent_reward_factor = [
            a["reward_factors"]["terminator" if r == STOP else "default"]
            for r in ACTIONS
        ]
        self.gamma = POLICY["training"]["gamma"]
        self.lambda_kl_loss = POLICY["training"]["lambda_kl_loss"]
        self.sample_size = POLICY["training"]["sample_size"]
        self.llm_prior = self.llm_prior_redistribution = False
        self.current_task = self.previous_task = None
        self.execution_count = self.global_step = 0
        self.executed_trajectories, self.current_trajectories = [], []
        self.reward_from_rm, self.rewards_history, self.policy_losses = [], [], []
        self.entropy_history, self.action_probs_history = [], []
        self.decisions = []

    def get_state_representation(self, info):
        chat, trimmed = self.registry.router(info.branch)
        view = replace(
            info.branch,
            router_chat=tuple((m["role"], m["content"]) for m in chat),
            router_trimmed=trimmed,
        )
        return self.backend.encode(view)[None], 0.0

    def route(self, info, slots):
        indices = (
            self.init_forward(info) if info.path_id == -1 else self.iter_forward(info)
        )
        selected = [ACTIONS[i] for i in indices.tolist()]
        # Upstream creates proposals before enforcing the parallel path cap.
        # Drop unexecuted copies so trajectory and path IDs stay aligned.
        if len(selected) > slots:
            del self.current_trajectories[-(len(selected) - slots) :]
        self.decisions.append(
            {
                "path": info.path_id,
                "depth": len(info.branch.history),
                "proposed": selected,
                "executed": selected[:slots],
                "prob": self.action_probs_history[-1].detach().tolist(),
                "entropy": float(self.entropy_history[-1].detach()),
            }
        )
        for role in selected[:slots]:
            self.registry.activate(info.branch, role)
        return selected[:slots]


@dataclass(frozen=True)
class PathState:
    branch: Branch
    role: str | None
    steps: tuple = ()
    answers: tuple = ()

    def info(self, index):
        actions = [NS(cost=8 * s["tokens"]) for s in self.steps]
        return NS(
            task=self.branch.problem,
            path_id=index,
            branch=self.branch,
            workflow=NS(workflow=actions, state=len(actions)),
            total_tokens=sum(s["tokens"] for s in self.steps),
            total_cost=sum(s.cost for s in actions),
        )


def vote(answers):
    counts = Counter(a for a in answers if a)
    return max(reversed(counts), key=counts.get, default="")


def aggregate(backend, path, rng):
    if not path.answers:
        return "", ""
    chat = [
        {
            "role": "user",
            "content": AGGREGATE.format(str([a + "\n" for a in path.answers])),
        }
    ]
    raw, usage = backend.generate(path.branch, "aggregate", rng, chat)
    backend.usage.update(usage)
    backend.usage.update(aggregations=1)
    text = (
        (raw or path.answers[-1]).split("FINAL ANSWER:")[-1].strip().strip("[]$*. \n")
    )
    return integer(boxed(text) or text), raw


def episode(net, opt, backend, row, args):
    before = backend.usage.copy()
    rng = seed(args.seed, row["id"], "train" if opt else "test")
    torch.manual_seed(rng)
    registry = Registry(row["problem"])
    policy = Policy(net, opt, backend, registry, args.depth)
    start = PathState(Branch(row["problem"], aime=True), None)
    paths = [replace(start, role=r) for r in policy.route(start.info(-1), args.paths)]
    for depth in range(args.depth):
        if all(p.role is None for p in paths):
            break
        for i in range(len(paths)):
            path = paths[i]
            role = path.role
            if role is None:
                continue
            state = path.branch
            answers = path.answers
            if role == STOP:
                registry.finish(role)
                nxt = replace(
                    state,
                    history=state.history + ((role, ""),),
                    success=state.success + (True,),
                )
                step = {"action": role, "tokens": 0}
            else:
                nxt, tokens = backend.act(
                    registry, state, role, seed(rng, depth, i), 2, False
                )
                output = nxt.history[-1][1]
                reply = nxt.attempts[0]["answer_reply"] if nxt.attempts else output
                match = re.search(r"FINAL ANSWER:([\s\S]*)", reply)
                if match and match[1].strip():
                    answers += (match[1].strip(),)
                step = {
                    "action": role,
                    "output": output,
                    "tokens": tokens,
                    "usage": nxt.generation,
                    "attempts": nxt.attempts,
                    "trace": nxt.trace,
                }
            done = PathState(nxt, None, path.steps + (step,), answers)
            paths[i] = done
            if role != STOP and depth + 1 < args.depth:
                roles = policy.route(done.info(i), args.paths - len(paths) + 1)
                paths[i] = replace(done, role=roles[0])
                paths.extend(replace(done, role=r) for r in roles[1:])
    assert len(paths) == len(policy.current_trajectories) <= args.paths
    # Finish all generations before reading the answer key.
    results = [
        aggregate(backend, p, seed(rng, "aggregate", i)) for i, p in enumerate(paths)
    ]
    pred = vote(a for a, _ in results)
    leaves = []
    for i, (path, (answer, raw)) in enumerate(zip(paths, results, strict=True)):
        traj = policy.current_trajectories[i]
        assert [t["action"] for t in traj] == [s["action"] for s in path.steps]
        ok = int(correct(answer, row["answer"]))
        # finalize_task scales costs in place. Isolate shared prefix tensors first.
        for t in traj:
            t["reward"] = t["reward"].clone()
        policy.finalize_task({"reward": 1 if ok else -1, "path_id": i}, path.info(i))
        leaves.append(
            {
                "steps": path.steps,
                "candidates": path.answers,
                "aggregate": raw,
                "answer": answer,
                "ok": ok,
                "policy_actions": [t["action"] for t in traj],
                "rewards": [float(t["reward"]) for t in traj],
                "returns": policy.calculate_returns(traj).tolist(),
            }
        )
    metrics = policy.update() if opt else {}
    usage = backend.usage - before
    return {
        "id": row["id"],
        "ok": int(correct(pred, row["answer"])),
        "prediction": pred,
        "any_correct": max(l["ok"] for l in leaves),
        "usage": dict(usage),
        "agent_tokens": usage["prompt"] + usage["completion"],
        "decisions": policy.decisions,
        "paths": leaves,
        **metrics,
    }
